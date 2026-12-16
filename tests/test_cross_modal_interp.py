"""Unit tests for shobdo_interp/cross_modal.py and scripts/colab_exp_deep_interp.py (EXP-INTERP-001)."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import py_compile
import random
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests._helpers import build_onnx_model, pb_tensor, strict_json_loads  # noqa: E402

CROSS_MODAL_PATH = REPO_ROOT / "shobdo_interp" / "cross_modal.py"
DEEP_INTERP_SCRIPT = REPO_ROOT / "scripts" / "colab_exp_deep_interp.py"


def _build_synthetic_onnx_bytes() -> bytes:
    nodes = [("vocoder_harmonic_dql", "DynamicQuantizeLinear"), ("enc_matmul_int", "MatMulInteger"),
             ("legacy_qlinear", "QLinearMatMul"), ("bad_conv_int", "ConvInteger"), ("act_relu", "Relu")]
    inits = [
        pb_tensor("fp32_w", 1, [4, 4], struct.pack("<16f", *[float(i - 7) * 0.1 for i in range(16)])),
        pb_tensor("uint8_w", 2, [4, 4], bytes(range(100, 116))),
        pb_tensor("int8_w", 3, [4], struct.pack("<4b", -4, -1, 2, 5)),
        pb_tensor("int64_idx", 7, [2], struct.pack("<2q", 0, 1)),
    ]
    return build_onnx_model(nodes, initializers=inits, inputs=["input_x"], outputs=["output_y"], graph_name="synthetic_test_graph")


class TestCrossModalInterpretability(unittest.TestCase):
    def test_weight_outlier_and_kurtosis_profile_archetypes_and_edge_cases(self) -> None:
        from shobdo_interp.cross_modal import INT8_THEORETICAL_DYNAMIC_RANGE_DB, weight_outlier_and_kurtosis_profile

        rng = random.Random(42)
        dsp_mat = [[rng.gauss(0.0, 0.02) for _ in range(16)] for _ in range(16)]
        dsp_mat[0][0], dsp_mat[1][1] = 25.0, -22.0
        prof = weight_outlier_and_kurtosis_profile({
            "voice.vocoder.harmonic_proj": dsp_mat,
            "read.svtr.conv": [[rng.uniform(-0.2, 0.2) for _ in range(16)] for _ in range(16)],
            "eye6": [[1.0 if i == j else 0.0 for j in range(6)] for i in range(6)],
            "const_layer": [[0.5 for _ in range(4)] for _ in range(4)],
            "bias_1d": [0.1, -0.2, 0.05, 0.15, -0.1, 0.2],
        })
        self.assertEqual((prof["layer_count"], prof["matrix_layer_count"], prof["int8_theoretical_ceiling_db"]),
                         (5, 4, INT8_THEORETICAL_DYNAMIC_RANGE_DB))
        L = prof["layers"]
        dsp_r, svtr_r, eye_r, const_r, bias_r = L["voice.vocoder.harmonic_proj"], L["read.svtr.conv"], L["eye6"], L["const_layer"], L["bias_1d"]
        self.assertGreater(dsp_r["excess_kurtosis"], 20.0)
        self.assertGreater(dsp_r["outlier_ratio_p999_to_median"], 50.0)
        self.assertGreater(dsp_r["dynamic_range_db"], INT8_THEORETICAL_DYNAMIC_RANGE_DB)
        self.assertEqual((dsp_r["exceeds_int8_dynamic_range"], dsp_r["quantization_sensitivity"]), (True, "fp32_recommended"))
        self.assertLess(svtr_r["excess_kurtosis"], 0.0)
        self.assertLess(svtr_r["outlier_ratio_p999_to_median"], 4.0)
        self.assertEqual(svtr_r["quantization_sensitivity"], "int8_safe")
        self.assertGreater(svtr_r["effective_rank_pct"], 70.0)
        self.assertEqual(eye_r["max_rank"], 6)
        self.assertAlmostEqual(eye_r["effective_rank"], 6.0, places=2)
        self.assertAlmostEqual(eye_r["effective_rank_pct"], 100.0, places=1)
        self.assertEqual((const_r["excess_kurtosis"], const_r["dynamic_range_db"], const_r["outlier_ratio_p999_to_median"],
                          bias_r["effective_rank"], bias_r["effective_rank_method"],
                          prof["summary"]["top_outlier_layers"][0]["layer"]),
                         (0.0, 0.0, 1.0, None, "na_1d", "voice.vocoder.harmonic_proj"))
        self.assertEqual((weight_outlier_and_kurtosis_profile({})["layer_count"], weight_outlier_and_kurtosis_profile({})["layers"]), (0, {}))

    def test_compute_cross_layer_cka_matrix_identity_symmetry_orthogonal_invariance_and_pr(self) -> None:
        from shobdo_interp.cross_modal import compute_cross_layer_cka_matrix

        rng, n, d = random.Random(123), 16, 4
        x = [[rng.gauss(0.0, 1.0) for _ in range(d)] for _ in range(n)]
        c1, s1, c2, s2 = math.cos(0.73), math.sin(0.73), math.cos(1.19), math.sin(1.19)
        q = [[c1, -s1, 0.0, 0.0], [s1, c1, 0.0, 0.0], [0.0, 0.0, c2, -s2], [0.0, 0.0, s2, c2]]
        x_rot = [[sum(row[k] * q[k][j] for k in range(d)) for j in range(d)] for row in x]
        x_ss = [[3.5 * v + (j + 1) * 2.0 for j, v in enumerate(row)] for row in x]
        x_r1 = [[float(i - n / 2) * c for c in (1.0, -2.0, 0.5)] for i in range(n)]

        res = compute_cross_layer_cka_matrix([x, x_rot, x_ss, x_r1], layer_names=["base", "rotated", "scaled_shifted", "rank1"])
        mat, prs = res["cka_matrix"], res["participation_ratios"]
        self.assertEqual((res["num_layers"], res["num_samples"], res["layer_dims"]), (4, n, [4, 4, 4, 3]))
        for i in range(4):
            self.assertEqual(mat[i][i], 1.0)
            for j in range(4):
                self.assertEqual(mat[i][j], mat[j][i])
        for a, b in ((0, 1), (0, 2), (1, 2)):
            self.assertAlmostEqual(mat[a][b], 1.0, places=5)
        self.assertLess(mat[0][3], 0.9)
        self.assertAlmostEqual(prs[0], prs[1], places=3)
        self.assertAlmostEqual(prs[0], prs[2], places=3)
        self.assertAlmostEqual(prs[3], 1.0, places=3)

        iso_res = compute_cross_layer_cka_matrix([[[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]])
        self.assertAlmostEqual(iso_res["participation_ratios"][0], 3.0, places=3)
        self.assertEqual(compute_cross_layer_cka_matrix([])["num_layers"], 0)
        with self.assertRaises(ValueError):
            compute_cross_layer_cka_matrix([x, x[:5]])

    def test_compute_thread_scaling_efficiency_amdahl_and_sweet_spot(self) -> None:
        from shobdo_interp.cross_modal import compute_thread_scaling_efficiency

        r1 = compute_thread_scaling_efficiency({1: 8.5, 2: 9.2, 4: 11.4})
        self.assertEqual((r1["recommended_edge_threads"], r1["per_thread"]["1"]["speedup"], r1["per_thread"]["1"]["parallel_efficiency"]), (1, 1.0, 1.0))
        self.assertLess(r1["per_thread"]["2"]["speedup"], 1.0)

        r2 = compute_thread_scaling_efficiency({1: 100.0, 2: 60.0, 4: 55.0})
        self.assertEqual(r2["recommended_edge_threads"], 2)
        self.assertAlmostEqual(r2["per_thread"]["2"]["speedup"], 1.6667, places=3)
        self.assertAlmostEqual(r2["per_thread"]["2"]["parallel_efficiency"], 0.8333, places=3)
        self.assertLess(r2["per_thread"]["4"]["parallel_efficiency"], 0.50)

        ra = compute_thread_scaling_efficiency({1: 100.0, 2: 60.0, 4: 40.0})
        self.assertEqual(ra["recommended_edge_threads"], 4)
        self.assertAlmostEqual(ra["amdahl_parallel_fraction"], 0.8, places=4)
        self.assertAlmostEqual(ra["amdahl_serial_fraction"], 0.2, places=4)
        self.assertAlmostEqual(ra["amdahl_max_theoretical_speedup"], 5.0, places=2)
        for bad in ({}, {1: -5.0}, {0: 10.0}):
            with self.assertRaises(ValueError):
                compute_thread_scaling_efficiency(bad)

    def test_summarize_pareto_dominance_exact_frontier_ties_and_shobdo_summary(self) -> None:
        from shobdo_interp.cross_modal import summarize_pareto_dominance

        res = summarize_pareto_dominance([
            {"name": "Shobdo Voice Lite", "size_mb": 9.13, "latency_or_rtf": 0.023, "error_pct": 6.02},
            {"name": "Shobdo Voice Pro", "size_mb": 9.95, "latency_or_rtf": 0.034, "error_pct": 5.00},
            {"name": "Dominated Baseline A", "size_mb": 145.0, "latency_or_rtf": 0.18, "error_pct": 12.4},
            {"name": "Dominated Baseline B", "size_mb": 1800.0, "latency_or_rtf": 1.45, "error_pct": 11.8},
            {"name": "Server Teacher", "size_mb": 2400.0, "latency_or_rtf": 1.20, "error_pct": 3.50},
        ])
        sh = res["shobdo_summary"]
        self.assertEqual((res["total_models"], set(res["frontier_names"]), set(res["dominated_names"]),
                          sh["shobdo_total"], sh["shobdo_on_frontier"], sh["shobdo_frontier_rate_pct"],
                          set(sh["baselines_dominated_by_shobdo"]), sh["shobdo_dominated_by_baseline"]),
                         (5, {"Shobdo Voice Lite", "Shobdo Voice Pro", "Server Teacher"}, {"Dominated Baseline A", "Dominated Baseline B"},
                          2, 2, 100.0, {"Dominated Baseline A", "Dominated Baseline B"}, []))

        tied = summarize_pareto_dominance([{"name": "Shobdo A", "size_mb": 10.0, "latency_or_rtf": 0.05, "error_pct": 5.0},
                                           {"name": "Shobdo B", "size_mb": 10.0, "latency_or_rtf": 0.05, "error_pct": 5.0}])
        self.assertEqual((len(tied["pareto_frontier"]), len(tied["dominated_models"])), (2, 0))
        with self.assertRaises(ValueError):
            summarize_pareto_dominance([{"name": "bad", "size_mb": float("nan"), "latency_or_rtf": 1.0, "error_pct": 1.0}])

    def test_audit_onnx_graph_anatomy_synthetic_mock_and_shipped_models(self) -> None:
        from shobdo_interp.cross_modal import audit_onnx_graph_anatomy, extract_onnx_weight_tensors, weight_outlier_and_kurtosis_profile

        with tempfile.TemporaryDirectory() as tmp:
            syn_path, syn_bytes = Path(tmp) / "synthetic_test.onnx", _build_synthetic_onnx_bytes()
            syn_path.write_bytes(syn_bytes)
            anat = audit_onnx_graph_anatomy(syn_path)
            self.assertEqual((anat["file"], anat["size_bytes"], anat["under_30mb"], anat["node_count"], anat["op_count"],
                              anat["conv_integer_count"], anat["zero_conv_integer"],
                              anat["quant_op_counts"]["qlinear_ops"], anat["quant_op_counts"]["dynamic_quantize_linear"],
                              anat["quant_op_counts"]["matmul_integer"], anat["parameter_count"], anat["parameter_bytes"],
                              anat["graph_overhead_bytes"], anat["precision_breakdown"]["FP32"]["params"],
                              anat["precision_breakdown"]["UINT8"]["params"], anat["precision_breakdown"]["INT8"]["params"],
                              anat["precision_breakdown"]["INT64"]["params"], anat["dsp_fp32_node_count"], anat["inputs"], anat["outputs"]),
                             ("synthetic_test.onnx", len(syn_bytes), True, 5, 5, 1, False, 1, 1, 1, 38, 100,
                              len(syn_bytes) - 100, 16, 16, 4, 2, 1, ["input_x"], ["output_y"]))

            ext = extract_onnx_weight_tensors(syn_path, include_1d=False, min_numel=4)
            self.assertTrue("fp32_w" in ext and "uint8_w" in ext and "int64_idx" not in ext)

            fake_onnx = types.ModuleType("onnx")
            fake_onnx.AttributeProto = types.SimpleNamespace(TENSOR=4)
            ns = types.SimpleNamespace
            fake_onnx.load = lambda _p: ns(
                ir_version=9, opset_import=[ns(domain="", version=17)],
                graph=ns(
                    node=[ns(name=nm, op_type=op, attribute=[]) for nm, op in (
                        ("vocoder_harmonic_dql", "DynamicQuantizeLinear"), ("enc_matmul_int", "MatMulInteger"),
                        ("legacy_qlinear", "QLinearMatMul"), ("bad_conv_int", "ConvInteger"), ("act_relu", "Relu"))],
                    initializer=[ns(name=nm, data_type=dt, dims=dm, raw_data=b"\x00" * nb, float_data=[], int32_data=[], int64_data=[], double_data=[])
                                 for nm, dt, dm, nb in (("fp32_w", 1, [4, 4], 64), ("uint8_w", 2, [4, 4], 16), ("int8_w", 3, [4], 4), ("int64_idx", 7, [2], 16))],
                    input=[ns(name="input_x")], output=[ns(name="output_y")],
                ),
            )
            with patch.dict(sys.modules, {"onnx": fake_onnx}):
                anat_lib = audit_onnx_graph_anatomy(syn_path)
            self.assertEqual((anat_lib["parser_backend"], anat_lib["op_histogram"], anat_lib["precision_breakdown"],
                              anat_lib["parameter_bytes"], anat_lib["graph_overhead_bytes"]),
                             ("onnx", anat["op_histogram"], anat["precision_breakdown"], anat["parameter_bytes"], anat["graph_overhead_bytes"]))

        read_det, read_rec = REPO_ROOT / "web" / "models" / "shobdo-read-det-int8.onnx", REPO_ROOT / "web" / "models" / "shobdo-read-rec-int8.onnx"
        if read_det.is_file() and read_rec.is_file():
            det_a, rec_a = audit_onnx_graph_anatomy(read_det), audit_onnx_graph_anatomy(read_rec)
            self.assertEqual((det_a["op_count"], rec_a["op_count"], det_a["conv_integer_count"], rec_a["conv_integer_count"]), (105, 413, 0, 0))
            self.assertTrue(det_a["under_30mb"] and rec_a["under_30mb"] and rec_a["quant_op_counts"]["matmul_integer"] > 0)
            rec_p = weight_outlier_and_kurtosis_profile(extract_onnx_weight_tensors(read_rec, dequantize=True, max_tensors=6), pure_python_rank_cap=16)
            self.assertGreater(rec_p["layer_count"], 0)
            json.dumps(rec_p, allow_nan=False)

        with self.assertRaises(FileNotFoundError):
            audit_onnx_graph_anatomy(REPO_ROOT / "web" / "models" / "does-not-exist.onnx")

    def test_colab_exp_deep_interp_dry_run_py_compile_and_provenance(self) -> None:
        from scripts.verify_provenance import verify_registry_and_ast

        with tempfile.TemporaryDirectory() as tmp:
            for p in (CROSS_MODAL_PATH, DEEP_INTERP_SCRIPT):
                self.assertTrue(p.is_file(), f"Missing {p}")
                src = p.read_text(encoding="utf-8")
                self.assertNotIn("\u2014", src, f"Raw em-dash in {p}")
                ast.parse(src, filename=str(p))
                py_compile.compile(str(p), cfile=str(Path(tmp) / f"{p.stem}.pyc"), doraise=True)

            self.assertEqual(subprocess.run([sys.executable, str(DEEP_INTERP_SCRIPT), "--help"], cwd=REPO_ROOT, capture_output=True, text=True).returncode, 0)
            out_json = Path(tmp) / "interp_deep_v1.json"
            dry = subprocess.run([sys.executable, str(DEEP_INTERP_SCRIPT), "--dry-run", "--out", str(out_json)], cwd=REPO_ROOT, capture_output=True, text=True)
            self.assertEqual(dry.returncode, 0, f"{dry.stdout}\n{dry.stderr}")
            payload = strict_json_loads(out_json.read_text(encoding="utf-8"))

        wl = payload["synthetic_weight_profile"]["layers"]
        cka = payload["synthetic_cross_layer_cka"]
        self.assertEqual((payload["experiment_id"], payload["mode"], cka["num_layers"],
                          cka["min_adjacent_transition"]["from_name"], cka["min_adjacent_transition"]["to_name"],
                          set(payload["thread_scaling"]["modalities"].keys()), set(payload["pareto_dominance"]["by_modality"].keys())),
                         ("EXP-INTERP-001", "dry_run", 4, "loop_2", "loop_3",
                          {"voice_v2_lite", "sense_v2", "ear_v12_fc22", "read_v2"}, {"voice", "sense", "ear", "read"}))
        self.assertGreater(wl["voice.vocoder.harmonic_proj"]["excess_kurtosis"], wl["read.svtr_lcnet.block0.conv"]["excess_kurtosis"])
        self.assertGreater(payload["pareto_dominance"]["cross_family_totals"]["shobdo_on_frontier"], 0)
        self.assertEqual(verify_registry_and_ast(REPO_ROOT)["violations"], [])


if __name__ == "__main__":
    unittest.main()
