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

CROSS_MODAL_PATH = REPO_ROOT / "shobdo_interp" / "cross_modal.py"
DEEP_INTERP_SCRIPT = REPO_ROOT / "scripts" / "colab_exp_deep_interp.py"


# Minimal protobuf wire encoder for constructing synthetic valid ONNX binary test artifacts
def _pb_varint(v: int) -> bytes:
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _pb_tag(field_num: int, wire_type: int) -> bytes:
    return _pb_varint((field_num << 3) | wire_type)


def _pb_bytes(field_num: int, payload: bytes) -> bytes:
    return _pb_tag(field_num, 2) + _pb_varint(len(payload)) + payload


def _pb_str(field_num: int, text: str) -> bytes:
    return _pb_bytes(field_num, text.encode("utf-8"))


def _pb_int(field_num: int, val: int) -> bytes:
    return _pb_tag(field_num, 0) + _pb_varint(val)


def _build_synthetic_onnx_bytes() -> bytes:
    # NodeProto: field 3 = name, field 4 = op_type
    nodes_spec = [
        ("vocoder_harmonic_dql", "DynamicQuantizeLinear"),
        ("enc_matmul_int", "MatMulInteger"),
        ("legacy_qlinear", "QLinearMatMul"),
        ("bad_conv_int", "ConvInteger"),
        ("act_relu", "Relu"),
    ]
    node_msgs = [_pb_str(3, nm) + _pb_str(4, op) for nm, op in nodes_spec]

    # TensorProto: field 1 = dims, field 2 = data_type, field 8 = name, field 9 = raw_data
    def _tensor_msg(name: str, dtype: int, dims: list[int], raw_data: bytes) -> bytes:
        body = bytearray()
        for d in dims:
            body.extend(_pb_int(1, d))
        body.extend(_pb_int(2, dtype))
        body.extend(_pb_str(8, name))
        body.extend(_pb_bytes(9, raw_data))
        return bytes(body)

    init_msgs = [
        _tensor_msg("fp32_w", 1, [4, 4], struct.pack("<16f", *[float(i - 7) * 0.1 for i in range(16)])),
        _tensor_msg("uint8_w", 2, [4, 4], bytes(range(100, 116))),
        _tensor_msg("int8_w", 3, [4], struct.pack("<4b", -4, -1, 2, 5)),
        _tensor_msg("int64_idx", 7, [2], struct.pack("<2q", 0, 1)),
    ]

    graph = bytearray()
    for nm in node_msgs:
        graph.extend(_pb_bytes(1, nm))
    graph.extend(_pb_str(2, "synthetic_test_graph"))
    for im in init_msgs:
        graph.extend(_pb_bytes(5, im))
    graph.extend(_pb_bytes(11, _pb_str(1, "input_x")))
    graph.extend(_pb_bytes(12, _pb_str(1, "output_y")))

    opset = _pb_str(1, "") + _pb_int(2, 17)
    model = _pb_int(1, 9) + _pb_bytes(7, bytes(graph)) + _pb_bytes(8, opset)
    return model


class TestCrossModalInterpretability(unittest.TestCase):
    def test_weight_outlier_and_kurtosis_profile_archetypes_and_edge_cases(self) -> None:
        from shobdo_interp.cross_modal import INT8_THEORETICAL_DYNAMIC_RANGE_DB, weight_outlier_and_kurtosis_profile

        rng = random.Random(42)
        # Heavy-tailed DSP vocoder projection: tight bulk + extreme outlier spikes
        dsp_mat = [[rng.gauss(0.0, 0.02) for _ in range(16)] for _ in range(16)]
        dsp_mat[0][0] = 25.0
        dsp_mat[1][1] = -22.0

        # Well-conditioned uniform SVTR-like matrix (compact dynamic range, negative excess kurtosis)
        svtr_mat = [[rng.uniform(-0.2, 0.2) for _ in range(16)] for _ in range(16)]

        # Exact 6x6 identity -> effective rank 6.0 (100%)
        eye6 = [[1.0 if i == j else 0.0 for j in range(6)] for i in range(6)]

        # Constant matrix & 1D bias edge cases
        const_mat = [[0.5 for _ in range(4)] for _ in range(4)]
        bias_1d = [0.1, -0.2, 0.05, 0.15, -0.1, 0.2]

        prof = weight_outlier_and_kurtosis_profile(
            {
                "voice.vocoder.harmonic_proj": dsp_mat,
                "read.svtr.conv": svtr_mat,
                "eye6": eye6,
                "const_layer": const_mat,
                "bias_1d": bias_1d,
            }
        )
        self.assertEqual(prof["layer_count"], 5)
        self.assertEqual(prof["matrix_layer_count"], 4)
        self.assertEqual(prof["int8_theoretical_ceiling_db"], INT8_THEORETICAL_DYNAMIC_RANGE_DB)

        dsp_res = prof["layers"]["voice.vocoder.harmonic_proj"]
        svtr_res = prof["layers"]["read.svtr.conv"]
        eye_res = prof["layers"]["eye6"]
        const_res = prof["layers"]["const_layer"]
        bias_res = prof["layers"]["bias_1d"]

        self.assertGreater(dsp_res["excess_kurtosis"], 20.0)
        self.assertGreater(dsp_res["outlier_ratio_p999_to_median"], 50.0)
        self.assertGreater(dsp_res["dynamic_range_db"], INT8_THEORETICAL_DYNAMIC_RANGE_DB)
        self.assertTrue(dsp_res["exceeds_int8_dynamic_range"])
        self.assertEqual(dsp_res["quantization_sensitivity"], "fp32_recommended")

        self.assertLess(svtr_res["excess_kurtosis"], 0.0)
        self.assertLess(svtr_res["outlier_ratio_p999_to_median"], 4.0)
        self.assertEqual(svtr_res["quantization_sensitivity"], "int8_safe")
        self.assertGreater(svtr_res["effective_rank_pct"], 70.0)

        self.assertEqual(eye_res["max_rank"], 6)
        self.assertAlmostEqual(eye_res["effective_rank"], 6.0, places=2)
        self.assertAlmostEqual(eye_res["effective_rank_pct"], 100.0, places=1)

        self.assertEqual(const_res["excess_kurtosis"], 0.0)
        self.assertEqual(const_res["dynamic_range_db"], 0.0)
        self.assertEqual(const_res["outlier_ratio_p999_to_median"], 1.0)

        self.assertIsNone(bias_res["effective_rank"])
        self.assertEqual(bias_res["effective_rank_method"], "na_1d")
        self.assertEqual(prof["summary"]["top_outlier_layers"][0]["layer"], "voice.vocoder.harmonic_proj")

        empty_prof = weight_outlier_and_kurtosis_profile({})
        self.assertEqual(empty_prof["layer_count"], 0)
        self.assertEqual(empty_prof["layers"], {})

    def test_compute_cross_layer_cka_matrix_identity_symmetry_orthogonal_invariance_and_pr(self) -> None:
        from shobdo_interp.cross_modal import compute_cross_layer_cka_matrix

        rng = random.Random(123)
        n, d = 16, 4
        x = [[rng.gauss(0.0, 1.0) for _ in range(d)] for _ in range(n)]

        # Construct an exact 4x4 orthogonal matrix Q (block Givens rotations: Q^T Q == I)
        c1, s1 = math.cos(0.73), math.sin(0.73)
        c2, s2 = math.cos(1.19), math.sin(1.19)
        q = [
            [c1, -s1, 0.0, 0.0],
            [s1, c1, 0.0, 0.0],
            [0.0, 0.0, c2, -s2],
            [0.0, 0.0, s2, c2],
        ]
        x_rot = [[sum(row[k] * q[k][j] for k in range(d)) for j in range(d)] for row in x]
        x_scaled_shifted = [[3.5 * v + (j + 1) * 2.0 for j, v in enumerate(row)] for row in x]

        # Distinct lower-rank representation (strictly rank-1)
        t_vec = [float(i - n / 2) for i in range(n)]
        x_rank1 = [[t * 1.0, t * -2.0, t * 0.5] for t in t_vec]

        res = compute_cross_layer_cka_matrix(
            [x, x_rot, x_scaled_shifted, x_rank1],
            layer_names=["base", "rotated", "scaled_shifted", "rank1"],
        )
        mat = res["cka_matrix"]
        self.assertEqual(res["num_layers"], 4)
        self.assertEqual(res["num_samples"], n)
        self.assertEqual(res["layer_dims"], [4, 4, 4, 3])

        # 1. Exact identity diagonal = 1.0 and exact symmetry
        for i in range(4):
            self.assertEqual(mat[i][i], 1.0)
            for j in range(4):
                self.assertEqual(mat[i][j], mat[j][i])

        # 2. Orthogonal invariance & isotropic scale/translation invariance
        self.assertAlmostEqual(mat[0][1], 1.0, places=5)
        self.assertAlmostEqual(mat[0][2], 1.0, places=5)
        self.assertAlmostEqual(mat[1][2], 1.0, places=5)
        self.assertLess(mat[0][3], 0.9)

        # 3. Participation ratio invariance under orthogonal rotation & exact PR = 1.0 for rank-1
        prs = res["participation_ratios"]
        self.assertAlmostEqual(prs[0], prs[1], places=3)
        self.assertAlmostEqual(prs[0], prs[2], places=3)
        self.assertAlmostEqual(prs[3], 1.0, places=3)

        # 4. Exact isotropic 3D representation has PR == 3.0
        iso3 = [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ]
        iso_res = compute_cross_layer_cka_matrix([iso3])
        self.assertAlmostEqual(iso_res["participation_ratios"][0], 3.0, places=3)

        # 5. Error handling & empty input
        self.assertEqual(compute_cross_layer_cka_matrix([])["num_layers"], 0)
        with self.assertRaises(ValueError):
            compute_cross_layer_cka_matrix([x, x[:5]])

    def test_compute_thread_scaling_efficiency_amdahl_and_sweet_spot(self) -> None:
        from shobdo_interp.cross_modal import compute_thread_scaling_efficiency

        # Contention case (tiny graph): 1T optimal
        res_1t = compute_thread_scaling_efficiency({1: 8.5, 2: 9.2, 4: 11.4})
        self.assertEqual(res_1t["recommended_edge_threads"], 1)
        self.assertEqual(res_1t["per_thread"]["1"]["speedup"], 1.0)
        self.assertEqual(res_1t["per_thread"]["1"]["parallel_efficiency"], 1.0)
        self.assertLess(res_1t["per_thread"]["2"]["speedup"], 1.0)

        # 2T sweet-spot case (4T saturates below 50% efficiency)
        res_2t = compute_thread_scaling_efficiency({1: 100.0, 2: 60.0, 4: 55.0})
        self.assertEqual(res_2t["recommended_edge_threads"], 2)
        self.assertAlmostEqual(res_2t["per_thread"]["2"]["speedup"], 1.6667, places=3)
        self.assertAlmostEqual(res_2t["per_thread"]["2"]["parallel_efficiency"], 0.8333, places=3)
        self.assertLess(res_2t["per_thread"]["4"]["parallel_efficiency"], 0.50)

        # Exact Amdahl p=0.80 curve: S(1)=1, S(2)=1/(0.2+0.4)=1.6667 (60ms), S(4)=1/(0.2+0.2)=2.5 (40ms)
        res_amdahl = compute_thread_scaling_efficiency({1: 100.0, 2: 60.0, 4: 40.0})
        self.assertAlmostEqual(res_amdahl["amdahl_parallel_fraction"], 0.8, places=4)
        self.assertAlmostEqual(res_amdahl["amdahl_serial_fraction"], 0.2, places=4)
        self.assertAlmostEqual(res_amdahl["amdahl_max_theoretical_speedup"], 5.0, places=2)
        self.assertEqual(res_amdahl["recommended_edge_threads"], 4)

        with self.assertRaises(ValueError):
            compute_thread_scaling_efficiency({})
        with self.assertRaises(ValueError):
            compute_thread_scaling_efficiency({1: -5.0})
        with self.assertRaises(ValueError):
            compute_thread_scaling_efficiency({0: 10.0})

    def test_summarize_pareto_dominance_exact_frontier_ties_and_shobdo_summary(self) -> None:
        from shobdo_interp.cross_modal import summarize_pareto_dominance

        models = [
            {"name": "Shobdo Voice Lite", "size_mb": 9.13, "latency_or_rtf": 0.023, "error_pct": 6.02},
            {"name": "Shobdo Voice Pro", "size_mb": 9.95, "latency_or_rtf": 0.034, "error_pct": 5.00},
            {"name": "Dominated Baseline A", "size_mb": 145.0, "latency_or_rtf": 0.18, "error_pct": 12.4},
            {"name": "Dominated Baseline B", "size_mb": 1800.0, "latency_or_rtf": 1.45, "error_pct": 11.8},
            {"name": "Server Teacher", "size_mb": 2400.0, "latency_or_rtf": 1.20, "error_pct": 3.50},
        ]
        res = summarize_pareto_dominance(models)
        self.assertEqual(res["total_models"], 5)
        self.assertEqual(
            set(res["frontier_names"]),
            {"Shobdo Voice Lite", "Shobdo Voice Pro", "Server Teacher"},
        )
        self.assertEqual(set(res["dominated_names"]), {"Dominated Baseline A", "Dominated Baseline B"})
        sh_sum = res["shobdo_summary"]
        self.assertEqual(sh_sum["shobdo_total"], 2)
        self.assertEqual(sh_sum["shobdo_on_frontier"], 2)
        self.assertEqual(sh_sum["shobdo_frontier_rate_pct"], 100.0)
        self.assertEqual(set(sh_sum["baselines_dominated_by_shobdo"]), {"Dominated Baseline A", "Dominated Baseline B"})
        self.assertEqual(sh_sum["shobdo_dominated_by_baseline"], [])

        # Exact tie: neither model dominates the other
        tied = summarize_pareto_dominance(
            [
                {"name": "Shobdo A", "size_mb": 10.0, "latency_or_rtf": 0.05, "error_pct": 5.0},
                {"name": "Shobdo B", "size_mb": 10.0, "latency_or_rtf": 0.05, "error_pct": 5.0},
            ]
        )
        self.assertEqual(len(tied["pareto_frontier"]), 2)
        self.assertEqual(len(tied["dominated_models"]), 0)

        with self.assertRaises(ValueError):
            summarize_pareto_dominance([{"name": "bad", "size_mb": float("nan"), "latency_or_rtf": 1.0, "error_pct": 1.0}])

    def test_audit_onnx_graph_anatomy_synthetic_mock_and_shipped_models(self) -> None:
        from shobdo_interp.cross_modal import (
            audit_onnx_graph_anatomy,
            extract_onnx_weight_tensors,
            weight_outlier_and_kurtosis_profile,
        )

        # 1. Synthetic valid ONNX binary (exercises pure-Python protobuf parser or real onnx if installed)
        with tempfile.TemporaryDirectory() as tmp:
            syn_path = Path(tmp) / "synthetic_test.onnx"
            syn_bytes = _build_synthetic_onnx_bytes()
            syn_path.write_bytes(syn_bytes)

            anat = audit_onnx_graph_anatomy(syn_path)
            self.assertEqual(anat["file"], "synthetic_test.onnx")
            self.assertEqual(anat["size_bytes"], len(syn_bytes))
            self.assertTrue(anat["under_30mb"])
            self.assertEqual(anat["node_count"], 5)
            self.assertEqual(anat["op_count"], 5)
            self.assertEqual(anat["conv_integer_count"], 1)
            self.assertFalse(anat["zero_conv_integer"])
            self.assertEqual(anat["quant_op_counts"]["qlinear_ops"], 1)
            self.assertEqual(anat["quant_op_counts"]["dynamic_quantize_linear"], 1)
            self.assertEqual(anat["quant_op_counts"]["matmul_integer"], 1)
            self.assertEqual(anat["parameter_count"], 16 + 16 + 4 + 2)
            self.assertEqual(anat["parameter_bytes"], 64 + 16 + 4 + 16)
            self.assertEqual(anat["graph_overhead_bytes"], len(syn_bytes) - 100)
            self.assertEqual(anat["precision_breakdown"]["FP32"]["params"], 16)
            self.assertEqual(anat["precision_breakdown"]["UINT8"]["params"], 16)
            self.assertEqual(anat["precision_breakdown"]["INT8"]["params"], 4)
            self.assertEqual(anat["precision_breakdown"]["INT64"]["params"], 2)
            self.assertEqual(anat["dsp_fp32_node_count"], 1)
            self.assertEqual(anat["inputs"], ["input_x"])
            self.assertEqual(anat["outputs"], ["output_y"])

            # Verify weight extraction on the synthetic ONNX file
            extracted = extract_onnx_weight_tensors(syn_path, include_1d=False, min_numel=4)
            self.assertIn("fp32_w", extracted)
            self.assertIn("uint8_w", extracted)
            self.assertNotIn("int64_idx", extracted)

            # 2. Explicitly verify the lazy `import onnx` code path using a mocked onnx module
            fake_onnx = types.ModuleType("onnx")
            fake_onnx.AttributeProto = types.SimpleNamespace(TENSOR=4)

            def _fake_load(_p: str):
                nodes = [
                    types.SimpleNamespace(name="vocoder_harmonic_dql", op_type="DynamicQuantizeLinear", attribute=[]),
                    types.SimpleNamespace(name="enc_matmul_int", op_type="MatMulInteger", attribute=[]),
                    types.SimpleNamespace(name="legacy_qlinear", op_type="QLinearMatMul", attribute=[]),
                    types.SimpleNamespace(name="bad_conv_int", op_type="ConvInteger", attribute=[]),
                    types.SimpleNamespace(name="act_relu", op_type="Relu", attribute=[]),
                ]
                inits = [
                    types.SimpleNamespace(name="fp32_w", data_type=1, dims=[4, 4], raw_data=b"\x00" * 64, float_data=[], int32_data=[], int64_data=[], double_data=[]),
                    types.SimpleNamespace(name="uint8_w", data_type=2, dims=[4, 4], raw_data=b"\x00" * 16, float_data=[], int32_data=[], int64_data=[], double_data=[]),
                    types.SimpleNamespace(name="int8_w", data_type=3, dims=[4], raw_data=b"\x00" * 4, float_data=[], int32_data=[], int64_data=[], double_data=[]),
                    types.SimpleNamespace(name="int64_idx", data_type=7, dims=[2], raw_data=b"\x00" * 16, float_data=[], int32_data=[], int64_data=[], double_data=[]),
                ]
                graph = types.SimpleNamespace(
                    node=nodes,
                    initializer=inits,
                    input=[types.SimpleNamespace(name="input_x")],
                    output=[types.SimpleNamespace(name="output_y")],
                )
                return types.SimpleNamespace(
                    ir_version=9,
                    opset_import=[types.SimpleNamespace(domain="", version=17)],
                    graph=graph,
                )

            fake_onnx.load = _fake_load
            with patch.dict(sys.modules, {"onnx": fake_onnx}):
                anat_lib = audit_onnx_graph_anatomy(syn_path)
            self.assertEqual(anat_lib["parser_backend"], "onnx")
            self.assertEqual(anat_lib["op_histogram"], anat["op_histogram"])
            self.assertEqual(anat_lib["precision_breakdown"], anat["precision_breakdown"])
            self.assertEqual(anat_lib["parameter_bytes"], anat["parameter_bytes"])
            self.assertEqual(anat_lib["graph_overhead_bytes"], anat["graph_overhead_bytes"])

        # 3. Real shipped Read ONNX models (fast <100ms verification against Wave C pinned op counts)
        read_det = REPO_ROOT / "web" / "models" / "shobdo-read-det-int8.onnx"
        read_rec = REPO_ROOT / "web" / "models" / "shobdo-read-rec-int8.onnx"
        if read_det.is_file() and read_rec.is_file():
            det_a = audit_onnx_graph_anatomy(read_det)
            rec_a = audit_onnx_graph_anatomy(read_rec)
            self.assertEqual(det_a["op_count"], 105)
            self.assertEqual(rec_a["op_count"], 341)
            self.assertEqual(det_a["conv_integer_count"], 0)
            self.assertEqual(rec_a["conv_integer_count"], 0)
            self.assertTrue(det_a["under_30mb"] and rec_a["under_30mb"])
            self.assertGreater(rec_a["quant_op_counts"]["matmul_integer"], 0)

            rec_w = extract_onnx_weight_tensors(read_rec, dequantize=True, max_tensors=6)
            rec_p = weight_outlier_and_kurtosis_profile(rec_w, pure_python_rank_cap=16)
            self.assertGreater(rec_p["layer_count"], 0)
            json.dumps(rec_p, allow_nan=False)

        with self.assertRaises(FileNotFoundError):
            audit_onnx_graph_anatomy(REPO_ROOT / "web" / "models" / "does-not-exist.onnx")

    def test_colab_exp_deep_interp_dry_run_py_compile_and_provenance(self) -> None:
        from scripts.verify_provenance import verify_registry_and_ast

        # 1. Syntax, py_compile, and no raw em-dashes
        for p in (CROSS_MODAL_PATH, DEEP_INTERP_SCRIPT):
            self.assertTrue(p.is_file(), f"Missing {p}")
            src = p.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", src, f"Raw em-dash found in {p}")
            ast.parse(src, filename=str(p))
            with tempfile.TemporaryDirectory() as tmp:
                py_compile.compile(str(p), cfile=str(Path(tmp) / f"{p.stem}.pyc"), doraise=True)

        # 2. --help and --dry-run CLI execution with strict JSON output
        help_res = subprocess.run(
            [sys.executable, str(DEEP_INTERP_SCRIPT), "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(help_res.returncode, 0, help_res.stderr)

        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "interp_deep_v1.json"
            dry_res = subprocess.run(
                [sys.executable, str(DEEP_INTERP_SCRIPT), "--dry-run", "--out", str(out_json)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(dry_res.returncode, 0, f"stdout={dry_res.stdout}\nstderr={dry_res.stderr}")
            self.assertTrue(out_json.is_file())
            payload = json.loads(out_json.read_text(encoding="utf-8"))

        # Verify strict JSON roundtrip (allow_nan=False) and required sections
        json.dumps(payload, allow_nan=False)
        self.assertEqual(payload["experiment_id"], "EXP-INTERP-001")
        self.assertEqual(payload["mode"], "dry_run")

        # Synthetic weight profile confirms DSP vocoder kurtosis > SVTR-LCNet kurtosis
        w_layers = payload["synthetic_weight_profile"]["layers"]
        self.assertGreater(
            w_layers["voice.vocoder.harmonic_proj"]["excess_kurtosis"],
            w_layers["read.svtr_lcnet.block0.conv"]["excess_kurtosis"],
        )

        # Synthetic CKA matrix confirms 4x4 symmetry & Loop 2 -> Loop 3 min transition
        cka = payload["synthetic_cross_layer_cka"]
        self.assertEqual(cka["num_layers"], 4)
        self.assertEqual(cka["min_adjacent_transition"]["from_name"], "loop_2")
        self.assertEqual(cka["min_adjacent_transition"]["to_name"], "loop_3")

        # All 4 modalities present in thread scaling & Pareto dominance
        self.assertEqual(
            set(payload["thread_scaling"]["modalities"].keys()),
            {"voice_v2_lite", "sense_v2", "ear_v12_fc22", "read_v2"},
        )
        self.assertEqual(
            set(payload["pareto_dominance"]["by_modality"].keys()),
            {"voice", "sense", "ear", "read"},
        )
        self.assertGreater(payload["pareto_dominance"]["cross_family_totals"]["shobdo_on_frontier"], 0)

        # 3. Clean-room provenance check (0 violations)
        prov = verify_registry_and_ast(REPO_ROOT)
        self.assertEqual(prov["violations"], [], f"Provenance violations: {prov['violations']}")


if __name__ == "__main__":
    unittest.main()
