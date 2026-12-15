"""Pure-Python unit test suite for scripts/colab_exp_causal_interp.py (EXP-INTERP-002)."""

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

SCRIPT_PATH = REPO_ROOT / "scripts" / "colab_exp_causal_interp.py"
TEST_PATH = Path(__file__).resolve()


# Minimal protobuf wire helpers for constructing valid synthetic ONNX test files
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


def _pb_node(op_type: str, name: str, inputs: list[str], outputs: list[str]) -> bytes:
    body = bytearray()
    for inp in inputs:
        body.extend(_pb_str(1, inp))
    for out in outputs:
        body.extend(_pb_str(2, out))
    body.extend(_pb_str(3, name))
    body.extend(_pb_str(4, op_type))
    return bytes(body)


def _pb_tensor(name: str, dtype: int, dims: list[int], raw_data: bytes) -> bytes:
    body = bytearray()
    for d in dims:
        body.extend(_pb_int(1, d))
    body.extend(_pb_int(2, dtype))
    body.extend(_pb_str(8, name))
    body.extend(_pb_bytes(9, raw_data))
    return bytes(body)


def _build_synthetic_looped_encoder_onnx() -> bytes:
    """Build a minimal 4-loop ONNX encoder with loop_0..loop_3 naming and final_norm -> cross_k_0."""
    nodes = [
        _pb_node("Identity", "/loop_0/out", ["src_ids"], ["loop_0_hidden"]),
        _pb_node("Identity", "/loop_1/out", ["loop_0_hidden"], ["loop_1_hidden"]),
        _pb_node("Identity", "/loop_2/out", ["loop_1_hidden"], ["loop_2_hidden"]),
        _pb_node("Identity", "/loop_3/out", ["loop_2_hidden"], ["loop_3_hidden"]),
        _pb_node("Pow", "/encoder/final_norm/Pow", ["loop_3_hidden", "c_two"], ["fn_pow"]),
        _pb_node("Mul", "/encoder/final_norm/Mul_1", ["fn_pow", "model.encoder.final_norm.weight"], ["fn_scaled"]),
        _pb_node("Mul", "/encoder/Mul_5", ["fn_scaled", "src_mask"], ["enc_out"]),
        _pb_node("MatMulInteger", "/cross_k_0/MatMul_quant", ["enc_out", "ck_w_quantized"], ["cross_k_0"]),
    ]
    inits = [
        _pb_tensor("c_two", 1, [1], struct.pack("<1f", 2.0)),
        _pb_tensor("model.encoder.final_norm.weight", 1, [4], struct.pack("<4f", 1.0, 1.0, 1.0, 1.0)),
        _pb_tensor("ck_w_quantized", 2, [4, 4], bytes([128 + i for i in range(16)])),
        _pb_tensor("ck_w_scale", 1, [4], struct.pack("<4f", 0.01, 0.01, 0.01, 0.01)),
        _pb_tensor("ck_w_zero_point", 2, [4], bytes([128, 128, 128, 128])),
    ]
    graph = bytearray()
    for n in nodes:
        graph.extend(_pb_bytes(1, n))
    graph.extend(_pb_str(2, "synthetic_looped_encoder"))
    for t in inits:
        graph.extend(_pb_bytes(5, t))
    for inp in ("src_ids", "src_feats", "src_mask"):
        graph.extend(_pb_bytes(11, _pb_str(1, inp)))
    graph.extend(_pb_bytes(12, _pb_str(1, "cross_k_0")))
    opset = _pb_str(1, "") + _pb_int(2, 17)
    return _pb_int(1, 9) + _pb_bytes(7, bytes(graph)) + _pb_bytes(8, opset)


def _build_synthetic_ptq_onnx() -> bytes:
    """Build a synthetic ONNX binary containing dsp_vocoder (heavy outlier FP32) and attention (clean UINT8)."""
    rng = random.Random(99)
    dsp_vals = [rng.gauss(0.0, 0.02) for _ in range(64)]
    dsp_vals[0] = 18.0
    dsp_vals[13] = -15.0
    attn_q = bytes(range(16, 240, 2))[:64]
    conv_vals = [rng.uniform(-0.2, 0.2) for _ in range(64)]

    nodes = [
        _pb_node("MatMul", "/harmonic/MatMul", ["x", "onnx::MatMul_10"], ["h_out"]),
        _pb_node("MatMulInteger", "/blocks.0/qkv/MatMul_quant", ["x_q", "onnx::MatMul_20_quantized"], ["a_out"]),
        _pb_node("Conv", "/cnn/cnn.0/Conv", ["x", "onnx::Conv_30"], ["c_out"]),
    ]
    inits = [
        _pb_tensor("onnx::MatMul_10", 1, [8, 8], struct.pack("<64f", *dsp_vals)),
        _pb_tensor("onnx::MatMul_20_quantized", 2, [8, 8], attn_q),
        _pb_tensor("onnx::MatMul_20_scale", 1, [8], struct.pack("<8f", *([0.005] * 8))),
        _pb_tensor("onnx::MatMul_20_zero_point", 2, [8], bytes([128] * 8)),
        _pb_tensor("onnx::Conv_30", 1, [4, 4, 2, 2], struct.pack("<64f", *conv_vals)),
    ]
    graph = bytearray()
    for n in nodes:
        graph.extend(_pb_bytes(1, n))
    graph.extend(_pb_str(2, "synthetic_ptq_shard"))
    for t in inits:
        graph.extend(_pb_bytes(5, t))
    graph.extend(_pb_bytes(11, _pb_str(1, "x")))
    graph.extend(_pb_bytes(12, _pb_str(1, "h_out")))
    opset = _pb_str(1, "") + _pb_int(2, 17)
    return _pb_int(1, 9) + _pb_bytes(7, bytes(graph)) + _pb_bytes(8, opset)


class TestCausalInterpSuite(unittest.TestCase):
    def test_static_hygiene_stdlib_top_level_imports_no_emdash_and_provenance(self) -> None:
        from scripts.verify_provenance import verify_registry_and_ast

        emdash = chr(0x2014)
        for path in (SCRIPT_PATH, TEST_PATH):
            self.assertTrue(path.is_file(), f"Missing {path}")
            src = path.read_text(encoding="utf-8")
            self.assertNotIn(emdash, src, f"Disallowed Unicode em-dash found in {path}")
            tree = ast.parse(src, filename=str(path))
            with tempfile.TemporaryDirectory() as tmp:
                py_compile.compile(str(path), cfile=str(Path(tmp) / f"{path.stem}.pyc"), doraise=True)

            if path == SCRIPT_PATH:
                stdlib_names = set(sys.stdlib_module_names)
                for node in tree.body:
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            top = alias.name.split(".")[0]
                            self.assertIn(top, stdlib_names, f"Non-stdlib top-level import {top!r}")
                    elif isinstance(node, ast.ImportFrom):
                        if node.module:
                            top = node.module.split(".")[0]
                            self.assertIn(top, stdlib_names, f"Non-stdlib top-level from-import {top!r}")

        prov = verify_registry_and_ast(REPO_ROOT)
        self.assertEqual(prov["violations"], [], f"Provenance violations: {prov['violations']}")

    def test_discover_sense_encoder_loops_real_shipped_and_synthetic_fallback(self) -> None:
        from scripts.colab_exp_causal_interp import discover_sense_encoder_loops

        # 1. Synthetic fallback ONNX graph (loop_0..loop_3 naming)
        with tempfile.TemporaryDirectory() as tmp:
            syn_enc = Path(tmp) / "syn_encoder.onnx"
            syn_enc.write_bytes(_build_synthetic_looped_encoder_onnx())
            syn_disc = discover_sense_encoder_loops(syn_enc, expected_loops=4)
            self.assertEqual(
                syn_disc["loop_tensors"],
                ["loop_0_hidden", "loop_1_hidden", "loop_2_hidden", "loop_3_hidden"],
            )
            self.assertEqual(syn_disc["num_loops"], 4)
            self.assertEqual(syn_disc["early_exit_plan"]["loop_1"]["kept_nodes"], 5)
            self.assertEqual(syn_disc["early_exit_plan"]["loop_4"]["kept_nodes"], 8)

        # 2. Real shipped Sense v2 encoder binary
        real_enc = REPO_ROOT / "web" / "models" / "shobdo-sense-encoder-int8.onnx"
        if real_enc.is_file():
            disc = discover_sense_encoder_loops(real_enc, expected_loops=4)
            self.assertEqual(disc["num_loops"], 4)
            self.assertEqual(
                disc["loop_tensors"],
                [
                    "/encoder/blocks.5/Mul_13_output_0",
                    "/encoder/blocks.5_1/Mul_13_output_0",
                    "/encoder/blocks.5_2/Mul_13_output_0",
                    "/encoder/blocks.5_3/Mul_13_output_0",
                ],
            )
            self.assertEqual(disc["half_inp_tensor"], "/encoder/Mul_2_output_0")
            self.assertEqual(disc["enc_out_tensor"], "/encoder/Mul_11_output_0")
            self.assertEqual(len(disc["cross_kv_outputs"]), 16)
            self.assertTrue(disc["aux_heads"]["loop2_region_logits_present"])
            self.assertTrue(disc["aux_heads"]["decoder_step0_region_tokens_available"])

            # Verify exact monotonic early-exit op pruning (Loop 1 without reg_bias -> Loops 2..4)
            ee = disc["early_exit_plan"]
            self.assertEqual(ee["loop_1"]["matmul_integer_ops"], 41)
            self.assertEqual(ee["loop_2"]["matmul_integer_ops"], 68)
            self.assertEqual(ee["loop_3"]["matmul_integer_ops"], 92)
            self.assertEqual(ee["loop_4"]["matmul_integer_ops"], 116)
            self.assertEqual(ee["loop_1"]["conv_ops"], 12)
            self.assertEqual(ee["loop_4"]["conv_ops"], 48)
            for k in ("loop_1", "loop_2", "loop_3", "loop_4"):
                self.assertEqual(ee[k]["boundary_inputs"], ["src_feats", "src_ids", "src_mask"])

            # Verify suffix patching boundaries (zero dependency on src_ids/src_feats!)
            res_bnd = disc.get("residual_boundary_tensor") or disc["half_inp_tensor"]
            reg_bnd = disc.get("reg_bias_tensor") or ""
            sf = disc["suffix_patching_plan"]
            for k, h_t in (
                ("from_loop_1", "/encoder/blocks.5/Mul_13_output_0"),
                ("from_loop_2", "/encoder/blocks.5_1/Mul_13_output_0"),
                ("from_loop_3", "/encoder/blocks.5_2/Mul_13_output_0"),
            ):
                expected = {res_bnd, h_t, "src_mask"}
                if k == "from_loop_3" and reg_bnd:
                    expected.add(reg_bnd)
                self.assertEqual(sf[k]["boundary_inputs"], sorted(expected))
            expected_4 = {"/encoder/blocks.5_3/Mul_13_output_0", "src_mask"}
            if reg_bnd:
                expected_4.add(reg_bnd)
            self.assertEqual(sf["from_loop_4"]["boundary_inputs"], sorted(expected_4))
            self.assertGreater(sf["from_loop_1"]["kept_nodes"], sf["from_loop_2"]["kept_nodes"])
            self.assertGreater(sf["from_loop_2"]["kept_nodes"], sf["from_loop_3"]["kept_nodes"])
            self.assertGreater(sf["from_loop_3"]["kept_nodes"], sf["from_loop_4"]["kept_nodes"])

    def test_mocked_onnx_graph_surgery_builders(self) -> None:
        from scripts.colab_exp_causal_interp import (
            build_all_loops_probe_encoder_onnx,
            build_early_exit_encoder_onnx,
            build_patching_suffix_encoder_onnx,
        )

        saved_models: dict[str, Any] = {}

        def _mk_model():
            nodes = [
                types.SimpleNamespace(op_type="Add", name="/enc/embed", input=["src_ids", "src_feats"], output=["inp"]),
                types.SimpleNamespace(op_type="Mul", name="/enc/half", input=["inp", "c_half"], output=["half_inp"]),
                types.SimpleNamespace(op_type="MatMulInteger", name="/enc/l1", input=["inp", "w1"], output=["h1"]),
                types.SimpleNamespace(op_type="Add", name="/enc/mix2", input=["h1", "half_inp"], output=["m2"]),
                types.SimpleNamespace(op_type="MatMulInteger", name="/enc/l2", input=["m2", "w2"], output=["h2"]),
                types.SimpleNamespace(op_type="Pow", name="/enc/final_norm/Pow", input=["h2"], output=["fn_p"]),
                types.SimpleNamespace(op_type="Mul", name="/enc/final_norm/Mul", input=["h2", "fn_p"], output=["fn_m"]),
                types.SimpleNamespace(op_type="Mul", name="/enc/mask_mul", input=["fn_m", "src_mask"], output=["enc_out"]),
                types.SimpleNamespace(op_type="MatMulInteger", name="/cross_k_0", input=["enc_out", "w_ck"], output=["cross_k_0"]),
            ]
            inits = [
                types.SimpleNamespace(name="c_half"),
                types.SimpleNamespace(name="w1"),
                types.SimpleNamespace(name="w2"),
                types.SimpleNamespace(name="w_ck"),
            ]
            inputs = [
                types.SimpleNamespace(name="src_ids"),
                types.SimpleNamespace(name="src_feats"),
                types.SimpleNamespace(name="src_mask"),
            ]
            outputs = [types.SimpleNamespace(name="cross_k_0")]
            vis = [types.SimpleNamespace(name="h1"), types.SimpleNamespace(name="h2")]
            graph = types.SimpleNamespace(node=nodes, initializer=inits, input=inputs, output=outputs, value_info=vis)
            return types.SimpleNamespace(graph=graph)

        fake_onnx = types.ModuleType("onnx")
        fake_onnx.TensorProto = types.SimpleNamespace(FLOAT=1)
        fake_onnx.helper = types.SimpleNamespace(
            make_tensor_value_info=lambda name, dt, shape: types.SimpleNamespace(name=name, dt=dt, shape=shape)
        )
        fake_onnx.load = lambda _p: _mk_model()
        fake_onnx.save = lambda m, p: saved_models.__setitem__(str(p), m)

        discovery = {
            "loop_tensors": ["h1", "h2"],
            "inp_embed_tensor": "inp",
            "half_inp_tensor": "half_inp",
            "enc_out_tensor": "enc_out",
            "final_norm_start_node_idx": 5,
            "aux_heads": {"loop2_region_logits_tensor": None, "halt_logits_tensor": None},
        }

        with patch.dict(sys.modules, {"onnx": fake_onnx}), tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            # 1. Early-exit at Loop 1 prunes Loop 2 + half_inp and rewires h2 -> h1
            r_ee = build_early_exit_encoder_onnx(td / "src.onnx", td / "ee1.onnx", discovery, exit_loop=1)
            m_ee = saved_models[str(td / "ee1.onnx")]
            ee_node_names = [n.name for n in m_ee.graph.node]
            self.assertNotIn("/enc/l2", ee_node_names)
            self.assertNotIn("/enc/mix2", ee_node_names)
            self.assertIn("/enc/l1", ee_node_names)
            self.assertIn("/enc/final_norm/Pow", ee_node_names)
            fn_pow = next(n for n in m_ee.graph.node if n.name == "/enc/final_norm/Pow")
            self.assertEqual(fn_pow.input, ["h1"])
            self.assertEqual(r_ee["matmul_integer_ops"], 2)

            # 2. All-loops probe exposes h1, h2, inp, half_inp, enc_out + cross_k_0
            r_pr = build_all_loops_probe_encoder_onnx(td / "src.onnx", td / "probe.onnx", discovery, d_model=512)
            m_pr = saved_models[str(td / "probe.onnx")]
            out_names = [o.name for o in m_pr.graph.output]
            self.assertEqual(set(out_names), {"cross_k_0", "h1", "h2", "inp", "half_inp", "enc_out"})
            self.assertEqual(r_pr["total_outputs"], 6)

            # 3. Suffix patching from Loop 1 stops at h1, half_inp, src_mask and prunes Loop 1 + embed
            r_sf = build_patching_suffix_encoder_onnx(td / "src.onnx", td / "sf1.onnx", discovery, patch_loop=1, d_model=512)
            m_sf = saved_models[str(td / "sf1.onnx")]
            self.assertEqual(r_sf["inputs"], ["h1", "half_inp", "src_mask"])
            self.assertNotIn("/enc/l1", [n.name for n in m_sf.graph.node])
            self.assertIn("/enc/l2", [n.name for n in m_sf.graph.node])

    def test_act_pareto_summary_and_text_metrics(self) -> None:
        from scripts.colab_exp_causal_interp import (
            BUILTIN_SENSE_MODE_PROBES,
            SENSE_10_MODES,
            compute_act_pareto_summary,
            compute_cer_and_exact,
            edit_distance,
            extract_region_tag,
            normalize_bn_text,
        )

        # Verify all 10 Sense modes have rich curated ground-truth probes
        self.assertEqual(len(SENSE_10_MODES), 10)
        for mode in SENSE_10_MODES:
            self.assertGreaterEqual(len(BUILTIN_SENSE_MODE_PROBES[mode]), 8)
            for src, ref in BUILTIN_SENSE_MODE_PROBES[mode]:
                self.assertTrue(src.strip() and ref.strip())

        # Nukta composition & edit distance
        self.assertEqual(normalize_bn_text("বা\u09a1\u09bcি  যাব"), "বা\u09dcি যাব")
        self.assertEqual(edit_distance("kitten", "sitting"), 3)
        self.assertEqual(extract_region_tag("[Sylhet] তোমার নাম কী? | What is your name?"), "Sylhet")

        cer = compute_cer_and_exact(["আমি বাংলায় গান গাই।", "ঢাকা"], ["আমি বাংলায় গান গাই।", "ঢাকা"])
        self.assertEqual(cer["cer_pct"], 0.0)
        self.assertEqual(cer["exact_pct"], 100.0)

        # ACT Pareto: <punct> converges at Loop 1 (<1pp delta), <g2p> at Loop 2, <dialect> needs Loop 4
        per_mode = {
            "<punct>": {
                "loop_1": {"loop": 1, "cer_pct": 1.8, "encoder_ms": 6.0, "relative_encoder_flops": 0.25, "agreement_with_loop4_pct": 92.0},
                "loop_2": {"loop": 2, "cer_pct": 1.2, "encoder_ms": 11.0, "relative_encoder_flops": 0.50, "agreement_with_loop4_pct": 97.0},
                "loop_3": {"loop": 3, "cer_pct": 1.1, "encoder_ms": 16.0, "relative_encoder_flops": 0.75, "agreement_with_loop4_pct": 99.0},
                "loop_4": {"loop": 4, "cer_pct": 1.1, "encoder_ms": 22.0, "relative_encoder_flops": 1.00, "agreement_with_loop4_pct": 100.0},
            },
            "<g2p>": {
                "loop_1": {"loop": 1, "cer_pct": 3.5, "encoder_ms": 6.0, "relative_encoder_flops": 0.25, "agreement_with_loop4_pct": 75.0},
                "loop_2": {"loop": 2, "cer_pct": 1.4, "encoder_ms": 11.0, "relative_encoder_flops": 0.50, "agreement_with_loop4_pct": 95.0},
                "loop_3": {"loop": 3, "cer_pct": 1.0, "encoder_ms": 16.0, "relative_encoder_flops": 0.75, "agreement_with_loop4_pct": 98.0},
                "loop_4": {"loop": 4, "cer_pct": 0.9, "encoder_ms": 22.0, "relative_encoder_flops": 1.00, "agreement_with_loop4_pct": 100.0},
            },
            "<dialect>": {
                "loop_1": {"loop": 1, "cer_pct": 35.0, "encoder_ms": 6.0, "relative_encoder_flops": 0.25, "agreement_with_loop4_pct": 25.0},
                "loop_2": {"loop": 2, "cer_pct": 24.0, "encoder_ms": 11.0, "relative_encoder_flops": 0.50, "agreement_with_loop4_pct": 55.0},
                "loop_3": {"loop": 3, "cer_pct": 20.5, "encoder_ms": 16.0, "relative_encoder_flops": 0.75, "agreement_with_loop4_pct": 80.0},
                "loop_4": {"loop": 4, "cer_pct": 18.2, "encoder_ms": 22.0, "relative_encoder_flops": 1.00, "agreement_with_loop4_pct": 100.0},
            },
        }
        summary = compute_act_pareto_summary(per_mode, cer_tolerance_pp=1.0)
        self.assertEqual(summary["per_mode_optimal"]["<punct>"]["optimal_exit_loop"], 1)
        self.assertEqual(summary["per_mode_optimal"]["<g2p>"]["optimal_exit_loop"], 2)
        self.assertEqual(summary["per_mode_optimal"]["<dialect>"]["optimal_exit_loop"], 4)
        self.assertEqual(set(summary["early_converging_modes"]), {"<punct>", "<g2p>"})
        self.assertEqual(summary["deep_reasoning_modes"], ["<dialect>"])
        self.assertAlmostEqual(summary["mean_relative_encoder_flops"], (0.25 + 0.50 + 1.00) / 3.0, places=3)
        self.assertGreater(summary["mean_encoder_flops_saved_pct"], 40.0)

    def test_causal_patching_primitives_and_representation_probing(self) -> None:
        from scripts.colab_exp_causal_interp import (
            BANGLA_REGIONS,
            BUILTIN_DIALECT_PARALLEL_GROUPS,
            align_and_patch_sequence_py,
            build_matched_dialect_pairs,
            compute_fisher_discriminant_ratio,
            compute_grouped_ridge_probe_accuracy,
            compute_linear_cka,
            compute_logit_diff_recovery,
            compute_silhouette_score,
        )

        # 1. Balanced 20-direction matched minimal pairs across all 5 Bangladeshi regions
        pairs = build_matched_dialect_pairs(list(BUILTIN_DIALECT_PARALLEL_GROUPS), max_pairs_per_direction=2, seed=42)
        self.assertEqual(len(pairs), 40)
        dirs = {(p["region_a"], p["region_b"]) for p in pairs}
        self.assertEqual(len(dirs), len(BANGLA_REGIONS) * (len(BANGLA_REGIONS) - 1))
        for p in pairs:
            self.assertNotEqual(p["region_a"], p["region_b"])
            self.assertNotEqual(p["text_a"], p["text_b"])
            self.assertTrue(p["standard_bangla"])

        # 2. Sequence alignment & mean-pooled shift patching
        h_a = [[float(i), float(-i)] for i in range(5)]
        h_b = [[float(10 + j), float(20 + j)] for j in range(9)]
        patched_seq = align_and_patch_sequence_py(h_a, h_b, mode="sequence_aligned")
        self.assertEqual(len(patched_seq), 5)
        self.assertEqual(patched_seq[0], h_b[0])      # exact mode token preserved
        self.assertEqual(patched_seq[-1], h_b[-1])    # exact EOS token preserved
        self.assertEqual(patched_seq[2], h_b[4])      # exact interior midpoint alignment

        patched_mean = align_and_patch_sequence_py(h_a, h_b, mode="mean_pooled_shift")
        mean_patched = [sum(row[c] for row in patched_mean) / len(patched_mean) for c in range(2)]
        mean_b = [sum(row[c] for row in h_b) / len(h_b) for c in range(2)]
        for x, y in zip(mean_patched, mean_b):
            self.assertAlmostEqual(x, y, places=6)

        with self.assertRaises(ValueError):
            align_and_patch_sequence_py([], h_b)
        with self.assertRaises(ValueError):
            align_and_patch_sequence_py(h_a, h_b, mode="unknown_mode")

        # 3. Causal Logit Diff Recovery
        self.assertAlmostEqual(compute_logit_diff_recovery(-4.0, 4.0, -4.0), 0.0, places=5)
        self.assertAlmostEqual(compute_logit_diff_recovery(-4.0, 4.0, 4.0), 1.0, places=5)
        self.assertAlmostEqual(compute_logit_diff_recovery(-4.0, 4.0, 0.0), 0.5, places=5)
        self.assertIsNone(compute_logit_diff_recovery(1.0, 1.05, 1.02, min_delta=0.25))

        # 4. Separable vs noisy 5-class representation probing (Fisher, Silhouette, Grouped-CV Ridge Probe, CKA)
        rng = random.Random(7)
        labels = [BANGLA_REGIONS[i % 5] for i in range(30)]
        groups = [f"meaning_{i // 5}" for i in range(30)]
        sep_vecs = [
            [(5.0 if j == (i % 5) else 0.0) + rng.gauss(0.0, 0.15) for j in range(10)]
            for i in range(30)
        ]
        noisy_vecs = [[rng.gauss(0.0, 1.0) for _ in range(10)] for _ in range(30)]

        fdr_sep = compute_fisher_discriminant_ratio(sep_vecs, labels)
        fdr_noisy = compute_fisher_discriminant_ratio(noisy_vecs, labels)
        self.assertGreater(fdr_sep, 20.0)
        self.assertLess(fdr_noisy, 1.0)

        sil_sep = compute_silhouette_score(sep_vecs, labels, metric="cosine")
        sil_noisy = compute_silhouette_score(noisy_vecs, labels, metric="cosine")
        self.assertGreater(sil_sep, 0.85)
        self.assertLess(sil_noisy, 0.25)

        probe_sep = compute_grouped_ridge_probe_accuracy(sep_vecs, labels, groups, ridge_lambda=1.0)
        self.assertTrue(probe_sep["grouped_by_meaning"])
        self.assertEqual(probe_sep["n_folds"], 6)
        self.assertEqual(probe_sep["accuracy_pct"], 100.0)

        self.assertAlmostEqual(compute_linear_cka(sep_vecs, sep_vecs), 1.0, places=5)

    def test_roofline_statistics_amdahl_and_recommended_threads(self) -> None:
        from scripts.colab_exp_causal_interp import summarize_roofline_measurements

        # Exact Amdahl p=0.80 curve over 1T/2T/4T/8T:
        # S(1)=1 (100ms), S(2)=1.6667 (60ms, eff=83.3%), S(4)=2.5 (40ms, eff=62.5%), S(8)=3.3333 (30ms, eff=41.7% < 50%)
        res = summarize_roofline_measurements(
            {
                1: [98.0, 99.0, 100.0, 101.0, 102.0],
                2: [58.0, 59.0, 60.0, 61.0, 62.0],
                4: [38.0, 39.0, 40.0, 41.0, 42.0],
                8: [28.0, 29.0, 30.0, 31.0, 32.0],
            },
            {1: 120.0, 2: 124.0, 4: 130.0, 8: 142.0},
        )
        self.assertEqual(res["recommended_threads"], 4)
        self.assertAlmostEqual(res["amdahl_parallel_fraction"], 0.80, places=3)
        self.assertAlmostEqual(res["amdahl_serial_fraction"], 0.20, places=3)
        self.assertAlmostEqual(res["amdahl_max_theoretical_speedup"], 5.0, places=1)
        t4 = res["per_thread"]["4"]
        self.assertLessEqual(t4["min_ms"], t4["p50_ms"])
        self.assertLessEqual(t4["p50_ms"], t4["p95_ms"])
        self.assertLessEqual(t4["p95_ms"], t4["p99_ms"])
        self.assertLessEqual(t4["p99_ms"], t4["max_ms"])
        self.assertAlmostEqual(t4["throughput_qps"], 25.0, places=2)
        self.assertAlmostEqual(t4["speedup_vs_1t"], 2.5, places=3)
        self.assertAlmostEqual(t4["amdahl_efficiency_pct"], 62.5, places=2)

        # Tiny streaming Ear contention case -> 1T optimal
        res_1t = summarize_roofline_measurements(
            {1: [8.0, 8.2, 8.4], 2: [8.8, 9.0, 9.2], 4: [10.4, 10.6, 10.8], 8: [13.0, 13.2, 13.5]}
        )
        self.assertEqual(res_1t["recommended_threads"], 1)

        with self.assertRaises(ValueError):
            summarize_roofline_measurements({})
        with self.assertRaises(ValueError):
            summarize_roofline_measurements({1: [float("nan")]})

    def test_ptq_module_classification_sqnr_and_real_shard_audit(self) -> None:
        from scripts.colab_exp_causal_interp import (
            analyze_shard_ptq_anatomy,
            classify_tensor_module,
            compute_fp32_simulated_ptq_sqnr_db,
            compute_int8_quantized_sqnr_db,
            rank_module_ptq_sensitivity,
        )

        # 1. Exact module classification across all 7 canonical modules
        self.assertEqual(classify_tensor_module("onnx::MatMul_2791", [("MatMul", "/harmonic/MatMul")]), "dsp_vocoder")
        self.assertEqual(classify_tensor_module("onnx::MatMul_2987_quantized", [("Gather", ""), ("MatMulInteger", "/lm_head/MatMul_quant")]), "output_head")
        self.assertEqual(classify_tensor_module("model.encoder.char_emb.weight", [("Gather", "/encoder/char_emb/Gather")]), "embedding")
        self.assertEqual(classify_tensor_module("model.encoder.blocks.0.norm1.weight", [("Mul", "/encoder/blocks.0/norm1/Mul_1")]), "norm")
        self.assertEqual(classify_tensor_module("onnx::Conv_413", [("Conv", "/cnn/cnn.9/Conv")]), "conv")
        self.assertEqual(classify_tensor_module("onnx::MatMul_5436_quantized", [("MatMulInteger", "/encoder/blocks.0/qkv/MatMul_quant")]), "attention")
        self.assertEqual(classify_tensor_module("onnx::MatMul_5469_quantized", [("MatMulInteger", "/encoder/blocks.0/ff_in/MatMul_quant")]), "ffn")

        # 2. SQNR (dB) mathematical verification
        rng = random.Random(123)
        # Uniform full-range UINT8 centered at 127.5 matches textbook 8-bit uniform SQNR (~48.1 dB)
        unif_q = [float(i % 256) for i in range(1024)]
        int8_unif = compute_int8_quantized_sqnr_db(unif_q, [32, 32], [0.01] * 32, [127.5] * 32)
        self.assertGreater(int8_unif["sqnr_db"], 47.0)
        self.assertLess(int8_unif["sqnr_db"], 49.0)

        # Heavy-tailed DSP outlier matrix has much lower simulated PTQ SQNR than uniform Conv matrix
        dsp_w = [rng.gauss(0.0, 0.20) for _ in range(512)]
        for c in range(8):
            dsp_w[c] = 5.5
            dsp_w[8 + c] = -4.8
            dsp_w[16 + c] = 3.2
        clean_w = [rng.uniform(-0.2, 0.2) for _ in range(512)]
        dsp_stats = compute_fp32_simulated_ptq_sqnr_db(dsp_w, [64, 8])
        clean_stats = compute_fp32_simulated_ptq_sqnr_db(clean_w, [64, 8])
        self.assertLess(dsp_stats["sqnr_db"], clean_stats["sqnr_db"] - 8.0)
        self.assertGreater(dsp_stats["excess_kurtosis"], 15.0)
        self.assertGreater(dsp_stats["dynamic_range_db"], 48.16)

        # 3. Synthetic binary ONNX shard end-to-end PTQ audit
        with tempfile.TemporaryDirectory() as tmp:
            syn_path = Path(tmp) / "syn_ptq.onnx"
            syn_path.write_bytes(_build_synthetic_ptq_onnx())
            rep = analyze_shard_ptq_anatomy(syn_path, family="voice", label="Synthetic Voice")
            self.assertEqual(rep["status"], "ok")
            self.assertEqual(rep["modules"]["dsp_vocoder"]["quantization_sensitivity_rank"], 1)
            self.assertEqual(rep["modules"]["dsp_vocoder"]["fp32_param_share_pct"], 100.0)
            self.assertEqual(rep["modules"]["attention"]["int8_param_share_pct"], 100.0)
            json.dumps(rep, allow_nan=False)

        # 4. Real shipped Read Det + Voice v2 Lite shards (fast verification against live binaries)
        voice_lite = REPO_ROOT / "web" / "models" / "shobdo-voice-v2-lite-int8.onnx"
        if voice_lite.is_file():
            vrep = analyze_shard_ptq_anatomy(voice_lite, family="voice", label="Voice v2 Lite")
            self.assertTrue(vrep["under_30mb_cap"])
            self.assertEqual(vrep["modules"]["dsp_vocoder"]["fp32_param_share_pct"], 100.0)
            self.assertEqual(vrep["modules"]["dsp_vocoder"]["int8_param_share_pct"], 0.0)
            self.assertGreater(vrep["modules"]["attention"]["int8_param_share_pct"], 90.0)
            self.assertGreater(vrep["modules"]["ffn"]["int8_param_share_pct"], 90.0)
            json.dumps(vrep, allow_nan=False)

        ranked = rank_module_ptq_sensitivity(
            {
                "dsp_vocoder": {"total_params": 1000, "weight_sqnr_db": 28.0, "dynamic_range_db": 70.0, "excess_kurtosis": 50.0},
                "ffn": {"total_params": 10000, "weight_sqnr_db": 45.0, "dynamic_range_db": 42.0, "excess_kurtosis": 1.0},
                "empty_mod": {"total_params": 0, "weight_sqnr_db": 48.16, "dynamic_range_db": 0.0, "excess_kurtosis": 0.0},
            }
        )
        self.assertEqual(ranked["dsp_vocoder"]["quantization_sensitivity_rank"], 1)
        self.assertEqual(ranked["ffn"]["quantization_sensitivity_rank"], 2)
        self.assertIsNone(ranked["empty_mod"]["quantization_sensitivity_rank"])

    def test_cli_help_dry_run_schema_and_error_handling(self) -> None:
        from scripts.colab_exp_causal_interp import (
            BANGLA_REGIONS,
            PTQ_MODULES,
            ROOFLINE_ENGINES,
            SENSE_10_MODES,
        )

        # 1. --help exits 0
        help_res = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(help_res.returncode, 0, help_res.stderr)

        # 2. Invalid CLI flags fail cleanly with exit code 2
        bad_exp = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "--dry-run", "--experiments", "invalid_exp"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(bad_exp.returncode, 2)

        bad_thr = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "--dry-run", "--threads", "0,2"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(bad_thr.returncode, 2)

        # 3. Full --dry-run produces complete strict finite causal_interp_v2.json
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            res = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--dry-run",
                    "--out-dir",
                    str(out_dir),
                    "--threads",
                    "1,2,4,8",
                    "--repeats",
                    "15",
                    "--seed",
                    "20261209",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, f"stdout={res.stdout}\nstderr={res.stderr}")
            out_json = out_dir / "causal_interp_v2.json"
            self.assertTrue(out_json.is_file())
            payload = json.loads(out_json.read_text(encoding="utf-8"))

            # Strict finite roundtrip (allow_nan=False)
            json.dumps(payload, allow_nan=False)
            self.assertEqual(payload["experiment_id"], "EXP-INTERP-002")
            self.assertTrue(payload["dry_run"])
            self.assertEqual(payload["threads_requested"], [1, 2, 4, 8])
            self.assertEqual(set(payload["experiments"].keys()), {"act", "patching", "roofline", "ptq"})

            # ACT covers all 10 Sense modes x 4 loops
            act = payload["experiments"]["act"]
            self.assertEqual(set(act["per_mode"].keys()), set(SENSE_10_MODES))
            for mode in SENSE_10_MODES:
                self.assertEqual(set(act["per_mode"][mode].keys()), {"loop_1", "loop_2", "loop_3", "loop_4"})

            # Patching covers all 5 regions & 4 loops
            patch_exp = payload["experiments"]["patching"]
            self.assertEqual(patch_exp["regions"], list(BANGLA_REGIONS))
            self.assertEqual(
                set(patch_exp["causal_patching"]["per_loop"].keys()),
                {"loop_1", "loop_2", "loop_3", "loop_4"},
            )
            self.assertEqual(
                set(patch_exp["representation_probing"]["per_layer"].keys()),
                {"loop_1", "loop_2", "loop_3", "loop_4"},
            )

            # Roofline covers all 5 engines across 1T, 2T, 4T, 8T
            roof = payload["experiments"]["roofline"]
            self.assertEqual(set(roof["engines"].keys()), set(ROOFLINE_ENGINES))
            for eng in ROOFLINE_ENGINES:
                self.assertEqual(set(roof["engines"][eng]["per_thread"].keys()), {"1", "2", "4", "8"})

            # PTQ covers all 7 architectural modules and all 7 shards
            ptq = payload["experiments"]["ptq"]
            self.assertEqual(set(ptq["suite_module_anatomy"].keys()), set(PTQ_MODULES))
            self.assertEqual(len(ptq["shards"]), 7)
            self.assertEqual(ptq["suite_module_anatomy"]["dsp_vocoder"]["quantization_sensitivity_rank"], 1)

        # 4. Partial --experiments selection works cleanly
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "partial"
            res = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--dry-run", "--out-dir", str(out_dir), "--experiments", "act,ptq"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            payload = json.loads((out_dir / "causal_interp_v2.json").read_text(encoding="utf-8"))
            self.assertEqual(set(payload["experiments"].keys()), {"act", "ptq"})


if __name__ == "__main__":
    unittest.main()
