"""Pure-Python unit test suite for scripts/colab_exp_causal_interp.py (EXP-INTERP-002)."""
from __future__ import annotations

import json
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests._helpers import EM_DASH, MODELS_DIR, REPO_ROOT, assert_pure_stdlib, build_onnx_model, pb_node, pb_tensor

SCRIPT_PATH = REPO_ROOT / "scripts" / "colab_exp_causal_interp.py"
TEST_PATH = Path(__file__).resolve()


def _build_synthetic_looped_encoder_onnx() -> bytes:
    nodes = [
        pb_node("Identity", "/loop_0/out", ["src_ids"], ["loop_0_hidden"]), pb_node("Identity", "/loop_1/out", ["loop_0_hidden"], ["loop_1_hidden"]),
        pb_node("Identity", "/loop_2/out", ["loop_1_hidden"], ["loop_2_hidden"]), pb_node("Identity", "/loop_3/out", ["loop_2_hidden"], ["loop_3_hidden"]),
        pb_node("Pow", "/encoder/final_norm/Pow", ["loop_3_hidden", "c_two"], ["fn_pow"]), pb_node("Mul", "/encoder/final_norm/Mul_1", ["fn_pow", "model.encoder.final_norm.weight"], ["fn_scaled"]),
        pb_node("Mul", "/encoder/Mul_5", ["fn_scaled", "src_mask"], ["enc_out"]), pb_node("MatMulInteger", "/cross_k_0/MatMul_quant", ["enc_out", "ck_w_quantized"], ["cross_k_0"]),
    ]
    inits = [
        pb_tensor("c_two", 1, [1], struct.pack("<1f", 2.0)), pb_tensor("model.encoder.final_norm.weight", 1, [4], struct.pack("<4f", 1.0, 1.0, 1.0, 1.0)),
        pb_tensor("ck_w_quantized", 2, [4, 4], bytes([128 + i for i in range(16)])), pb_tensor("ck_w_scale", 1, [4], struct.pack("<4f", 0.01, 0.01, 0.01, 0.01)),
        pb_tensor("ck_w_zero_point", 2, [4], bytes([128, 128, 128, 128])),
    ]
    return build_onnx_model(nodes, inits, ["src_ids", "src_feats", "src_mask"], ["cross_k_0"], graph_name="synthetic_looped_encoder")


def _build_synthetic_ptq_onnx() -> bytes:
    rng = random.Random(99); dsp_vals = [rng.gauss(0.0, 0.02) for _ in range(64)]; dsp_vals[0], dsp_vals[13] = 18.0, -15.0
    nodes = [pb_node("MatMul", "/harmonic/MatMul", ["x", "onnx::MatMul_10"], ["h_out"]), pb_node("MatMulInteger", "/blocks.0/qkv/MatMul_quant", ["x_q", "onnx::MatMul_20_quantized"], ["a_out"]), pb_node("Conv", "/cnn/cnn.0/Conv", ["x", "onnx::Conv_30"], ["c_out"])]
    inits = [
        pb_tensor("onnx::MatMul_10", 1, [8, 8], struct.pack("<64f", *dsp_vals)), pb_tensor("onnx::MatMul_20_quantized", 2, [8, 8], bytes(range(16, 240, 2))[:64]),
        pb_tensor("onnx::MatMul_20_scale", 1, [8], struct.pack("<8f", *([0.005] * 8))), pb_tensor("onnx::MatMul_20_zero_point", 2, [8], bytes([128] * 8)),
        pb_tensor("onnx::Conv_30", 1, [4, 4, 2, 2], struct.pack("<64f", *[rng.uniform(-0.2, 0.2) for _ in range(64)])),
    ]
    return build_onnx_model(nodes, inits, ["x"], ["h_out"], graph_name="synthetic_ptq_shard")


class TestCausalInterpSuite(unittest.TestCase):
    def test_static_hygiene_stdlib_top_level_imports_no_emdash_and_provenance(self) -> None:
        from scripts.verify_provenance import verify_registry_and_ast

        with tempfile.TemporaryDirectory() as tmp:
            for path in (SCRIPT_PATH, TEST_PATH):
                self.assertTrue(path.is_file() and EM_DASH not in path.read_text(encoding="utf-8"))
                py_compile.compile(str(path), cfile=str(Path(tmp) / f"{path.stem}.pyc"), doraise=True)
        assert_pure_stdlib(self, SCRIPT_PATH, top_level_only=True)
        self.assertEqual(verify_registry_and_ast(REPO_ROOT)["violations"], [])

    def test_discover_sense_encoder_loops_real_shipped_and_synthetic_fallback(self) -> None:
        from scripts.colab_exp_causal_interp import discover_sense_encoder_loops

        with tempfile.TemporaryDirectory() as tmp:
            syn_enc = Path(tmp) / "syn_encoder.onnx"; syn_enc.write_bytes(_build_synthetic_looped_encoder_onnx())
            syn_disc = discover_sense_encoder_loops(syn_enc, expected_loops=4)
            self.assertEqual((syn_disc["loop_tensors"], syn_disc["num_loops"], syn_disc["early_exit_plan"]["loop_1"]["kept_nodes"], syn_disc["early_exit_plan"]["loop_4"]["kept_nodes"]), (["loop_0_hidden", "loop_1_hidden", "loop_2_hidden", "loop_3_hidden"], 4, 5, 8))

        real_enc = MODELS_DIR / "shobdo-sense-encoder-int8.onnx"
        if real_enc.is_file():
            disc = discover_sense_encoder_loops(real_enc, expected_loops=4)
            self.assertEqual((disc["num_loops"], disc["loop_tensors"], disc["half_inp_tensor"], disc["enc_out_tensor"], len(disc["cross_kv_outputs"])), (4, ["/encoder/blocks.5/Mul_13_output_0", "/encoder/blocks.5_1/Mul_13_output_0", "/encoder/blocks.5_2/Mul_13_output_0", "/encoder/blocks.5_3/Mul_13_output_0"], "/encoder/Mul_2_output_0", "/encoder/Mul_11_output_0", 16))
            self.assertTrue(disc["aux_heads"]["loop2_region_logits_present"] and disc["aux_heads"]["decoder_step0_region_tokens_available"])
            ee = disc["early_exit_plan"]
            self.assertEqual(([ee[f"loop_{i}"]["matmul_integer_ops"] for i in range(1, 5)], ee["loop_1"]["conv_ops"], ee["loop_4"]["conv_ops"]), ([41, 68, 92, 116], 12, 48))
            for k in ("loop_1", "loop_2", "loop_3", "loop_4"): self.assertEqual(ee[k]["boundary_inputs"], ["src_feats", "src_ids", "src_mask"])
            res_bnd, reg_bnd, sf = (disc.get("residual_boundary_tensor") or disc["half_inp_tensor"]), (disc.get("reg_bias_tensor") or ""), disc["suffix_patching_plan"]
            for k, h_t in (("from_loop_1", "/encoder/blocks.5/Mul_13_output_0"), ("from_loop_2", "/encoder/blocks.5_1/Mul_13_output_0"), ("from_loop_3", "/encoder/blocks.5_2/Mul_13_output_0")):
                self.assertEqual(sf[k]["boundary_inputs"], sorted({res_bnd, h_t, "src_mask"} | ({reg_bnd} if k == "from_loop_3" and reg_bnd else set())))
            self.assertEqual(sf["from_loop_4"]["boundary_inputs"], sorted({"/encoder/blocks.5_3/Mul_13_output_0", "src_mask"} | ({reg_bnd} if reg_bnd else set())))
            self.assertTrue(sf["from_loop_1"]["kept_nodes"] > sf["from_loop_2"]["kept_nodes"] > sf["from_loop_3"]["kept_nodes"] > sf["from_loop_4"]["kept_nodes"])

    def test_mocked_onnx_graph_surgery_builders(self) -> None:
        from scripts.colab_exp_causal_interp import build_all_loops_probe_encoder_onnx, build_early_exit_encoder_onnx, build_patching_suffix_encoder_onnx

        saved_models, ns = {}, types.SimpleNamespace
        _mk_model = lambda: ns(graph=ns(
            node=[ns(op_type="Add", name="/enc/embed", input=["src_ids", "src_feats"], output=["inp"]), ns(op_type="Mul", name="/enc/half", input=["inp", "c_half"], output=["half_inp"]), ns(op_type="MatMulInteger", name="/enc/l1", input=["inp", "w1"], output=["h1"]), ns(op_type="Add", name="/enc/mix2", input=["h1", "half_inp"], output=["m2"]), ns(op_type="MatMulInteger", name="/enc/l2", input=["m2", "w2"], output=["h2"]), ns(op_type="Pow", name="/enc/final_norm/Pow", input=["h2"], output=["fn_p"]), ns(op_type="Mul", name="/enc/final_norm/Mul", input=["h2", "fn_p"], output=["fn_m"]), ns(op_type="Mul", name="/enc/mask_mul", input=["fn_m", "src_mask"], output=["enc_out"]), ns(op_type="MatMulInteger", name="/cross_k_0", input=["enc_out", "w_ck"], output=["cross_k_0"])],
            initializer=[ns(name=x) for x in ("c_half", "w1", "w2", "w_ck")], input=[ns(name=x) for x in ("src_ids", "src_feats", "src_mask")], output=[ns(name="cross_k_0")], value_info=[ns(name="h1"), ns(name="h2")],
        ))
        fake_onnx = types.ModuleType("onnx")
        fake_onnx.TensorProto = ns(FLOAT=1)
        fake_onnx.helper = ns(make_tensor_value_info=lambda n, dt, shape: ns(name=n, dt=dt, shape=shape))
        fake_onnx.load, fake_onnx.save = (lambda _p: _mk_model()), (lambda m, p: saved_models.__setitem__(str(p), m))
        discovery = {"loop_tensors": ["h1", "h2"], "inp_embed_tensor": "inp", "half_inp_tensor": "half_inp", "enc_out_tensor": "enc_out", "final_norm_start_node_idx": 5, "aux_heads": {"loop2_region_logits_tensor": None, "halt_logits_tensor": None}}

        with patch.dict(sys.modules, {"onnx": fake_onnx}), tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            r_ee = build_early_exit_encoder_onnx(td / "src.onnx", td / "ee1.onnx", discovery, exit_loop=1)
            ee_nodes = saved_models[str(td / "ee1.onnx")].graph.node; ee_names = [n.name for n in ee_nodes]
            self.assertTrue("/enc/l2" not in ee_names and "/enc/mix2" not in ee_names and "/enc/l1" in ee_names and "/enc/final_norm/Pow" in ee_names)
            self.assertEqual((next(n for n in ee_nodes if n.name == "/enc/final_norm/Pow").input, r_ee["matmul_integer_ops"]), (["h1"], 2))
            r_pr = build_all_loops_probe_encoder_onnx(td / "src.onnx", td / "probe.onnx", discovery, d_model=512)
            self.assertEqual((set(o.name for o in saved_models[str(td / "probe.onnx")].graph.output), r_pr["total_outputs"]), ({"cross_k_0", "h1", "h2", "inp", "half_inp", "enc_out"}, 6))
            r_sf = build_patching_suffix_encoder_onnx(td / "src.onnx", td / "sf1.onnx", discovery, patch_loop=1, d_model=512)
            sf_names = [n.name for n in saved_models[str(td / "sf1.onnx")].graph.node]
            self.assertTrue(r_sf["inputs"] == ["h1", "half_inp", "src_mask"] and "/enc/l1" not in sf_names and "/enc/l2" in sf_names)

    def test_act_pareto_summary_and_text_metrics(self) -> None:
        from scripts.colab_exp_causal_interp import BUILTIN_SENSE_MODE_PROBES, SENSE_10_MODES, compute_act_pareto_summary, compute_cer_and_exact, edit_distance, extract_region_tag, normalize_bn_text

        self.assertEqual(len(SENSE_10_MODES), 10)
        for mode in SENSE_10_MODES:
            self.assertTrue(len(BUILTIN_SENSE_MODE_PROBES[mode]) >= 8 and all(src.strip() and ref.strip() for src, ref in BUILTIN_SENSE_MODE_PROBES[mode]))
        self.assertEqual((normalize_bn_text("বা\u09a1\u09bcি  যাব"), edit_distance("kitten", "sitting"), extract_region_tag("[Sylhet] তোমার নাম কী? | What is your name?")), ("বা\u09dcি যাব", 3, "Sylhet"))
        ce = compute_cer_and_exact(["আমি বাংলায় গান গাই।", "ঢাকা"], ["আমি বাংলায় গান গাই।", "ঢাকা"])
        self.assertEqual((ce["cer_pct"], ce["exact_pct"]), (0.0, 100.0))

        _row = lambda l, cer, ms, agr: {"loop": l, "cer_pct": cer, "encoder_ms": ms, "relative_encoder_flops": l * 0.25, "agreement_with_loop4_pct": agr}
        per_mode = {"<punct>": {"loop_1": _row(1, 1.8, 6, 92), "loop_2": _row(2, 1.2, 11, 97), "loop_3": _row(3, 1.1, 16, 99), "loop_4": _row(4, 1.1, 22, 100)}, "<g2p>": {"loop_1": _row(1, 3.5, 6, 75), "loop_2": _row(2, 1.4, 11, 95), "loop_3": _row(3, 1.0, 16, 98), "loop_4": _row(4, 0.9, 22, 100)}, "<dialect>": {"loop_1": _row(1, 35.0, 6, 25), "loop_2": _row(2, 24.0, 11, 55), "loop_3": _row(3, 20.5, 16, 80), "loop_4": _row(4, 18.2, 22, 100)}}
        summ = compute_act_pareto_summary(per_mode, cer_tolerance_pp=1.0)
        self.assertEqual((summ["per_mode_optimal"]["<punct>"]["optimal_exit_loop"], summ["per_mode_optimal"]["<g2p>"]["optimal_exit_loop"], summ["per_mode_optimal"]["<dialect>"]["optimal_exit_loop"], set(summ["early_converging_modes"]), summ["deep_reasoning_modes"]), (1, 2, 4, {"<punct>", "<g2p>"}, ["<dialect>"]))
        self.assertAlmostEqual(summ["mean_relative_encoder_flops"], (0.25 + 0.50 + 1.00) / 3.0, places=3); self.assertGreater(summ["mean_encoder_flops_saved_pct"], 40.0)

    def test_causal_patching_primitives_and_representation_probing(self) -> None:
        from scripts.colab_exp_causal_interp import BANGLA_REGIONS, BUILTIN_DIALECT_PARALLEL_GROUPS, align_and_patch_sequence_py, build_matched_dialect_pairs, compute_fisher_discriminant_ratio, compute_grouped_ridge_probe_accuracy, compute_linear_cka, compute_logit_diff_recovery, compute_silhouette_score

        pairs = build_matched_dialect_pairs(list(BUILTIN_DIALECT_PARALLEL_GROUPS), max_pairs_per_direction=2, seed=42)
        self.assertTrue((len(pairs), len({(p["region_a"], p["region_b"]) for p in pairs})) == (40, len(BANGLA_REGIONS) * (len(BANGLA_REGIONS) - 1)) and all(p["region_a"] != p["region_b"] and p["text_a"] != p["text_b"] and p["standard_bangla"] for p in pairs))

        h_a, h_b = [[float(i), float(-i)] for i in range(5)], [[float(10 + j), float(20 + j)] for j in range(9)]
        patched_seq = align_and_patch_sequence_py(h_a, h_b, mode="sequence_aligned")
        self.assertEqual((len(patched_seq), patched_seq[0], patched_seq[-1], patched_seq[2]), (5, h_b[0], h_b[-1], h_b[4]))
        patched_mean = align_and_patch_sequence_py(h_a, h_b, mode="mean_pooled_shift")
        for x, y in zip([sum(r[c] for r in patched_mean) / len(patched_mean) for c in range(2)], [sum(r[c] for r in h_b) / len(h_b) for c in range(2)]):
            self.assertAlmostEqual(x, y, places=6)
        for args, kw in (([], {}), (h_a, {"mode": "unknown_mode"})):
            with self.assertRaises(ValueError): align_and_patch_sequence_py(args if isinstance(args, list) and not args else h_a, h_b, **kw)
        for y_tgt, exp in ((-4.0, 0.0), (4.0, 1.0), (0.0, 0.5)): self.assertAlmostEqual(compute_logit_diff_recovery(-4.0, 4.0, y_tgt), exp, places=5)
        self.assertIsNone(compute_logit_diff_recovery(1.0, 1.05, 1.02, min_delta=0.25))

        rng = random.Random(7); labels, groups = [BANGLA_REGIONS[i % 5] for i in range(30)], [f"meaning_{i // 5}" for i in range(30)]
        sep_vecs, noisy_vecs = [[(5.0 if j == (i % 5) else 0.0) + rng.gauss(0.0, 0.15) for j in range(10)] for i in range(30)], [[rng.gauss(0.0, 1.0) for _ in range(10)] for _ in range(30)]
        self.assertTrue(compute_fisher_discriminant_ratio(sep_vecs, labels) > 20.0 and compute_fisher_discriminant_ratio(noisy_vecs, labels) < 1.0 and compute_silhouette_score(sep_vecs, labels, metric="cosine") > 0.85 and compute_silhouette_score(noisy_vecs, labels, metric="cosine") < 0.25)
        probe_sep = compute_grouped_ridge_probe_accuracy(sep_vecs, labels, groups, ridge_lambda=1.0)
        self.assertEqual((probe_sep["grouped_by_meaning"], probe_sep["n_folds"], probe_sep["accuracy_pct"]), (True, 6, 100.0))
        self.assertAlmostEqual(compute_linear_cka(sep_vecs, sep_vecs), 1.0, places=5)

    def test_roofline_statistics_amdahl_and_recommended_threads(self) -> None:
        from scripts.colab_exp_causal_interp import summarize_roofline_measurements

        res = summarize_roofline_measurements({1: [98.0, 99.0, 100.0, 101.0, 102.0], 2: [58.0, 59.0, 60.0, 61.0, 62.0], 4: [38.0, 39.0, 40.0, 41.0, 42.0], 8: [28.0, 29.0, 30.0, 31.0, 32.0]}, {1: 120.0, 2: 124.0, 4: 130.0, 8: 142.0})
        self.assertEqual(res["recommended_threads"], 4)
        for actual, exp, pl in ((res["amdahl_parallel_fraction"], 0.80, 3), (res["amdahl_serial_fraction"], 0.20, 3), (res["amdahl_max_theoretical_speedup"], 5.0, 1)): self.assertAlmostEqual(actual, exp, places=pl)
        t4 = res["per_thread"]["4"]
        self.assertTrue(t4["min_ms"] <= t4["p50_ms"] <= t4["p95_ms"] <= t4["p99_ms"] <= t4["max_ms"])
        for actual, exp, pl in ((t4["throughput_qps"], 25.0, 2), (t4["speedup_vs_1t"], 2.5, 3), (t4["amdahl_efficiency_pct"], 62.5, 2)): self.assertAlmostEqual(actual, exp, places=pl)
        self.assertEqual(summarize_roofline_measurements({1: [8.0, 8.2, 8.4], 2: [8.8, 9.0, 9.2], 4: [10.4, 10.6, 10.8], 8: [13.0, 13.2, 13.5]})["recommended_threads"], 1)
        for bad in ({}, {1: [float("nan")]}):
            with self.assertRaises(ValueError): summarize_roofline_measurements(bad)

    def test_ptq_module_classification_sqnr_and_real_shard_audit(self) -> None:
        from scripts.colab_exp_causal_interp import analyze_shard_ptq_anatomy, classify_tensor_module, compute_fp32_simulated_ptq_sqnr_db, compute_int8_quantized_sqnr_db, rank_module_ptq_sensitivity

        for tname, ops, exp in (("onnx::MatMul_2791", [("MatMul", "/harmonic/MatMul")], "dsp_vocoder"), ("onnx::MatMul_2987_quantized", [("Gather", ""), ("MatMulInteger", "/lm_head/MatMul_quant")], "output_head"), ("model.encoder.char_emb.weight", [("Gather", "/encoder/char_emb/Gather")], "embedding"), ("model.encoder.blocks.0.norm1.weight", [("Mul", "/encoder/blocks.0/norm1/Mul_1")], "norm"), ("onnx::Conv_413", [("Conv", "/cnn/cnn.9/Conv")], "conv"), ("onnx::MatMul_5436_quantized", [("MatMulInteger", "/encoder/blocks.0/qkv/MatMul_quant")], "attention"), ("onnx::MatMul_5469_quantized", [("MatMulInteger", "/encoder/blocks.0/ff_in/MatMul_quant")], "ffn")):
            self.assertEqual(classify_tensor_module(tname, ops), exp)
        rng = random.Random(123)
        self.assertTrue(47.0 < compute_int8_quantized_sqnr_db([float(i % 256) for i in range(1024)], [32, 32], [0.01] * 32, [127.5] * 32)["sqnr_db"] < 49.0)
        dsp_w = [rng.gauss(0.0, 0.20) for _ in range(512)]
        for c in range(8): dsp_w[c], dsp_w[8 + c], dsp_w[16 + c] = 5.5, -4.8, 3.2
        dsp_stats, clean_stats = compute_fp32_simulated_ptq_sqnr_db(dsp_w, [64, 8]), compute_fp32_simulated_ptq_sqnr_db([rng.uniform(-0.2, 0.2) for _ in range(512)], [64, 8])
        self.assertTrue(dsp_stats["sqnr_db"] < clean_stats["sqnr_db"] - 8.0 and dsp_stats["excess_kurtosis"] > 15.0 and dsp_stats["dynamic_range_db"] > 48.16)

        with tempfile.TemporaryDirectory() as tmp:
            syn_path = Path(tmp) / "syn_ptq.onnx"; syn_path.write_bytes(_build_synthetic_ptq_onnx())
            rep = analyze_shard_ptq_anatomy(syn_path, family="voice", label="Synthetic Voice")
            self.assertEqual((rep["status"], rep["modules"]["dsp_vocoder"]["quantization_sensitivity_rank"], rep["modules"]["dsp_vocoder"]["fp32_param_share_pct"], rep["modules"]["attention"]["int8_param_share_pct"]), ("ok", 1, 100.0, 100.0))
            json.dumps(rep, allow_nan=False)

        voice_lite = MODELS_DIR / "shobdo-voice-v2-lite-int8.onnx"
        if voice_lite.is_file():
            vrep = analyze_shard_ptq_anatomy(voice_lite, family="voice", label="Voice v2 Lite")
            self.assertTrue(vrep["under_30mb_cap"] and vrep["modules"]["dsp_vocoder"]["fp32_param_share_pct"] == 100.0 and vrep["modules"]["dsp_vocoder"]["int8_param_share_pct"] == 0.0 and vrep["modules"]["attention"]["int8_param_share_pct"] > 90.0 and vrep["modules"]["ffn"]["int8_param_share_pct"] > 90.0)
            json.dumps(vrep, allow_nan=False)

        ranked = rank_module_ptq_sensitivity({"dsp_vocoder": {"total_params": 1000, "weight_sqnr_db": 28.0, "dynamic_range_db": 70.0, "excess_kurtosis": 50.0}, "ffn": {"total_params": 10000, "weight_sqnr_db": 45.0, "dynamic_range_db": 42.0, "excess_kurtosis": 1.0}, "empty_mod": {"total_params": 0, "weight_sqnr_db": 48.16, "dynamic_range_db": 0.0, "excess_kurtosis": 0.0}})
        self.assertEqual((ranked["dsp_vocoder"]["quantization_sensitivity_rank"], ranked["ffn"]["quantization_sensitivity_rank"], ranked["empty_mod"]["quantization_sensitivity_rank"]), (1, 2, None))

    def test_cli_help_dry_run_schema_and_error_handling(self) -> None:
        from scripts.colab_exp_causal_interp import BANGLA_REGIONS, PTQ_MODULES, ROOFLINE_ENGINES, SENSE_10_MODES

        self.assertEqual(subprocess.run([sys.executable, str(SCRIPT_PATH), "--help"], cwd=str(REPO_ROOT), capture_output=True, text=True).returncode, 0)
        for bad_args in (["--dry-run", "--experiments", "invalid_exp"], ["--dry-run", "--threads", "0,2"]):
            self.assertEqual(subprocess.run([sys.executable, str(SCRIPT_PATH), *bad_args], cwd=str(REPO_ROOT), capture_output=True, text=True).returncode, 2)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            res = subprocess.run([sys.executable, str(SCRIPT_PATH), "--dry-run", "--out-dir", str(out_dir), "--threads", "1,2,4,8", "--repeats", "15", "--seed", "20261209"], cwd=str(REPO_ROOT), capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            payload = json.loads((out_dir / "causal_interp_v2.json").read_text(encoding="utf-8")); json.dumps(payload, allow_nan=False)
            self.assertEqual((payload["experiment_id"], payload["dry_run"], payload["threads_requested"], set(payload["experiments"].keys())), ("EXP-INTERP-002", True, [1, 2, 4, 8], {"act", "patching", "roofline", "ptq"}))
            act, patch_exp, roof, ptq = payload["experiments"]["act"], payload["experiments"]["patching"], payload["experiments"]["roofline"], payload["experiments"]["ptq"]
            self.assertTrue(set(act["per_mode"].keys()) == set(SENSE_10_MODES) and all(set(act["per_mode"][m].keys()) == {"loop_1", "loop_2", "loop_3", "loop_4"} for m in SENSE_10_MODES))
            self.assertEqual((patch_exp["regions"], set(patch_exp["causal_patching"]["per_loop"].keys()), set(patch_exp["representation_probing"]["per_layer"].keys())), (list(BANGLA_REGIONS), {"loop_1", "loop_2", "loop_3", "loop_4"}, {"loop_1", "loop_2", "loop_3", "loop_4"}))
            self.assertTrue(set(roof["engines"].keys()) == set(ROOFLINE_ENGINES) and all(set(roof["engines"][e]["per_thread"].keys()) == {"1", "2", "4", "8"} for e in ROOFLINE_ENGINES))
            self.assertEqual((set(ptq["suite_module_anatomy"].keys()), len(ptq["shards"]), ptq["suite_module_anatomy"]["dsp_vocoder"]["quantization_sensitivity_rank"]), (set(PTQ_MODULES), 7, 1))

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "partial"
            self.assertEqual(subprocess.run([sys.executable, str(SCRIPT_PATH), "--dry-run", "--out-dir", str(out_dir), "--experiments", "act,ptq"], cwd=str(REPO_ROOT), capture_output=True, text=True).returncode, 0)
            self.assertEqual(set(json.loads((out_dir / "causal_interp_v2.json").read_text(encoding="utf-8"))["experiments"].keys()), {"act", "ptq"})


if __name__ == "__main__":
    unittest.main()
