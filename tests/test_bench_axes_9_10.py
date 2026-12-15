"""Tests for Shobdo-Bench v2.0 Axes 9 & 10 (EXP-CHAIN-001, EXP-INTERP-001) and v1.0 backward compatibility."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class TestAxis09Calibration(unittest.TestCase):
    def test_axis_09_live_telemetry_and_gates(self) -> None:
        from bench.axes import axis_09_calibration

        self.assertEqual(axis_09_calibration.AXIS_ID, 9)
        self.assertEqual(axis_09_calibration.AXIS_NAME, "cross_modal_calibration")

        res = axis_09_calibration.run()
        self.assertEqual(res["axis"], 9)
        self.assertEqual(res["name"], "cross_modal_calibration")
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["telemetry_file"], "results/telemetry/chain_calibration_v1.json")

        gates = res["gates"]
        expected_gates = (
            "grid_complete_35_cells_all_splits",
            "optimal_beats_unconditional_all_splits",
            "guard_unit_probes_ok",
            "strict_json_finite",
        )
        for gate_name in expected_gates:
            self.assertIn(gate_name, gates)
            self.assertIsInstance(gates[gate_name], bool)
            self.assertTrue(gates[gate_name], f"Gate {gate_name!r} should pass on live EXP-CHAIN-001 telemetry")

        metrics = res["metrics"]
        self.assertEqual(metrics["experiment_id"], "EXP-CHAIN-001")
        self.assertFalse(metrics["dry_run"])
        self.assertEqual(metrics["splits_audited"], 4)
        self.assertEqual(metrics["total_items_evaluated"], 700)
        self.assertEqual(metrics["grid_total_cells"], 140)

        # Verify all 4 splits match live chain_calibration_v1.json exactly
        raw_tel = json.loads((REPO_ROOT / "results" / "telemetry" / "chain_calibration_v1.json").read_text(encoding="utf-8"))
        splits = metrics["splits"]
        for mod, sp in (
            ("ear_to_sense", "subakko_bd_test"),
            ("ear_to_sense", "fleurs_bn_test"),
            ("read_to_sense", "printed_multifont"),
            ("read_to_sense", "bengali_ocr_synthetic_test"),
        ):
            key = f"{mod}/{sp}"
            self.assertIn(key, splits)
            got = splits[key]
            src = raw_tel["modalities"][mod]["splits"][sp]
            self.assertEqual(got["grid_cells"], 35)
            self.assertTrue(got["grid_complete_35_cells"])
            self.assertAlmostEqual(got["raw_cer_pct"], src["raw"]["cer_pct"], places=4)
            self.assertAlmostEqual(got["unconditional_cer_pct"], src["unconditional_sense_fix"]["cer_pct"], places=4)
            self.assertAlmostEqual(got["optimal_cer_pct"], src["optimal_guard"]["cer_pct"], places=4)
            self.assertAlmostEqual(
                got["delta_cer_vs_unconditional_pct"],
                src["optimal_guard"]["delta_cer_vs_unconditional_pct"],
                places=4,
            )
            self.assertGreater(got["recovery_pp_vs_unconditional"], 0.0)
            self.assertLess(got["optimal_cer_pct"], got["unconditional_cer_pct"])
            self.assertAlmostEqual(got["bypass_rate_pct"], src["optimal_guard"]["bypass_rate_pct"], places=4)
            self.assertAlmostEqual(got["rejection_rate_pct"], src["optimal_guard"]["rejection_rate_pct"], places=4)
            self.assertAlmostEqual(got["amortized_ms_per_item"], src["optimal_guard"]["amortized_ms_per_item"], places=4)

        # Spot-check headline recovery & bypass values (live Ear v1.4 + Read v2.2 EXP-CHAIN-002 calibration)
        self.assertAlmostEqual(splits["ear_to_sense/subakko_bd_test"]["recovery_pp_vs_unconditional"], 5.4293, places=3)
        self.assertAlmostEqual(splits["ear_to_sense/fleurs_bn_test"]["recovery_pp_vs_unconditional"], 1.8460, places=3)
        self.assertAlmostEqual(splits["read_to_sense/printed_multifont"]["recovery_pp_vs_unconditional"], 3.8015, places=3)
        self.assertAlmostEqual(
            splits["read_to_sense/bengali_ocr_synthetic_test"]["recovery_pp_vs_unconditional"], 5.2340, places=3
        )
        self.assertAlmostEqual(splits["read_to_sense/bengali_ocr_synthetic_test"]["bypass_rate_pct"], 92.5, places=2)

        # Pure-Python CalibratedRepairGuard & ctc_confidence_metrics probes
        probes = metrics["guard_unit_probes"]
        self.assertTrue(probes["all_passed"])
        self.assertEqual(probes["passed"], probes["total"])
        self.assertGreaterEqual(probes["total"], 10)

        # Strict finite JSON round-trip
        dumped = json.dumps(res, ensure_ascii=False, allow_nan=False)
        self.assertEqual(json.loads(dumped)["axis"], 9)

    def test_axis_09_degraded_and_missing_telemetry_fail_closed(self) -> None:
        from bench.axes import axis_09_calibration

        raw_tel = json.loads((REPO_ROOT / "results" / "telemetry" / "chain_calibration_v1.json").read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            # 1. Missing telemetry -> pending_colab_telemetry, pure-Python probes still run
            missing_res = axis_09_calibration.run(telemetry_path=tmp_dir / "nonexistent.json")
            self.assertEqual(missing_res["status"], "pending_colab_telemetry")
            self.assertTrue(missing_res["gates"]["guard_unit_probes_ok"])
            self.assertFalse(missing_res["gates"]["grid_complete_35_cells_all_splits"])

            # 2. Truncated 34-cell grid -> degraded
            bad_grid = copy.deepcopy(raw_tel)
            bad_grid["modalities"]["ear_to_sense"]["splits"]["subakko_bd_test"]["grid"].pop()
            p_grid = tmp_dir / "bad_grid.json"
            p_grid.write_text(json.dumps(bad_grid), encoding="utf-8")
            grid_res = axis_09_calibration.run(telemetry_path=p_grid)
            self.assertEqual(grid_res["status"], "degraded")
            self.assertFalse(grid_res["gates"]["grid_complete_35_cells_all_splits"])

            # 3. Optimal CER worse than unconditional -> degraded
            bad_cer = copy.deepcopy(raw_tel)
            bad_cer["modalities"]["read_to_sense"]["splits"]["printed_multifont"]["optimal_guard"]["cer_pct"] = 99.0
            p_cer = tmp_dir / "bad_cer.json"
            p_cer.write_text(json.dumps(bad_cer), encoding="utf-8")
            cer_res = axis_09_calibration.run(telemetry_path=p_cer)
            self.assertEqual(cer_res["status"], "degraded")
            self.assertFalse(cer_res["gates"]["optimal_beats_unconditional_all_splits"])

            # 4. Non-finite NaN entry -> strict_json_finite False & degraded
            bad_nan = copy.deepcopy(raw_tel)
            bad_nan["modalities"]["ear_to_sense"]["splits"]["fleurs_bn_test"]["optimal_guard"]["amortized_ms_per_item"] = float("nan")
            p_nan = tmp_dir / "bad_nan.json"
            p_nan.write_text(json.dumps(bad_nan, allow_nan=True), encoding="utf-8")
            nan_res = axis_09_calibration.run(telemetry_path=p_nan)
            self.assertEqual(nan_res["status"], "degraded")
            self.assertFalse(nan_res["gates"]["strict_json_finite"])


class TestAxis10DeepInterp(unittest.TestCase):
    def test_axis_10_live_telemetry_and_gates(self) -> None:
        from bench.axes import axis_10_deep_interp

        self.assertEqual(axis_10_deep_interp.AXIS_ID, 10)
        self.assertEqual(axis_10_deep_interp.AXIS_NAME, "deep_mechanistic_and_scaling")

        res = axis_10_deep_interp.run()
        self.assertEqual(res["axis"], 10)
        self.assertEqual(res["name"], "deep_mechanistic_and_scaling")
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["telemetry_file"], "results/telemetry/interp_deep_v1.json")

        gates = res["gates"]
        expected_gates = (
            "all_7_onnx_audited_under_30mb",
            "zero_conv_integer_all_7",
            "voice_dsp_exceeds_int8_ceiling_48db",
            "all_models_effective_rank_ge_70pct",
            "shobdo_100pct_pareto_frontier",
            "strict_json_finite",
        )
        for gate_name in expected_gates:
            self.assertIn(gate_name, gates)
            self.assertIsInstance(gates[gate_name], bool)
            self.assertTrue(gates[gate_name], f"Gate {gate_name!r} should pass on live EXP-INTERP-001 telemetry")

        m = res["metrics"]
        self.assertEqual(m["experiment_id"], "EXP-INTERP-001")
        self.assertEqual(m["audited_onnx_count"], 7)
        self.assertAlmostEqual(m["total_suite_mb"], 96.77, places=2)
        self.assertEqual(m["total_parameters"], 78298588)
        self.assertEqual(m["total_conv_integer"], 0)
        self.assertEqual(m["total_quant_ops"], 747)

        # Voice DSP dynamic range proof (137.1 dB > 48.16 dB INT8 ceiling)
        self.assertAlmostEqual(m["voice_peak_dsp_dynamic_range_db"], 137.1, places=1)
        self.assertAlmostEqual(m["int8_theoretical_ceiling_db"], 48.16, places=2)
        self.assertGreater(m["voice_peak_dsp_dynamic_range_db"], m["int8_theoretical_ceiling_db"])

        # Roy-Vetterli effective rank across all 7 models (80.40% .. 87.73%)
        self.assertEqual(len(m["per_model_effective_rank_pct"]), 7)
        self.assertAlmostEqual(m["min_model_effective_rank_pct"], 80.40, places=2)
        self.assertEqual(m["min_model_effective_rank_model"], "ear_v12_fc22")
        self.assertAlmostEqual(m["max_model_effective_rank_pct"], 87.73, places=2)
        self.assertEqual(m["max_model_effective_rank_model"], "sense_v2_encoder")

        # Sense 8-layer cross-attention Key compression (25.32 -> 11.12) vs Value expansion (12.44 -> 38.55)
        sa = m["sense_cross_attention"]
        self.assertEqual(sa["num_layers"], 8)
        self.assertAlmostEqual(sa["key_pr_layer0"], 25.3161, places=2)
        self.assertAlmostEqual(sa["key_pr_layer_last"], 11.1212, places=2)
        self.assertAlmostEqual(sa["value_pr_layer0"], 12.4427, places=2)
        self.assertAlmostEqual(sa["value_pr_layer_last"], 38.5477, places=2)
        self.assertTrue(sa["key_compresses_and_value_expands"])

        # Ear CTC noise blank suppression (1.000) & Read SVTR non-blank entropy + confidence
        self.assertAlmostEqual(m["ear_ctc_probes"]["noise_control_blank_ratio"], 1.0, places=4)
        self.assertAlmostEqual(m["read_svtr_probes"]["nonblank_mean_entropy_bits"], 0.3489, places=4)
        self.assertAlmostEqual(m["read_svtr_probes"]["mean_confidence"], 0.917, places=4)

        # 1T/2T/4T thread scaling sweet spots
        ts = m["thread_scaling"]
        self.assertEqual(ts["threads_requested"], [1, 2, 4])
        self.assertEqual(
            set(ts["sweet_spots"].keys()),
            {"voice_v2_lite", "voice_v2_pro", "sense_v2", "ear_v12_fc22", "read_v2"},
        )
        for mod_key, spot in ts["sweet_spots"].items():
            self.assertIn(spot["recommended_edge_threads"], (1, 2), f"{mod_key} edge sweet spot should be 1T or 2T on 2-core CPU")
        self.assertEqual(ts["sweet_spots"]["sense_v2"]["recommended_edge_threads"], 1)

        # 3-objective Pareto dominance (6/6 = 100%)
        p3 = m["pareto_3d"]
        self.assertEqual(p3["shobdo_total"], 6)
        self.assertEqual(p3["shobdo_on_frontier"], 6)
        self.assertAlmostEqual(p3["shobdo_frontier_rate_pct"], 100.0, places=2)
        self.assertEqual(p3["baselines_dominated_by_shobdo"], 8)
        self.assertEqual(p3["baselines_total"], 9)

        # Optional statistical_audit_v1.json integration
        stat = m["statistical_audit"]
        self.assertTrue(stat["present"])
        self.assertAlmostEqual(stat["four_modality_default_lite_mb"], 87.29, places=2)

        # Strict finite JSON round-trip
        dumped = json.dumps(res, ensure_ascii=False, allow_nan=False)
        self.assertEqual(json.loads(dumped)["axis"], 10)

    def test_axis_10_optional_stat_audit_and_degraded_gates(self) -> None:
        from bench.axes import axis_10_deep_interp

        raw_interp = json.loads((REPO_ROOT / "results" / "telemetry" / "interp_deep_v1.json").read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            # 1. Works cleanly without statistical_audit_v1.json
            no_stat = axis_10_deep_interp.run(stat_audit_path=tmp_dir / "missing_stat.json")
            self.assertEqual(no_stat["status"], "ok")
            self.assertFalse(no_stat["metrics"]["statistical_audit"]["present"])

            # 2. Missing interp_deep_v1.json -> pending_colab_telemetry
            missing = axis_10_deep_interp.run(interp_path=tmp_dir / "missing_interp.json")
            self.assertEqual(missing["status"], "pending_colab_telemetry")
            self.assertFalse(missing["gates"]["all_7_onnx_audited_under_30mb"])

            # 3. ConvInteger regression -> zero_conv_integer_all_7 False & degraded
            bad_conv = copy.deepcopy(raw_interp)
            bad_conv["onnx_graph_and_weight_audit"]["models"]["ear_v12_fc22"]["anatomy"]["conv_integer_count"] = 1
            p_conv = tmp_dir / "bad_conv.json"
            p_conv.write_text(json.dumps(bad_conv), encoding="utf-8")
            conv_res = axis_10_deep_interp.run(interp_path=p_conv)
            self.assertEqual(conv_res["status"], "degraded")
            self.assertFalse(conv_res["gates"]["zero_conv_integer_all_7"])

            # 4. Effective rank collapse below 70% -> degraded
            bad_rank = copy.deepcopy(raw_interp)
            bad_rank["onnx_graph_and_weight_audit"]["models"]["read_v2_rec"]["weight_profile_summary"]["mean_effective_rank_pct"] = 62.5
            p_rank = tmp_dir / "bad_rank.json"
            p_rank.write_text(json.dumps(bad_rank), encoding="utf-8")
            rank_res = axis_10_deep_interp.run(interp_path=p_rank)
            self.assertEqual(rank_res["status"], "degraded")
            self.assertFalse(rank_res["gates"]["all_models_effective_rank_ge_70pct"])

            # 5. Sub-100% Pareto frontier -> degraded
            bad_pareto = copy.deepcopy(raw_interp)
            bad_pareto["pareto_dominance"]["cross_family_totals"]["shobdo_on_frontier"] = 5
            bad_pareto["pareto_dominance"]["cross_family_totals"]["shobdo_frontier_rate_pct"] = 83.33
            p_pareto = tmp_dir / "bad_pareto.json"
            p_pareto.write_text(json.dumps(bad_pareto), encoding="utf-8")
            pareto_res = axis_10_deep_interp.run(interp_path=p_pareto)
            self.assertEqual(pareto_res["status"], "degraded")
            self.assertFalse(pareto_res["gates"]["shobdo_100pct_pareto_frontier"])


class TestBenchRunnerV2AndBackwardCompat(unittest.TestCase):
    def test_v1_backward_compat_and_v2_ten_axis_registry(self) -> None:
        from bench import axes as bench_axes
        from bench.runner import AXES, AXES_V2, list_axes, run_axis, run_suite

        # Strict v1.0 8-axis backward compatibility
        self.assertEqual(len(AXES), 8)
        self.assertEqual(len(list_axes()), 8)
        self.assertEqual(len(list_axes("v1")), 8)

        # v2.0 10-axis expansion
        self.assertEqual(len(AXES_V2), 10)
        axes_v2 = list_axes("v2")
        self.assertEqual(len(axes_v2), 10)
        self.assertEqual([a["id"] for a in axes_v2], list(range(1, 11)))
        self.assertEqual(axes_v2[8]["slug"], "09_calibration")
        self.assertEqual(axes_v2[9]["slug"], "10_deep_interp")
        self.assertTrue(hasattr(bench_axes, "axis_09_calibration"))
        self.assertTrue(hasattr(bench_axes, "axis_10_deep_interp"))

        # Direct run_axis(9) and run_axis(10)
        r9 = run_axis(9)
        r10 = run_axis(10)
        self.assertEqual(r9["axis"], 9)
        self.assertEqual(r9["status"], "ok")
        self.assertEqual(r10["axis"], 10)
        self.assertEqual(r10["status"], "ok")

        with self.assertRaises(ValueError):
            run_axis(99)
        with self.assertRaises(ValueError):
            list_axes("v99")

        # run_suite v1 vs v2 payloads
        s1 = run_suite(axis_spec="all", suite="v1")
        self.assertEqual(s1["schema_version"], 1)
        self.assertEqual([a["axis"] for a in s1["axes"]], list(range(1, 9)))

        s2 = run_suite(axis_spec="all", suite="v2")
        self.assertEqual(s2["schema_version"], 2)
        self.assertEqual(s2["suite"], "v2")
        self.assertEqual([a["axis"] for a in s2["axes"]], list(range(1, 11)))
        json.dumps(s2, ensure_ascii=False, allow_nan=False)

    def test_runner_cli_axes_9_10_v2_and_v1_compat(self) -> None:
        # 1. Verify lockfile remains untouched and valid
        res_verify = subprocess.run(
            [sys.executable, "-m", "bench.runner", "verify"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_verify.returncode, 0, res_verify.stderr + res_verify.stdout)
        verify_payload = json.loads(res_verify.stdout)
        self.assertTrue(verify_payload["ok"])

        # 2. Run axes 9 and 10 via CLI
        res_9_10 = subprocess.run(
            [sys.executable, "-m", "bench.runner", "run", "--axis", "9,10"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_9_10.returncode, 0, res_9_10.stderr + res_9_10.stdout)
        payload_9_10 = json.loads(res_9_10.stdout)
        self.assertEqual(payload_9_10["schema_version"], 2)
        self.assertEqual([a["axis"] for a in payload_9_10["axes"]], [9, 10])
        self.assertTrue(all(a["status"] == "ok" for a in payload_9_10["axes"]))

        # 3. Run full 10-axis v2 suite to --output file and confirm finite JSON
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "bench_v2_test.json"
            res_v2 = subprocess.run(
                [sys.executable, "-m", "bench.runner", "run", "--suite", "v2", "--axis", "all", "--output", str(out_path)],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_v2.returncode, 0, res_v2.stderr + res_v2.stdout)
            self.assertTrue(out_path.is_file())
            v2_data = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(v2_data["schema_version"], 2)
            self.assertEqual(v2_data["suite"], "v2")
            self.assertEqual([a["axis"] for a in v2_data["axes"]], list(range(1, 11)))
            self.assertTrue(all(a["status"] == "ok" for a in v2_data["axes"]))
            json.dumps(v2_data, ensure_ascii=False, allow_nan=False)

        # 4. Run default `--axis all` -> backward-compatible 8-axis v1 schema
        res_v1 = subprocess.run(
            [sys.executable, "-m", "bench.runner", "run", "--axis", "all"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_v1.returncode, 0, res_v1.stderr + res_v1.stdout)
        v1_data = json.loads(res_v1.stdout)
        self.assertEqual(v1_data["schema_version"], 1)
        self.assertEqual([a["axis"] for a in v1_data["axes"]], list(range(1, 9)))

        # 5. CLI `list --suite v2`
        res_list = subprocess.run(
            [sys.executable, "-m", "bench.runner", "list", "--suite", "v2"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_list.returncode, 0, res_list.stderr + res_list.stdout)
        listed = json.loads(res_list.stdout)
        self.assertEqual(len(listed), 10)


if __name__ == "__main__":
    unittest.main()
