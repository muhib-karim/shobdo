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

        self.assertEqual((axis_09_calibration.AXIS_ID, axis_09_calibration.AXIS_NAME), (9, "cross_modal_calibration"))
        res = axis_09_calibration.run()
        self.assertEqual((res["axis"], res["name"], res["status"], res["telemetry_file"]),
                         (9, "cross_modal_calibration", "ok", "results/telemetry/chain_calibration_v1.json"))

        for g in ("grid_complete_35_cells_all_splits", "optimal_beats_unconditional_all_splits", "guard_unit_probes_ok", "strict_json_finite"):
            self.assertIs(res["gates"][g], True)

        m = res["metrics"]
        self.assertEqual((m["experiment_id"], m["dry_run"], m["splits_audited"], m["total_items_evaluated"], m["grid_total_cells"]),
                         ("EXP-CHAIN-001", False, 4, 700, 140))

        raw_tel = json.loads((REPO_ROOT / "results" / "telemetry" / "chain_calibration_v1.json").read_text(encoding="utf-8"))
        splits = m["splits"]
        for mod, sp in (("ear_to_sense", "subakko_bd_test"), ("ear_to_sense", "fleurs_bn_test"),
                        ("read_to_sense", "printed_multifont"), ("read_to_sense", "bengali_ocr_synthetic_test")):
            got, src = splits[f"{mod}/{sp}"], raw_tel["modalities"][mod]["splits"][sp]
            self.assertEqual((got["grid_cells"], got["grid_complete_35_cells"]), (35, True))
            self.assertTrue(got["recovery_pp_vs_unconditional"] > 0.0 and got["optimal_cer_pct"] < got["unconditional_cer_pct"])
            for gk, sk in (("raw_cer_pct", src["raw"]["cer_pct"]), ("unconditional_cer_pct", src["unconditional_sense_fix"]["cer_pct"]),
                           ("optimal_cer_pct", src["optimal_guard"]["cer_pct"]),
                           ("delta_cer_vs_unconditional_pct", src["optimal_guard"]["delta_cer_vs_unconditional_pct"]),
                           ("bypass_rate_pct", src["optimal_guard"]["bypass_rate_pct"]),
                           ("rejection_rate_pct", src["optimal_guard"]["rejection_rate_pct"]),
                           ("amortized_ms_per_item", src["optimal_guard"]["amortized_ms_per_item"])):
                self.assertAlmostEqual(got[gk], sk, places=4)

        for key, exp in (("ear_to_sense/subakko_bd_test", 5.4293), ("ear_to_sense/fleurs_bn_test", 1.8460),
                         ("read_to_sense/printed_multifont", 3.8015), ("read_to_sense/bengali_ocr_synthetic_test", 5.2340)):
            self.assertAlmostEqual(splits[key]["recovery_pp_vs_unconditional"], exp, places=3)
        self.assertAlmostEqual(splits["read_to_sense/bengali_ocr_synthetic_test"]["bypass_rate_pct"], 92.5, places=2)

        probes = m["guard_unit_probes"]
        self.assertTrue(probes["all_passed"] and probes["passed"] == probes["total"] and probes["total"] >= 10)
        self.assertEqual(json.loads(json.dumps(res, ensure_ascii=False, allow_nan=False))["axis"], 9)

    def test_axis_09_degraded_and_missing_telemetry_fail_closed(self) -> None:
        from bench.axes import axis_09_calibration

        raw_tel = json.loads((REPO_ROOT / "results" / "telemetry" / "chain_calibration_v1.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            miss = axis_09_calibration.run(telemetry_path=td / "nonexistent.json")
            self.assertEqual((miss["status"], miss["gates"]["guard_unit_probes_ok"], miss["gates"]["grid_complete_35_cells_all_splits"]),
                             ("pending_colab_telemetry", True, False))

            bad_grid = copy.deepcopy(raw_tel)
            bad_grid["modalities"]["ear_to_sense"]["splits"]["subakko_bd_test"]["grid"].pop()
            (td / "bad_grid.json").write_text(json.dumps(bad_grid), encoding="utf-8")
            r_g = axis_09_calibration.run(telemetry_path=td / "bad_grid.json")
            self.assertEqual((r_g["status"], r_g["gates"]["grid_complete_35_cells_all_splits"]), ("degraded", False))

            bad_cer = copy.deepcopy(raw_tel)
            bad_cer["modalities"]["read_to_sense"]["splits"]["printed_multifont"]["optimal_guard"]["cer_pct"] = 99.0
            (td / "bad_cer.json").write_text(json.dumps(bad_cer), encoding="utf-8")
            r_c = axis_09_calibration.run(telemetry_path=td / "bad_cer.json")
            self.assertEqual((r_c["status"], r_c["gates"]["optimal_beats_unconditional_all_splits"]), ("degraded", False))

            bad_nan = copy.deepcopy(raw_tel)
            bad_nan["modalities"]["ear_to_sense"]["splits"]["fleurs_bn_test"]["optimal_guard"]["amortized_ms_per_item"] = float("nan")
            (td / "bad_nan.json").write_text(json.dumps(bad_nan, allow_nan=True), encoding="utf-8")
            r_n = axis_09_calibration.run(telemetry_path=td / "bad_nan.json")
            self.assertEqual((r_n["status"], r_n["gates"]["strict_json_finite"]), ("degraded", False))


class TestAxis10DeepInterp(unittest.TestCase):
    def test_axis_10_live_telemetry_and_gates(self) -> None:
        from bench.axes import axis_10_deep_interp

        self.assertEqual((axis_10_deep_interp.AXIS_ID, axis_10_deep_interp.AXIS_NAME), (10, "deep_mechanistic_and_scaling"))
        res = axis_10_deep_interp.run()
        self.assertEqual((res["axis"], res["name"], res["status"], res["telemetry_file"]),
                         (10, "deep_mechanistic_and_scaling", "ok", "results/telemetry/interp_deep_v1.json"))
        for g in ("all_7_onnx_audited_under_30mb", "zero_conv_integer_all_7", "voice_dsp_exceeds_int8_ceiling_48db",
                  "all_models_effective_rank_ge_70pct", "shobdo_100pct_pareto_frontier", "strict_json_finite"):
            self.assertIs(res["gates"][g], True)

        m = res["metrics"]
        self.assertEqual((m["experiment_id"], m["audited_onnx_count"], m["total_parameters"], m["total_conv_integer"],
                          m["total_quant_ops"], len(m["per_model_effective_rank_pct"]), m["min_model_effective_rank_model"],
                          m["max_model_effective_rank_model"], m["sense_cross_attention"]["num_layers"],
                          m["sense_cross_attention"]["key_compresses_and_value_expands"]),
                         ("EXP-INTERP-001", 7, 78298588, 0, 747, 7, "ear_v12_fc22", "sense_v2_encoder", 8, True))
        sa = m["sense_cross_attention"]
        for got, exp, pl in ((m["total_suite_mb"], 96.77, 2), (m["voice_peak_dsp_dynamic_range_db"], 137.1, 1),
                             (m["int8_theoretical_ceiling_db"], 48.16, 2), (m["min_model_effective_rank_pct"], 80.40, 2),
                             (m["max_model_effective_rank_pct"], 87.73, 2), (sa["key_pr_layer0"], 25.3161, 2),
                             (sa["key_pr_layer_last"], 11.1212, 2), (sa["value_pr_layer0"], 12.4427, 2),
                             (sa["value_pr_layer_last"], 38.5477, 2),
                             (m["ear_ctc_probes"]["noise_control_blank_ratio"], 1.0, 4),
                             (m["read_svtr_probes"]["nonblank_mean_entropy_bits"], 0.3489, 4),
                             (m["read_svtr_probes"]["mean_confidence"], 0.917, 4),
                             (m["pareto_3d"]["shobdo_frontier_rate_pct"], 100.0, 2),
                             (m["statistical_audit"]["four_modality_default_lite_mb"], 87.29, 2)):
            self.assertAlmostEqual(got, exp, places=pl)
        self.assertGreater(m["voice_peak_dsp_dynamic_range_db"], m["int8_theoretical_ceiling_db"])

        ts, p3 = m["thread_scaling"], m["pareto_3d"]
        self.assertEqual((ts["threads_requested"], set(ts["sweet_spots"].keys()), ts["sweet_spots"]["sense_v2"]["recommended_edge_threads"],
                          p3["shobdo_total"], p3["shobdo_on_frontier"], p3["baselines_dominated_by_shobdo"], p3["baselines_total"],
                          m["statistical_audit"]["present"]),
                         ([1, 2, 4], {"voice_v2_lite", "voice_v2_pro", "sense_v2", "ear_v12_fc22", "read_v2"}, 1, 6, 6, 8, 9, True))
        for spot in ts["sweet_spots"].values():
            self.assertIn(spot["recommended_edge_threads"], (1, 2))
        self.assertEqual(json.loads(json.dumps(res, ensure_ascii=False, allow_nan=False))["axis"], 10)

    def test_axis_10_optional_stat_audit_and_degraded_gates(self) -> None:
        from bench.axes import axis_10_deep_interp

        raw_interp = json.loads((REPO_ROOT / "results" / "telemetry" / "interp_deep_v1.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            ns = axis_10_deep_interp.run(stat_audit_path=td / "missing_stat.json")
            self.assertEqual((ns["status"], ns["metrics"]["statistical_audit"]["present"]), ("ok", False))
            ms = axis_10_deep_interp.run(interp_path=td / "missing_interp.json")
            self.assertEqual((ms["status"], ms["gates"]["all_7_onnx_audited_under_30mb"]), ("pending_colab_telemetry", False))

            bad_conv = copy.deepcopy(raw_interp)
            bad_conv["onnx_graph_and_weight_audit"]["models"]["ear_v12_fc22"]["anatomy"]["conv_integer_count"] = 1
            (td / "c.json").write_text(json.dumps(bad_conv), encoding="utf-8")
            rc = axis_10_deep_interp.run(interp_path=td / "c.json")
            self.assertEqual((rc["status"], rc["gates"]["zero_conv_integer_all_7"]), ("degraded", False))

            bad_rank = copy.deepcopy(raw_interp)
            bad_rank["onnx_graph_and_weight_audit"]["models"]["read_v2_rec"]["weight_profile_summary"]["mean_effective_rank_pct"] = 62.5
            (td / "r.json").write_text(json.dumps(bad_rank), encoding="utf-8")
            rr = axis_10_deep_interp.run(interp_path=td / "r.json")
            self.assertEqual((rr["status"], rr["gates"]["all_models_effective_rank_ge_70pct"]), ("degraded", False))

            bad_par = copy.deepcopy(raw_interp)
            bad_par["pareto_dominance"]["cross_family_totals"].update({"shobdo_on_frontier": 5, "shobdo_frontier_rate_pct": 83.33})
            (td / "p.json").write_text(json.dumps(bad_par), encoding="utf-8")
            rp = axis_10_deep_interp.run(interp_path=td / "p.json")
            self.assertEqual((rp["status"], rp["gates"]["shobdo_100pct_pareto_frontier"]), ("degraded", False))


class TestBenchRunnerV2AndBackwardCompat(unittest.TestCase):
    def test_v1_backward_compat_and_v2_ten_axis_registry(self) -> None:
        from bench import axes as bench_axes
        from bench.runner import AXES, AXES_V2, list_axes, run_axis, run_suite

        self.assertEqual((len(AXES), len(list_axes()), len(list_axes("v1")), len(AXES_V2)), (8, 8, 8, 10))
        axes_v2 = list_axes("v2")
        self.assertEqual((len(axes_v2), [a["id"] for a in axes_v2], axes_v2[8]["slug"], axes_v2[9]["slug"],
                          hasattr(bench_axes, "axis_09_calibration"), hasattr(bench_axes, "axis_10_deep_interp")),
                         (10, list(range(1, 11)), "09_calibration", "10_deep_interp", True, True))
        r9, r10 = run_axis(9), run_axis(10)
        self.assertEqual((r9["axis"], r9["status"], r10["axis"], r10["status"]), (9, "ok", 10, "ok"))
        with self.assertRaises(ValueError):
            run_axis(99)
        with self.assertRaises(ValueError):
            list_axes("v99")

        s1, s2 = run_suite(axis_spec="all", suite="v1"), run_suite(axis_spec="all", suite="v2")
        self.assertEqual((s1["schema_version"], [a["axis"] for a in s1["axes"]],
                          s2["schema_version"], s2["suite"], [a["axis"] for a in s2["axes"]]),
                         (1, list(range(1, 9)), 2, "v2", list(range(1, 11))))
        json.dumps(s2, ensure_ascii=False, allow_nan=False)

    def test_runner_cli_axes_9_10_v2_and_v1_compat(self) -> None:
        def _cli(*args: str) -> dict | list:
            res = subprocess.run([sys.executable, "-m", "bench.runner", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            return json.loads(res.stdout) if "--output" not in args else {}

        self.assertTrue(_cli("verify")["ok"])
        p910 = _cli("run", "--axis", "9,10")
        self.assertEqual((p910["schema_version"], [a["axis"] for a in p910["axes"]]), (2, [9, 10]))
        self.assertTrue(all(a["status"] == "ok" for a in p910["axes"]))

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "bench_v2_test.json"
            _cli("run", "--suite", "v2", "--axis", "all", "--output", str(out_path))
            v2_data = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual((v2_data["schema_version"], v2_data["suite"], [a["axis"] for a in v2_data["axes"]]), (2, "v2", list(range(1, 11))))
            self.assertTrue(all(a["status"] == "ok" for a in v2_data["axes"]))
            json.dumps(v2_data, ensure_ascii=False, allow_nan=False)

        v1_data = _cli("run", "--axis", "all")
        self.assertEqual((v1_data["schema_version"], [a["axis"] for a in v1_data["axes"]], len(_cli("list", "--suite", "v2"))),
                         (1, list(range(1, 9)), 10))


if __name__ == "__main__":
    unittest.main()
