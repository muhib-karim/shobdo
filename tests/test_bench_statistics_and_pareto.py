"""Comprehensive unittest suite for bench/statistics.py, bench/pareto.py, and statistical_audit_v1.json."""
from __future__ import annotations

from collections import Counter
import csv
import json
import math
from pathlib import Path
import tempfile
import unittest

from bench.pareto import PUBLISHED_BANGLAT5_REF, build_cross_modal_edge_profile, build_quantization_sensitivity_summary, compression_ratio_vs_ref, compute_hypervolume_min, compute_pareto_frontier, error_reduction_per_mb, rtf_per_mb
from bench.statistics import Z_95, Z_99, analyze_autoresearch_ledger, cohens_h, cohens_h_interpretation, fit_power_law_scaling, holm_bonferroni_adjust, log10_two_sided_p_from_z, newcombe_wilson_diff_ci, normal_cdf, paired_bootstrap_ci, pct_to_count, sanitize_finite, two_proportion_z_test, two_sided_p_from_z, wilson_ci
from scripts.run_statistical_audit import DEFAULT_OUTPUT, build_statistical_audit, main as audit_cli_main, serialize_audit_json
from tests._helpers import REPO_ROOT


class TestWilsonAndProportions(unittest.TestCase):
    def test_wilson_ci_textbook_midpoint(self) -> None:
        ci = wilson_ci(50, 100); self.assertEqual((ci["k"], ci["n"]), (50, 100))
        for k, v, pl in (("proportion", 0.5, 6), ("lower", 0.403831, 5), ("upper", 0.596169, 5), ("center", 0.5, 6), ("ci_low_pct", 40.3831, 3), ("ci_high_pct", 59.6169, 3)):
            self.assertAlmostEqual(ci[k], v, places=pl)

    def test_wilson_ci_boundary_edge_cases(self) -> None:
        ci0, cin = wilson_ci(0, 100), wilson_ci(100, 100)
        self.assertTrue((ci0["lower"], cin["upper"]) == (0.0, 1.0) and ci0["upper"] > 0.0 and cin["lower"] < 1.0)
        self.assertAlmostEqual(ci0["upper"], (Z_95 * Z_95) / (100.0 + Z_95 * Z_95), places=5)
        self.assertAlmostEqual(cin["lower"], 100.0 / (100.0 + Z_95 * Z_95), places=5)
        c10, c11 = wilson_ci(0, 1), wilson_ci(1, 1)
        self.assertEqual((c10["lower"], c11["upper"]), (0.0, 1.0)); self.assertAlmostEqual(c10["upper"], 1.0 - c11["lower"], places=6)

    def test_wilson_ci_monotonicity_and_validation(self) -> None:
        self.assertLess(wilson_ci(800, 1000)["half_width"], wilson_ci(8, 10)["half_width"])
        ci95, ci99 = wilson_ci(70, 100, z=Z_95), wilson_ci(70, 100, z=Z_99)
        self.assertTrue(ci99["lower"] < ci95["lower"] and ci99["upper"] > ci95["upper"])
        for bad_args in ((-1, 10), (11, 10), (0, 0), (0, -5), (True, 10), (1, False)):
            with self.assertRaises(ValueError): wilson_ci(*bad_args)  # type: ignore[arg-type]
        for z_bad in (0.0, float("nan")):
            with self.assertRaises(ValueError): wilson_ci(5, 10, z=z_bad)

    def test_newcombe_wilson_diff_ci_exactness_and_symmetry(self) -> None:
        eq = newcombe_wilson_diff_ci(60, 100, 60, 100)
        self.assertEqual((eq["diff"], eq["excludes_zero"]), (0.0, False)); self.assertAlmostEqual(eq["ci_low"], -eq["ci_high"], places=6)
        fwd, rev = newcombe_wilson_diff_ci(80, 100, 50, 100), newcombe_wilson_diff_ci(50, 100, 80, 100)
        self.assertTrue(fwd["excludes_zero"])
        for a, b in ((fwd["diff"], -rev["diff"]), (fwd["ci_low"], -rev["ci_high"]), (fwd["ci_high"], -rev["ci_low"])): self.assertAlmostEqual(a, b, places=6)
        w1, w2 = wilson_ci(80, 100), wilson_ci(50, 100)
        self.assertAlmostEqual(fwd["ci_low"], 0.3 - math.hypot(0.8 - w1["lower"], w2["upper"] - 0.5), places=4)
        self.assertAlmostEqual(fwd["ci_high"], 0.3 + math.hypot(w1["upper"] - 0.8, 0.5 - w2["lower"]), places=4)
        ext = newcombe_wilson_diff_ci(50, 50, 0, 50)
        self.assertTrue((ext["diff"], ext["ci_high"], ext["excludes_zero"]) == (1.0, 1.0, True) and ext["ci_low"] > 0.85)

    def test_two_proportion_z_test_and_cohens_h(self) -> None:
        for k in (0, 50): self.assertEqual((two_proportion_z_test(k, 50, k, 50)["z_stat"], two_proportion_z_test(k, 50, k, 50)["p_value"]), (0.0, 1.0))
        res = two_proportion_z_test(80, 100, 50, 100); exp_z = 0.3 / math.sqrt(0.65 * 0.35 * 0.02)
        self.assertAlmostEqual(res["z_stat"], exp_z, places=5); self.assertAlmostEqual(res["p_value"], two_sided_p_from_z(exp_z), places=8)
        self.assertTrue(res["significant_05"] and res["significant_01"] and res["significant_001"] and res["effect_size_label"] == "medium")
        ext = two_proportion_z_test(8270, 11562, 2647, 11562)
        self.assertTrue(ext["z_stat"] > 70.0 and ext["log10_p_value"] < -1000.0 and math.isfinite(ext["log10_p_value"]))
        self.assertAlmostEqual(ext["cohens_h"], cohens_h(8270 / 11562, 2647 / 11562), places=6)
        self.assertEqual(cohens_h(0.4, 0.4), 0.0); self.assertAlmostEqual(cohens_h(1.0, 0.0), math.pi, places=10); self.assertAlmostEqual(cohens_h(0.5, 0.0), math.pi / 2.0, places=10); self.assertAlmostEqual(cohens_h(0.2, 0.7), -cohens_h(0.7, 0.2), places=10)
        for v, lbl in ((0.1, "negligible"), (0.3, "small"), (0.6, "medium"), (0.95, "large")): self.assertEqual(cohens_h_interpretation(v), lbl)
        with self.assertRaises(ValueError): cohens_h(1.1, 0.5)

    def test_normal_cdf_log10_p_and_holm_bonferroni(self) -> None:
        self.assertAlmostEqual(normal_cdf(0.0), 0.5, places=12); self.assertAlmostEqual(normal_cdf(Z_95), 0.975, places=6)
        self.assertAlmostEqual(two_sided_p_from_z(Z_95), 0.05, places=6); self.assertAlmostEqual(log10_two_sided_p_from_z(Z_95), math.log10(0.05), places=5)
        self.assertEqual((log10_two_sided_p_from_z(0.0), holm_bonferroni_adjust([0.01, 0.04, 0.03, 0.005]), holm_bonferroni_adjust([]), pct_to_count(86.0, 1000)), (0.0, [0.03, 0.06, 0.06, 0.02], [], 860))


class TestBootstrapAndScaling(unittest.TestCase):
    def test_paired_bootstrap_determinism_exact_and_mc_modes(self) -> None:
        a, b = [10.0, 12.0, 11.0, 9.5, 10.5, 11.5, 10.2, 11.8], [6.0, 7.0, 6.5, 5.5, 6.2, 6.8, 5.9, 7.1]
        r1, r2 = paired_bootstrap_ci(a, b, n_resamples=1000, seed=42), paired_bootstrap_ci(a, b, n_resamples=1000, seed=42)
        self.assertTrue((r1, r1["permutation_mode"], r1["excludes_zero"]) == (r2, "exact_2^8", True) and r1["ci_low"] < r1["diff_mean"] < r1["ci_high"])
        self.assertAlmostEqual(r1["p_value"], 2.0 / 256.0, places=6)

        a15, b15 = [float(i) + 5.0 for i in range(15)], [float(i) + 1.0 for i in range(15)]
        m1, m2 = paired_bootstrap_ci(a15, b15, n_resamples=500, seed=99), paired_bootstrap_ci(a15, b15, n_resamples=500, seed=99)
        self.assertEqual((m1, m1["permutation_mode"]), (m2, "monte_carlo")); self.assertAlmostEqual(m1["diff_mean"], 4.0, places=6); self.assertLess(m1["p_value"], 0.01)

        zero = paired_bootstrap_ci([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], n_resamples=100)
        self.assertEqual((zero["diff_mean"], zero["ci_low"], zero["ci_high"], zero["p_value"], zero["excludes_zero"]), (0.0, 0.0, 0.0, 1.0, False))
        for xs, ys in (([1.0], [1.0, 2.0]), ([], []), ([float("nan")], [1.0])):
            with self.assertRaises(ValueError): paired_bootstrap_ci(xs, ys)

    def test_power_law_scaling_exact_recovery(self) -> None:
        xs = [2.0, 4.0, 8.0, 16.0]; fit = fit_power_law_scaling(xs, [120.0 * (x ** -1.5) for x in xs])
        for k, exp, pl in (("exponent_alpha", 1.5, 6), ("scale_c", 120.0, 5), ("r_squared_loglog", 1.0, 6), ("max_abs_rel_err", 0.0, 6)): self.assertAlmostEqual(fit[k], exp, places=pl)
        for bx in ([0.0, 2.0], [2.0, 2.0]):
            with self.assertRaises(ValueError): fit_power_law_scaling(bx, [1.0, 2.0])


class TestParetoAndEfficiency(unittest.TestCase):
    def test_pareto_dominance_ranks_and_exact_hypervolume(self) -> None:
        res = compute_pareto_frontier([{"id": "A", "x": 1.0, "y": 3.0}, {"id": "B", "x": 2.0, "y": 1.0}, {"id": "C", "x": 3.0, "y": 3.0}, {"id": "D", "x": 3.5, "y": 3.5}], minimize_keys=("x", "y"), reference_point={"x": 4.0, "y": 4.0})
        by_id = {p["id"]: p for p in res["points"]}
        self.assertEqual((res["frontier_ids"], res["dominated_ids"], by_id["A"]["pareto_rank"], by_id["B"]["pareto_rank"], by_id["C"]["pareto_rank"], by_id["D"]["pareto_rank"], by_id["C"]["dominated_by"], by_id["A"]["dominates"]), (["A", "B"], ["C", "D"], 1, 1, 2, 3, ["A", "B"], ["C", "D"]))
        self.assertAlmostEqual(res["hypervolume_raw"], 7.0, places=6)
        self.assertAlmostEqual(compute_hypervolume_min([(1.0, 2.0, 1.0), (2.0, 1.0, 2.0)], (3.0, 3.0, 3.0)), 5.0, places=6)

    def test_pareto_mixed_min_max_objectives_and_efficiency_ratios(self) -> None:
        pts = [{"id": "fast_small", "size_mb": 9.0, "err": 6.0, "speed_x": 40.0}, {"id": "accurate", "size_mb": 10.0, "err": 5.0, "speed_x": 30.0}, {"id": "dominated", "size_mb": 20.0, "err": 10.0, "speed_x": 25.0}]
        res = compute_pareto_frontier(pts, minimize_keys=("size_mb", "err"), maximize_keys=("speed_x",)); by_id = {p["id"]: p for p in res["points"]}
        self.assertEqual((res["frontier_ids"], res["dominated_ids"], by_id["dominated"]["dominated_by"]), (["fast_small", "accurate"], ["dominated"], ["accurate", "fast_small"]))
        self.assertAlmostEqual(error_reduction_per_mb(13.45, 2.14, 6.19), (13.45 - 2.14) / 6.19, places=5)
        self.assertAlmostEqual(compression_ratio_vs_ref(1000.0, 48.13), 1000.0 / 48.13, places=5)
        self.assertAlmostEqual(rtf_per_mb(43.7, 9.13), 43.7 / 9.13, places=5)
        for mk, xk in (((), ()), (("size_mb",), ("size_mb",))):
            with self.assertRaises(ValueError): compute_pareto_frontier(pts, minimize_keys=mk, maximize_keys=xk)
        with self.assertRaises(ValueError): error_reduction_per_mb(10.0, 5.0, 0.0)


class TestLiveTelemetryLedgerAndAuditContract(unittest.TestCase):
    def test_analyze_live_autoresearch_ledger(self) -> None:
        tsv = REPO_ROOT / "autoresearch" / "results.tsv"
        with tsv.open("r", encoding="utf-8", newline="") as fh: rows = list(csv.DictReader(fh, delimiter="\t"))
        counts, s = Counter(r["status"] for r in rows), analyze_autoresearch_ledger(tsv)
        self.assertTrue(s["tracks_count"] == len({r["track"] for r in rows}) and s["tracks_count"] >= 7)
        self.assertTrue((s["total_experiments"], s["status_counts"]) == (len(rows), {k: counts[k] for k in ("BASELINE", "KEEP", "DISCARD", "CRASH")}) and s["total_experiments"] >= 14 and s["total_gpu_budget_s"] > 70000.0)
        self.assertAlmostEqual(s["overall_keep_rate_pct"], 100.0 * counts["KEEP"] / (counts["KEEP"] + counts["DISCARD"] + counts["CRASH"]), places=3)
        self.assertAlmostEqual(s["total_gpu_budget_hours"], s["total_gpu_budget_s"] / 3600.0, places=3)
        tr = s["tracks"]
        for name, thr in (("ear", 16.59), ("read", 2.14), ("voice", 5.0), ("sense", 10.67)): self.assertLessEqual(tr[name]["best_frontier_val"], thr)
        self.assertTrue(tr["ear"]["progress_vs_first_valid_per_gpu_hour"] > 0.0 and tr["read"]["progress_per_gpu_hour"] > 0.0 and tr["voice"]["progress_per_gpu_hour"] > 0.0)
        for name, thr in (("pulse", 0.90), ("embed", 0.75), ("guard", 0.85)): self.assertGreaterEqual(tr[name]["best_frontier_val"], thr)

    def test_cross_modal_edge_profile_and_quantization_live_integrity(self) -> None:
        edge = build_cross_modal_edge_profile(REPO_ROOT); fp = edge["combined_platform_footprint"]
        self.assertTrue((fp["all_shards_under_30mb"], fp["total_conv_integer_nodes"], len(edge["shipped_modalities"])) == (True, 0, 5) and fp["max_shipped_shard_bytes"] < 30_000_000)
        for mod in edge["shipped_modalities"].values(): self.assertEqual((mod["onnx_storage"]["disk_matches_manifest"], mod["onnx_storage"]["all_shards_under_30mb"], mod["conv_integer_nodes"]), (True, True, 0))
        for sp, pf in edge["pareto_frontiers"]["read_vs_tesseract_by_split"].items(): self.assertEqual((pf["frontier_ids"], pf["dominated_ids"]), (["shobdo_read_v2_int8"], ["tesseract_5_ben"]), sp)
        self.assertEqual(edge["pareto_frontiers"]["ear_autoresearch_size_cer"]["frontier_ids"], ["EXP-EAR-008", "EXP-EAR-009", "EXP-EAR-011"])
        self.assertIn("MODEL_CARD_SENSE.md", PUBLISHED_BANGLAT5_REF["source"])
        q = build_quantization_sensitivity_summary(REPO_ROOT)
        self.assertTrue(q["shipped_v1_all_within_0_5pp"] and q["shipped_onnx_zero_conv_integer"] and q["shipped_v1_max_degradation_pp"] <= 0.50 and q["shipped_v1_max_abs_drift_pp"] <= 1.0)

    def test_statistical_audit_json_schema_finite_and_zero_drift(self) -> None:
        self.assertTrue(DEFAULT_OUTPUT.is_file()); raw_text = DEFAULT_OUTPUT.read_text(encoding="utf-8"); data = json.loads(raw_text)
        self.assertEqual((set(data.keys()), data["schema_version"]), ({"schema_version", "generator", "input_provenance", "headline_findings", "wilson_confidence_intervals", "hypothesis_tests", "paired_bootstrap_analyses", "scaling_laws", "autoresearch_trajectory", "cross_modal_edge_pareto", "quantization_sensitivity"}, 1))
        sanitize_finite(data); self.assertEqual(raw_text, json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n")
        reeval = json.loads((REPO_ROOT / "results" / "telemetry" / "voice_v2_reeval.json").read_text(encoding="utf-8"))
        sense_v2 = json.loads((REPO_ROOT / "results" / "telemetry" / "sense_v2.json").read_text(encoding="utf-8"))
        read_v1 = json.loads((REPO_ROOT / "results" / "telemetry" / "read_v1.json").read_text(encoding="utf-8"))
        pro_cis = data["wilson_confidence_intervals"]["voice_phonology_contrasts"]["voice_v2_reeval_bangla_asr"]["pro_a_safe_int8_overall"]
        s2_ci = data["wilson_confidence_intervals"]["sense_region_classification"]["sense_v2_vashantor_bn"]["overall_region_id"]
        r2_ci = data["wilson_confidence_intervals"]["read_ocr_exact_match"]["read_v2_int8"]["printed_multifont"]
        self.assertEqual((pro_cis["per_pct"], pro_cis["contrasts"]["alveolar_r"]["n"], s2_ci["n"], r2_ci["n"], r2_ci["cer_pct"]), (reeval["bangla_asr_untruncated"]["pro_a_safe_int8"]["overall"]["per_pct"], reeval["bangla_asr_untruncated"]["pro_a_safe_int8"]["overall"]["contrast_counts"]["alveolar_r"], sense_v2["benchmarks"]["vashantor_dialect_bn"]["n"], read_v1["benchmarks_int8"]["printed_multifont"]["n"], read_v1["benchmarks_int8"]["printed_multifont"]["cer_pct"]))
        self.assertAlmostEqual(s2_ci["pct"], sense_v2["benchmarks"]["vashantor_dialect_bn"]["region_acc_pct"], places=4)
        self.assertEqual(audit_cli_main(["--repo-root", str(REPO_ROOT), "--output", str(DEFAULT_OUTPUT), "--check"]), 0)
        with tempfile.TemporaryDirectory() as tmp:
            drifted = Path(tmp) / "drifted.json"; drifted.write_text(raw_text.replace('"schema_version": 1', '"schema_version": 999'), encoding="utf-8")
            with self.assertRaises(SystemExit): audit_cli_main(["--repo-root", str(REPO_ROOT), "--output", str(drifted), "--check"])
        self.assertEqual(serialize_audit_json(build_statistical_audit(REPO_ROOT)), raw_text)


if __name__ == "__main__":
    unittest.main()
