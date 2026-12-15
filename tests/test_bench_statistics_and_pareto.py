"""Comprehensive unittest suite for bench/statistics.py, bench/pareto.py, and statistical_audit_v1.json."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest

from bench.pareto import (
    PUBLISHED_BANGLAT5_REF,
    build_cross_modal_edge_profile,
    build_quantization_sensitivity_summary,
    compression_ratio_vs_ref,
    compute_hypervolume_min,
    compute_pareto_frontier,
    error_reduction_per_mb,
    rtf_per_mb,
)
from bench.statistics import (
    Z_95,
    Z_99,
    analyze_autoresearch_ledger,
    cohens_h,
    cohens_h_interpretation,
    fit_power_law_scaling,
    holm_bonferroni_adjust,
    log10_two_sided_p_from_z,
    newcombe_wilson_diff_ci,
    normal_cdf,
    paired_bootstrap_ci,
    pct_to_count,
    sanitize_finite,
    two_proportion_z_test,
    two_sided_p_from_z,
    wilson_ci,
)
from scripts.run_statistical_audit import (
    DEFAULT_OUTPUT,
    build_statistical_audit,
    main as audit_cli_main,
    serialize_audit_json,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestWilsonAndProportions(unittest.TestCase):
    def test_wilson_ci_textbook_midpoint(self) -> None:
        # Textbook 95% Wilson score interval for 50/100: [0.403831, 0.596169]
        ci = wilson_ci(50, 100)
        self.assertEqual(ci["k"], 50)
        self.assertEqual(ci["n"], 100)
        self.assertAlmostEqual(ci["proportion"], 0.5, places=6)
        self.assertAlmostEqual(ci["lower"], 0.403831, places=5)
        self.assertAlmostEqual(ci["upper"], 0.596169, places=5)
        self.assertAlmostEqual(ci["center"], 0.5, places=6)
        self.assertAlmostEqual(ci["ci_low_pct"], 40.3831, places=3)
        self.assertAlmostEqual(ci["ci_high_pct"], 59.6169, places=3)

    def test_wilson_ci_boundary_edge_cases(self) -> None:
        # k = 0: lower == 0.0, exact upper == z^2 / (n + z^2)
        ci0 = wilson_ci(0, 100)
        expected_u0 = (Z_95 * Z_95) / (100.0 + Z_95 * Z_95)
        self.assertEqual(ci0["lower"], 0.0)
        self.assertAlmostEqual(ci0["upper"], expected_u0, places=5)
        self.assertGreater(ci0["upper"], 0.0)

        # k = n: upper == 1.0, exact lower == n / (n + z^2)
        cin = wilson_ci(100, 100)
        expected_ln = 100.0 / (100.0 + Z_95 * Z_95)
        self.assertEqual(cin["upper"], 1.0)
        self.assertAlmostEqual(cin["lower"], expected_ln, places=5)
        self.assertLess(cin["lower"], 1.0)

        # n = 1 boundary
        c10 = wilson_ci(0, 1)
        c11 = wilson_ci(1, 1)
        self.assertEqual(c10["lower"], 0.0)
        self.assertEqual(c11["upper"], 1.0)
        self.assertAlmostEqual(c10["upper"], 1.0 - c11["lower"], places=6)

    def test_wilson_ci_monotonicity_and_validation(self) -> None:
        small_n = wilson_ci(8, 10)
        large_n = wilson_ci(800, 1000)
        self.assertLess(large_n["half_width"], small_n["half_width"])
        ci95 = wilson_ci(70, 100, z=Z_95)
        ci99 = wilson_ci(70, 100, z=Z_99)
        self.assertLess(ci99["lower"], ci95["lower"])
        self.assertGreater(ci99["upper"], ci95["upper"])

        for bad_args in ((-1, 10), (11, 10), (0, 0), (0, -5), (True, 10), (1, False)):
            with self.assertRaises(ValueError):
                wilson_ci(*bad_args)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            wilson_ci(5, 10, z=0.0)
        with self.assertRaises(ValueError):
            wilson_ci(5, 10, z=float("nan"))

    def test_newcombe_wilson_diff_ci_exactness_and_symmetry(self) -> None:
        # Equal arms -> symmetric around 0
        eq = newcombe_wilson_diff_ci(60, 100, 60, 100)
        self.assertEqual(eq["diff"], 0.0)
        self.assertAlmostEqual(eq["ci_low"], -eq["ci_high"], places=6)
        self.assertFalse(eq["excludes_zero"])

        # Reversing arms negates diff and swaps bounds
        fwd = newcombe_wilson_diff_ci(80, 100, 50, 100)
        rev = newcombe_wilson_diff_ci(50, 100, 80, 100)
        self.assertAlmostEqual(fwd["diff"], -rev["diff"], places=6)
        self.assertAlmostEqual(fwd["ci_low"], -rev["ci_high"], places=6)
        self.assertAlmostEqual(fwd["ci_high"], -rev["ci_low"], places=6)
        self.assertTrue(fwd["excludes_zero"])

        # Verify against manual Method-10 calculation
        w1 = wilson_ci(80, 100)
        w2 = wilson_ci(50, 100)
        dl = math.hypot(0.8 - w1["lower"], w2["upper"] - 0.5)
        dh = math.hypot(w1["upper"] - 0.8, 0.5 - w2["lower"])
        self.assertAlmostEqual(fwd["ci_low"], 0.3 - dl, places=4)
        self.assertAlmostEqual(fwd["ci_high"], 0.3 + dh, places=4)

        # Extreme separation (100% vs 0%) stays clamped to [-1, 1]
        ext = newcombe_wilson_diff_ci(50, 50, 0, 50)
        self.assertEqual(ext["diff"], 1.0)
        self.assertEqual(ext["ci_high"], 1.0)
        self.assertGreater(ext["ci_low"], 0.85)
        self.assertTrue(ext["excludes_zero"])

    def test_two_proportion_z_test_and_cohens_h(self) -> None:
        # Degenerate identical zero / one arms do not divide by zero
        z0 = two_proportion_z_test(0, 50, 0, 50)
        z1 = two_proportion_z_test(50, 50, 50, 50)
        self.assertEqual(z0["z_stat"], 0.0)
        self.assertEqual(z0["p_value"], 1.0)
        self.assertEqual(z1["z_stat"], 0.0)
        self.assertEqual(z1["p_value"], 1.0)

        # Classic 80/100 vs 50/100: p_pool=0.65, SE=sqrt(0.65*0.35*0.02)=0.06745369, z=4.447496
        res = two_proportion_z_test(80, 100, 50, 100)
        expected_se = math.sqrt(0.65 * 0.35 * (1 / 100 + 1 / 100))
        expected_z = 0.3 / expected_se
        self.assertAlmostEqual(res["z_stat"], expected_z, places=5)
        self.assertAlmostEqual(res["p_value"], two_sided_p_from_z(expected_z), places=8)
        self.assertTrue(res["significant_05"])
        self.assertTrue(res["significant_01"])
        self.assertTrue(res["significant_001"])
        self.assertEqual(res["effect_size_label"], "medium")

        # Extreme tail (IndicTTS alignment lift: 8270/11562 vs 2647/11562) stays strictly finite
        ext = two_proportion_z_test(8270, 11562, 2647, 11562)
        self.assertGreater(ext["z_stat"], 70.0)
        self.assertLess(ext["log10_p_value"], -1000.0)
        self.assertTrue(math.isfinite(ext["log10_p_value"]))
        self.assertAlmostEqual(ext["cohens_h"], cohens_h(8270 / 11562, 2647 / 11562), places=6)

        # Cohen's h exact identities
        self.assertEqual(cohens_h(0.4, 0.4), 0.0)
        self.assertAlmostEqual(cohens_h(1.0, 0.0), math.pi, places=10)
        self.assertAlmostEqual(cohens_h(0.5, 0.0), math.pi / 2.0, places=10)
        self.assertAlmostEqual(cohens_h(0.2, 0.7), -cohens_h(0.7, 0.2), places=10)
        self.assertEqual(cohens_h_interpretation(0.1), "negligible")
        self.assertEqual(cohens_h_interpretation(0.3), "small")
        self.assertEqual(cohens_h_interpretation(0.6), "medium")
        self.assertEqual(cohens_h_interpretation(0.95), "large")
        with self.assertRaises(ValueError):
            cohens_h(1.1, 0.5)

    def test_normal_cdf_log10_p_and_holm_bonferroni(self) -> None:
        self.assertAlmostEqual(normal_cdf(0.0), 0.5, places=12)
        self.assertAlmostEqual(normal_cdf(Z_95), 0.975, places=6)
        self.assertAlmostEqual(two_sided_p_from_z(Z_95), 0.05, places=6)
        self.assertAlmostEqual(log10_two_sided_p_from_z(Z_95), math.log10(0.05), places=5)
        self.assertEqual(log10_two_sided_p_from_z(0.0), 0.0)

        # Textbook Holm-Bonferroni adjustment: [0.01, 0.04, 0.03, 0.005] -> [0.03, 0.06, 0.06, 0.02]
        adj = holm_bonferroni_adjust([0.01, 0.04, 0.03, 0.005])
        self.assertEqual(adj, [0.03, 0.06, 0.06, 0.02])
        self.assertEqual(holm_bonferroni_adjust([]), [])
        self.assertEqual(pct_to_count(86.0, 1000), 860)


class TestBootstrapAndScaling(unittest.TestCase):
    def test_paired_bootstrap_determinism_exact_and_mc_modes(self) -> None:
        # Exact 2^n sign-flip permutation for n <= 12
        a = [10.0, 12.0, 11.0, 9.5, 10.5, 11.5, 10.2, 11.8]
        b = [6.0, 7.0, 6.5, 5.5, 6.2, 6.8, 5.9, 7.1]
        r1 = paired_bootstrap_ci(a, b, n_resamples=1000, seed=42)
        r2 = paired_bootstrap_ci(a, b, n_resamples=1000, seed=42)
        self.assertEqual(r1, r2)
        self.assertEqual(r1["permutation_mode"], "exact_2^8")
        self.assertLess(r1["ci_low"], r1["diff_mean"])
        self.assertLess(r1["diff_mean"], r1["ci_high"])
        self.assertTrue(r1["excludes_zero"])
        self.assertAlmostEqual(r1["p_value"], 2.0 / 256.0, places=6)

        # Monte Carlo permutation for n > 12
        a15 = [float(i) + 5.0 for i in range(15)]
        b15 = [float(i) + 1.0 for i in range(15)]
        m1 = paired_bootstrap_ci(a15, b15, n_resamples=500, seed=99)
        m2 = paired_bootstrap_ci(a15, b15, n_resamples=500, seed=99)
        self.assertEqual(m1, m2)
        self.assertEqual(m1["permutation_mode"], "monte_carlo")
        self.assertAlmostEqual(m1["diff_mean"], 4.0, places=6)
        self.assertLess(m1["p_value"], 0.01)

        # Degenerate zero-difference arrays
        zero = paired_bootstrap_ci([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], n_resamples=100)
        self.assertEqual(zero["diff_mean"], 0.0)
        self.assertEqual(zero["ci_low"], 0.0)
        self.assertEqual(zero["ci_high"], 0.0)
        self.assertEqual(zero["p_value"], 1.0)
        self.assertFalse(zero["excludes_zero"])

        with self.assertRaises(ValueError):
            paired_bootstrap_ci([1.0], [1.0, 2.0])
        with self.assertRaises(ValueError):
            paired_bootstrap_ci([], [])
        with self.assertRaises(ValueError):
            paired_bootstrap_ci([float("nan")], [1.0])

    def test_power_law_scaling_exact_recovery(self) -> None:
        xs = [2.0, 4.0, 8.0, 16.0]
        ys = [120.0 * (x ** -1.5) for x in xs]
        fit = fit_power_law_scaling(xs, ys)
        self.assertAlmostEqual(fit["exponent_alpha"], 1.5, places=6)
        self.assertAlmostEqual(fit["scale_c"], 120.0, places=5)
        self.assertAlmostEqual(fit["r_squared_loglog"], 1.0, places=6)
        self.assertAlmostEqual(fit["max_abs_rel_err"], 0.0, places=6)

        with self.assertRaises(ValueError):
            fit_power_law_scaling([0.0, 2.0], [1.0, 2.0])
        with self.assertRaises(ValueError):
            fit_power_law_scaling([2.0, 2.0], [1.0, 2.0])


class TestParetoAndEfficiency(unittest.TestCase):
    def test_pareto_dominance_ranks_and_exact_hypervolume(self) -> None:
        # 2D minimization: A(1,3) and B(2,1) are Pareto-optimal; C(3,3) is dominated by both; D(3.5,3.5) is rank 3
        pts = [
            {"id": "A", "x": 1.0, "y": 3.0},
            {"id": "B", "x": 2.0, "y": 1.0},
            {"id": "C", "x": 3.0, "y": 3.0},
            {"id": "D", "x": 3.5, "y": 3.5},
        ]
        res = compute_pareto_frontier(
            pts,
            minimize_keys=("x", "y"),
            reference_point={"x": 4.0, "y": 4.0},
        )
        self.assertEqual(res["frontier_ids"], ["A", "B"])
        self.assertEqual(res["dominated_ids"], ["C", "D"])
        by_id = {p["id"]: p for p in res["points"]}
        self.assertEqual(by_id["A"]["pareto_rank"], 1)
        self.assertEqual(by_id["B"]["pareto_rank"], 1)
        self.assertEqual(by_id["C"]["pareto_rank"], 2)
        self.assertEqual(by_id["D"]["pareto_rank"], 3)
        self.assertEqual(by_id["C"]["dominated_by"], ["A", "B"])
        self.assertEqual(by_id["A"]["dominates"], ["C", "D"])
        # Exact 2D HV of {(1,3), (2,1)} w.r.t. (4,4): (2-1)*(4-3) + (4-2)*(4-1) = 1 + 6 = 7.0
        self.assertAlmostEqual(res["hypervolume_raw"], 7.0, places=6)

        # Exact 3D HV: {(1,2,1), (2,1,2)} w.r.t. (3,3,3) = 4 + 2 - 1 = 5.0
        hv3 = compute_hypervolume_min([(1.0, 2.0, 1.0), (2.0, 1.0, 2.0)], (3.0, 3.0, 3.0))
        self.assertAlmostEqual(hv3, 5.0, places=6)

    def test_pareto_mixed_min_max_objectives_and_efficiency_ratios(self) -> None:
        pts = [
            {"id": "fast_small", "size_mb": 9.0, "err": 6.0, "speed_x": 40.0},
            {"id": "accurate", "size_mb": 10.0, "err": 5.0, "speed_x": 30.0},
            {"id": "dominated", "size_mb": 20.0, "err": 10.0, "speed_x": 25.0},
        ]
        res = compute_pareto_frontier(
            pts,
            minimize_keys=("size_mb", "err"),
            maximize_keys=("speed_x",),
        )
        self.assertEqual(res["frontier_ids"], ["fast_small", "accurate"])
        self.assertEqual(res["dominated_ids"], ["dominated"])
        by_id = {p["id"]: p for p in res["points"]}
        self.assertEqual(by_id["dominated"]["dominated_by"], ["accurate", "fast_small"])

        self.assertAlmostEqual(error_reduction_per_mb(13.45, 2.14, 6.19), (13.45 - 2.14) / 6.19, places=5)
        self.assertAlmostEqual(compression_ratio_vs_ref(1000.0, 48.13), 1000.0 / 48.13, places=5)
        self.assertAlmostEqual(rtf_per_mb(43.7, 9.13), 43.7 / 9.13, places=5)

        with self.assertRaises(ValueError):
            compute_pareto_frontier(pts, minimize_keys=(), maximize_keys=())
        with self.assertRaises(ValueError):
            compute_pareto_frontier(pts, minimize_keys=("size_mb",), maximize_keys=("size_mb",))
        with self.assertRaises(ValueError):
            error_reduction_per_mb(10.0, 5.0, 0.0)


class TestLiveTelemetryLedgerAndAuditContract(unittest.TestCase):
    def test_analyze_live_autoresearch_ledger(self) -> None:
        import csv
        from collections import Counter

        tsv = REPO_ROOT / "autoresearch" / "results.tsv"
        with tsv.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        counts = Counter(r["status"] for r in rows)
        summary = analyze_autoresearch_ledger(tsv)
        self.assertEqual(summary["total_experiments"], len(rows))
        self.assertGreaterEqual(summary["total_experiments"], 14)
        self.assertEqual(summary["tracks_count"], 7)
        self.assertEqual(
            summary["status_counts"],
            {
                "BASELINE": counts["BASELINE"],
                "KEEP": counts["KEEP"],
                "DISCARD": counts["DISCARD"],
                "CRASH": counts["CRASH"],
            },
        )
        non_base = counts["KEEP"] + counts["DISCARD"] + counts["CRASH"]
        self.assertAlmostEqual(summary["overall_keep_rate_pct"], 100.0 * counts["KEEP"] / non_base, places=3)
        self.assertGreater(summary["total_gpu_budget_s"], 70000.0)
        self.assertAlmostEqual(summary["total_gpu_budget_hours"], summary["total_gpu_budget_s"] / 3600.0, places=3)

        tracks = summary["tracks"]
        self.assertLessEqual(tracks["ear"]["best_frontier_val"], 16.59)
        self.assertGreater(tracks["ear"]["progress_vs_first_valid_per_gpu_hour"], 0.0)

        self.assertLessEqual(tracks["read"]["best_frontier_val"], 2.14)
        self.assertGreater(tracks["read"]["progress_per_gpu_hour"], 0.0)

        self.assertLessEqual(tracks["voice"]["best_frontier_val"], 5.0)
        self.assertGreater(tracks["voice"]["progress_per_gpu_hour"], 0.0)

        self.assertLessEqual(tracks["sense"]["best_frontier_val"], 10.67)
        self.assertIn("pulse", tracks)
        self.assertGreaterEqual(tracks["pulse"]["best_frontier_val"], 0.90)
        self.assertIn("embed", tracks)
        self.assertGreaterEqual(tracks["embed"]["best_frontier_val"], 0.75)
        self.assertIn("guard", tracks)
        self.assertGreaterEqual(tracks["guard"]["best_frontier_val"], 0.90)

    def test_cross_modal_edge_profile_and_quantization_live_integrity(self) -> None:
        edge = build_cross_modal_edge_profile(REPO_ROOT)
        fp = edge["combined_platform_footprint"]
        self.assertTrue(fp["all_shards_under_30mb"])
        self.assertLess(fp["max_shipped_shard_bytes"], 30_000_000)
        self.assertEqual(fp["total_conv_integer_nodes"], 0)
        self.assertEqual(len(edge["shipped_modalities"]), 5)
        for mod in edge["shipped_modalities"].values():
            self.assertTrue(mod["onnx_storage"]["disk_matches_manifest"])
            self.assertTrue(mod["onnx_storage"]["all_shards_under_30mb"])
            self.assertEqual(mod["conv_integer_nodes"], 0)

        # Read v2 must strictly Pareto-dominate Tesseract 5 ben on all 4 OCR splits
        for sp, pf in edge["pareto_frontiers"]["read_vs_tesseract_by_split"].items():
            self.assertEqual(pf["frontier_ids"], ["shobdo_read_v2_int8"], msg=f"OCR split {sp}")
            self.assertEqual(pf["dominated_ids"], ["tesseract_5_ben"], msg=f"OCR split {sp}")

        # Ear EXP-EAR-008 (23.31 MB acoustic) and EXP-EAR-009 (24.22 MB + 889 KB KN-3Gram LM) form the Ear Pareto frontier
        self.assertEqual(edge["pareto_frontiers"]["ear_autoresearch_size_cer"]["frontier_ids"], ["EXP-EAR-008", "EXP-EAR-009", "EXP-EAR-011"])

        # BanglaT5 reference must carry explicit repo documentation source
        self.assertIn("MODEL_CARD_SENSE.md", PUBLISHED_BANGLAT5_REF["source"])

        quant = build_quantization_sensitivity_summary(REPO_ROOT)
        self.assertTrue(quant["shipped_v1_all_within_0_5pp"])
        self.assertTrue(quant["shipped_onnx_zero_conv_integer"])
        self.assertLessEqual(quant["shipped_v1_max_degradation_pp"], 0.50)
        self.assertLessEqual(quant["shipped_v1_max_abs_drift_pp"], 1.0)

    def test_statistical_audit_json_schema_finite_and_zero_drift(self) -> None:
        self.assertTrue(DEFAULT_OUTPUT.is_file(), f"Missing generated audit: {DEFAULT_OUTPUT}")
        raw_text = DEFAULT_OUTPUT.read_text(encoding="utf-8")
        data = json.loads(raw_text)

        # Must contain all top-level scientific sections
        expected_keys = {
            "schema_version",
            "generator",
            "input_provenance",
            "headline_findings",
            "wilson_confidence_intervals",
            "hypothesis_tests",
            "paired_bootstrap_analyses",
            "scaling_laws",
            "autoresearch_trajectory",
            "cross_modal_edge_pareto",
            "quantization_sensitivity",
        }
        self.assertEqual(set(data.keys()), expected_keys)
        self.assertEqual(data["schema_version"], 1)

        # Strict finite-float & allow_nan=False check
        sanitize_finite(data)
        dumped = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
        self.assertEqual(raw_text, dumped)

        # Cross-verify zero-fabrication against live source telemetry files
        reeval = json.loads((REPO_ROOT / "results" / "telemetry" / "voice_v2_reeval.json").read_text(encoding="utf-8"))
        sense_v2 = json.loads((REPO_ROOT / "results" / "telemetry" / "sense_v2.json").read_text(encoding="utf-8"))
        read_v1 = json.loads((REPO_ROOT / "results" / "telemetry" / "read_v1.json").read_text(encoding="utf-8"))

        pro_cis = data["wilson_confidence_intervals"]["voice_phonology_contrasts"]["voice_v2_reeval_bangla_asr"]["pro_a_safe_int8_overall"]
        self.assertEqual(pro_cis["per_pct"], reeval["bangla_asr_untruncated"]["pro_a_safe_int8"]["overall"]["per_pct"])
        self.assertEqual(
            pro_cis["contrasts"]["alveolar_r"]["n"],
            reeval["bangla_asr_untruncated"]["pro_a_safe_int8"]["overall"]["contrast_counts"]["alveolar_r"],
        )

        s2_reg_ci = data["wilson_confidence_intervals"]["sense_region_classification"]["sense_v2_vashantor_bn"]["overall_region_id"]
        self.assertEqual(s2_reg_ci["n"], sense_v2["benchmarks"]["vashantor_dialect_bn"]["n"])
        self.assertAlmostEqual(s2_reg_ci["pct"], sense_v2["benchmarks"]["vashantor_dialect_bn"]["region_acc_pct"], places=4)

        r2_printed_ci = data["wilson_confidence_intervals"]["read_ocr_exact_match"]["read_v2_int8"]["printed_multifont"]
        self.assertEqual(r2_printed_ci["n"], read_v1["benchmarks_int8"]["printed_multifont"]["n"])
        self.assertEqual(r2_printed_ci["cer_pct"], read_v1["benchmarks_int8"]["printed_multifont"]["cer_pct"])

        # CLI --check mode must pass with exit code 0 on committed file
        rc = audit_cli_main(["--repo-root", str(REPO_ROOT), "--output", str(DEFAULT_OUTPUT), "--check"])
        self.assertEqual(rc, 0)

        # CLI --check must fail closed on 1-byte drift
        with tempfile.TemporaryDirectory() as tmp:
            drifted = Path(tmp) / "drifted.json"
            drifted.write_text(raw_text.replace('"schema_version": 1', '"schema_version": 999'), encoding="utf-8")
            with self.assertRaises(SystemExit):
                audit_cli_main(["--repo-root", str(REPO_ROOT), "--output", str(drifted), "--check"])

        # Fresh rebuild must equal committed file byte-for-byte
        self.assertEqual(serialize_audit_json(build_statistical_audit(REPO_ROOT)), raw_text)


if __name__ == "__main__":
    unittest.main()
