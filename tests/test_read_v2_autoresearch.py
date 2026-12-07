"""Pure-Python unit tests for EXP-READ-003 (Shobdo Read v2 Curriculum AutoResearch).

Verifies exact-valley-match BN-HTRd page filtering, 2-stage curriculum sampling & LR/SWA
schedules, fail-closed export/benchmark gates, Karpathy KEEP/DISCARD decisions against
`autoresearch/results.tsv`, `py_compile`, and zero-GPU `--dry-run` CLI without torch or PIL.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import py_compile
import random
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.autoresearch_ledger import best_by_track, load_results
from scripts.autoresearch_read_v2 import (
    DEFAULT_FRONTIER_PRINTED_CER_PCT,
    DEFAULT_NUM_GLOBAL_BLOCKS,
    DEFAULT_STAGE1_LR,
    DEFAULT_STAGE1_STEPS,
    DEFAULT_STAGE2_HTRD_PROB,
    DEFAULT_STAGE2_LR,
    DEFAULT_STAGE2_STEPS,
    DEFAULT_TOTAL_STEPS,
    EXPERIMENT_ID,
    build_read_v2_plan,
    decide_read_v2_experiment,
    detect_valley_bands_from_profile,
    evaluate_read_v2_gates,
    filter_aligned_htrd_pages,
    get_curriculum_step_config,
    sample_curriculum_domain,
    select_read_v2_swa_candidates,
)


def _make_ink_profile(height: int, active_spans: list[tuple[int, int]], ink_val: float = 0.08) -> list[float]:
    prof = [0.001] * height
    for y0, y1 in active_spans:
        for y in range(max(0, y0), min(height, y1)):
            prof[y] = ink_val
    return prof


class TestExactValleyMatchHTRDFilter(unittest.TestCase):
    def test_keeps_exact_valley_match_pages_via_bands_and_ink_profile(self) -> None:
        pages = [
            {
                "source_id": "page_bands_ok",
                "gt_lines": [
                    "বাংলা ভাষা আমাদের অহংকার।",
                    "বিজ্ঞান ও প্রযুক্তির উন্নতি।",
                    "শব্দ একটি উন্মুক্ত মডেল।",
                ],
                "bands": [
                    (12, 20, 320, 56),
                    (14, 70, 308, 108),
                    (10, 122, 296, 158),
                ],
            },
            {
                "source_id": "page_profile_ok",
                "label": "ঢাকা শহরের সকালের রোদ সুন্দর।\nচট্টগ্রাম বন্দরের জাহাজ ছাড়ল।\nসিলেটের চা বাগানে বৃষ্টি পড়ছে।",
                "ink_profile": _make_ink_profile(240, [(20, 52), (76, 110), (134, 166)]),
                "band_x_spans": [(10, 310), (15, 305), (12, 292)],
            },
        ]
        kept, summary = filter_aligned_htrd_pages(pages)
        self.assertEqual(summary["total_pages"], 2)
        self.assertEqual(summary["kept_pages"], 2)
        self.assertEqual(summary["rejected_pages"], 0)
        self.assertEqual(summary["kept_lines"], 6)
        self.assertEqual(summary["rejection_reasons"], {})
        self.assertEqual([p["source_id"] for p in kept], ["page_bands_ok", "page_profile_ok"])
        for p in kept:
            self.assertEqual(p["band_delta"], 0)
            self.assertEqual(len(p["aligned_pairs"]), 3)
            self.assertLessEqual(p["height_cv"], 0.35)
            self.assertGreaterEqual(p["min_aspect_ratio"], 1.5)

    def test_rejects_shifted_mismatched_band_counts_with_no_uniform_fallback(self) -> None:
        # Both pre-extracted band mismatch and ink-profile merged-line mismatch must be rejected
        merged_profile = _make_ink_profile(240, [(20, 54), (72, 168)])  # 2 ink bands for 3 GT lines!
        pages = [
            {
                "source_id": "missing_one_band",
                "gt_lines": ["লাইন এক এখানে আছে।", "লাইন দুই এখানে আছে।", "লাইন তিন এখানে আছে।"],
                "bands": [(10, 20, 300, 56), (10, 72, 300, 108)],
            },
            {
                "source_id": "extra_one_band",
                "gt_lines": ["লাইন এক এখানে আছে।", "লাইন দুই এখানে আছে।"],
                "bands": [(10, 20, 300, 56), (10, 72, 300, 108), (10, 124, 300, 160)],
            },
            {
                "source_id": "profile_merged_double_line",
                "gt_lines": ["প্রথম লাইন লেখা।", "দ্বিতীয় লাইন লেখা।", "তৃতীয় লাইন লেখা।"],
                "ink_profile": merged_profile,
                "page_width": 320,
            },
        ]
        det = detect_valley_bands_from_profile(merged_profile, target_lines=3, max_band_delta=0)
        self.assertFalse(det["matched"])
        self.assertEqual(det["bands"], [])

        kept, summary = filter_aligned_htrd_pages(pages)
        self.assertEqual(kept, [])
        self.assertEqual(summary["kept_pages"], 0)
        self.assertEqual(summary["rejected_pages"], 3)
        self.assertEqual(summary["rejection_reasons"].get("band_count_mismatch"), 3)

    def test_rejects_degenerate_aspect_ratio_and_inconsistent_heights_and_overlaps(self) -> None:
        pages = [
            {
                "source_id": "bad_aspect_ratio",
                "gt_lines": ["বাংলা অক্ষর পরীক্ষা।", "দ্বিতীয় লাইন এখানে।"],
                "bands": [(10, 20, 300, 56), (10, 70, 58, 110)],  # 48 / 40 = 1.2 < 1.5
            },
            {
                "source_id": "inconsistent_row_heights",
                "gt_lines": ["প্রথম লাইন এখানে।", "দ্বিতীয় লাইন এখানে।", "তৃতীয় লাইন এখানে।"],
                "bands": [
                    (10, 10, 300, 26),   # h=16
                    (10, 35, 300, 125),  # h=90 (ratio 5.625 > 2.6, CV > 0.35)
                    (10, 135, 300, 155), # h=20
                ],
            },
            {
                "source_id": "heavy_overlap",
                "gt_lines": ["প্রথম লাইন এখানে।", "দ্বিতীয় লাইন এখানে।"],
                "bands": [(10, 20, 300, 60), (10, 35, 300, 75)],  # overlap 25/40 = 0.625 > 0.30
            },
            {
                "source_id": "too_short_band",
                "gt_lines": ["প্রথম লাইন এখানে।", "দ্বিতীয় লাইন এখানে।"],
                "bands": [(10, 20, 300, 30), (10, 45, 300, 55)],  # h=10 < 14
            },
        ]
        kept, summary = filter_aligned_htrd_pages(pages)
        self.assertEqual(kept, [])
        self.assertEqual(summary["rejected_pages"], 4)
        self.assertEqual(summary["rejection_reasons"]["degenerate_aspect_ratio"], 1)
        self.assertEqual(summary["rejection_reasons"]["inconsistent_row_heights"], 1)
        self.assertEqual(summary["rejection_reasons"]["overlapping_bands"], 1)
        self.assertEqual(summary["rejection_reasons"]["band_too_short"], 1)

    def test_optional_tolerance_trims_only_tiny_outer_margin_artifact(self) -> None:
        pages = [
            {
                "source_id": "tiny_top_header_smudge",
                "gt_lines": ["লাইন এক বাংলা।", "লাইন দুই বাংলা।", "লাইন তিন বাংলা।"],
                "bands": [
                    (10, 2, 120, 16),     # h=14 < 0.45 * 40 -> tiny top artifact
                    (10, 30, 310, 70),    # h=40
                    (10, 82, 305, 122),   # h=40
                    (10, 134, 295, 174),  # h=40
                ],
            },
            {
                "source_id": "four_real_lines_for_three_labels",
                "gt_lines": ["লাইন এক বাংলা।", "লাইন দুই বাংলা।", "লাইন তিন বাংলা।"],
                "bands": [
                    (10, 10, 310, 50),
                    (10, 60, 310, 100),
                    (10, 110, 310, 150),
                    (10, 160, 310, 200),
                ],
            },
        ]
        # Strict default (max_band_delta=0) rejects both
        kept_strict, _ = filter_aligned_htrd_pages(pages, max_band_delta=0)
        self.assertEqual(kept_strict, [])

        # With max_band_delta=1, trims ONLY the outer margin speck; still rejects 4-equal-line ambiguity
        kept_tol, summary_tol = filter_aligned_htrd_pages(pages, max_band_delta=1)
        self.assertEqual([p["source_id"] for p in kept_tol], ["tiny_top_header_smudge"])
        self.assertEqual(len(kept_tol[0]["aligned_bands"]), 3)
        self.assertEqual(kept_tol[0]["aligned_bands"][0], (10, 30, 310, 70))
        self.assertEqual(summary_tol["rejection_reasons"]["band_count_mismatch"], 1)


class TestTwoStageCurriculumScheduleAndSWA(unittest.TestCase):
    def test_stage1_zero_percent_and_stage2_twenty_percent_handwritten_sampling(self) -> None:
        # Analytical schedule check across Stage 1 [0..8499] and Stage 2 [8500..10999]
        for step in (0, 500, 4250, DEFAULT_STAGE1_STEPS - 1):
            cfg = get_curriculum_step_config(step)
            self.assertEqual(cfg["stage"], 1)
            self.assertEqual(cfg["handwritten_prob"], 0.0)
            self.assertEqual(cfg["printed_clean_prob"], 1.0)
            self.assertEqual(cfg["domain_weights"]["bn_htrd"], 0.0)
            self.assertAlmostEqual(sum(cfg["domain_weights"].values()), 1.0, places=6)
            self.assertFalse(cfg["use_ema"])
            self.assertFalse(cfg["collect_swa"])

        for step in (DEFAULT_STAGE1_STEPS, 9500, DEFAULT_TOTAL_STEPS - 1):
            cfg = get_curriculum_step_config(step)
            self.assertEqual(cfg["stage"], 2)
            self.assertAlmostEqual(cfg["handwritten_prob"], DEFAULT_STAGE2_HTRD_PROB, places=6)
            self.assertAlmostEqual(cfg["printed_clean_prob"], 0.80, places=6)
            self.assertAlmostEqual(cfg["domain_weights"]["bn_htrd"], 0.20, places=6)
            self.assertAlmostEqual(sum(cfg["domain_weights"].values()), 1.0, places=6)
            self.assertTrue(cfg["use_ema"])

        # Empirical Monte Carlo check
        rng = random.Random(20261207)
        s1_samples = [sample_curriculum_domain(3000, rng) for _ in range(5000)]
        self.assertEqual(s1_samples.count("bn_htrd"), 0)

        s2_samples = [sample_curriculum_domain(9800, rng) for _ in range(10000)]
        htrd_frac = s2_samples.count("bn_htrd") / len(s2_samples)
        clean_frac = 1.0 - htrd_frac
        self.assertAlmostEqual(htrd_frac, 0.20, delta=0.015)
        self.assertAlmostEqual(clean_frac, 0.80, delta=0.015)

    def test_stage2_uses_lower_cosine_lr_and_plan_keeps_num_global_2(self) -> None:
        lr_s1_start = get_curriculum_step_config(0)["lr"]
        lr_s1_peak = get_curriculum_step_config(499)["lr"]
        lr_s1_mid = get_curriculum_step_config(4500)["lr"]
        lr_s1_end = get_curriculum_step_config(DEFAULT_STAGE1_STEPS - 1)["lr"]

        lr_s2_start = get_curriculum_step_config(DEFAULT_STAGE1_STEPS)["lr"]
        lr_s2_peak = get_curriculum_step_config(DEFAULT_STAGE1_STEPS + 99)["lr"]
        lr_s2_mid = get_curriculum_step_config(DEFAULT_STAGE1_STEPS + 1300)["lr"]
        lr_s2_end = get_curriculum_step_config(DEFAULT_TOTAL_STEPS - 1)["lr"]

        self.assertLess(lr_s1_start, lr_s1_peak)
        self.assertAlmostEqual(lr_s1_peak, DEFAULT_STAGE1_LR, places=9)
        self.assertGreater(lr_s1_peak, lr_s1_mid)
        self.assertGreater(lr_s1_mid, lr_s1_end)

        self.assertLess(lr_s2_start, lr_s2_peak)
        self.assertAlmostEqual(lr_s2_peak, DEFAULT_STAGE2_LR, places=9)
        self.assertLess(lr_s2_peak, lr_s1_peak)  # Stage 2 peak LR strictly lower than Stage 1
        self.assertGreater(lr_s2_peak, lr_s2_mid)
        self.assertGreater(lr_s2_mid, lr_s2_end)

        plan = build_read_v2_plan()
        self.assertEqual(plan["experiment_id"], EXPERIMENT_ID)
        self.assertEqual(plan["architecture"]["num_global_blocks"], DEFAULT_NUM_GLOBAL_BLOCKS)
        self.assertEqual(plan["architecture"]["num_global_blocks"], 2)
        self.assertTrue(plan["architecture"]["with_sgm"])
        self.assertTrue(plan["architecture"]["sgm_stripped_at_export"])
        self.assertEqual(plan["curriculum"]["total_steps"], DEFAULT_TOTAL_STEPS)
        self.assertEqual(plan["curriculum"]["stage1"]["num_steps"], DEFAULT_STAGE1_STEPS)
        self.assertEqual(plan["curriculum"]["stage2"]["num_steps"], DEFAULT_STAGE2_STEPS)

    def test_swa_tail_selection_respects_printed_regression_guard(self) -> None:
        history = [
            {"step": 8750, "composite_cer": 4.10, "val_printed_cer": 2.02},  # early S2 (before tail)
            {"step": 9250, "composite_cer": 3.80, "val_printed_cer": 2.90},  # regressed printed (> 2.05+0.35)
            {"step": 9500, "composite_cer": float("nan"), "val_printed_cer": 2.05},
            {"step": 9750, "composite_cer": 4.25, "val_printed_cer": 2.10},
            {"step": 10000, "composite_cer": 4.15, "val_printed_cer": 2.08},
            {"step": 10500, "composite_cer": 4.20, "val_printed_cer": 2.12},
            {"step": 11000, "composite_cer": 4.30, "val_printed_cer": 2.06},
        ]
        chosen = select_read_v2_swa_candidates(
            history,
            stage1_steps=DEFAULT_STAGE1_STEPS,
            total_steps=DEFAULT_TOTAL_STEPS,
            top_k=3,
            best_stage1_printed_cer=2.05,
        )
        self.assertEqual([c["step"] for c in chosen], [10000, 10500, 9750])


class TestReadV2GatesAndKarpathyDecision(unittest.TestCase):
    def _passing_report(self) -> dict:
        return {
            "family": "read_v1",
            "gpu": "Tesla T4",
            "elapsed_s": 1820.0,
            "onnx_export": {
                "ok": True,
                "det_bytes": 1_505_779,
                "rec_bytes": 4_688_971,
                "total_mb": 6.19,
                "conv_integer_nodes": 0,
                "sgm_nodes": 0,
            },
            "cpu_1t_page_10lines_total_ms": 141.82,
            "delta_cer_int8_vs_fp32_printed": 0.03,
            "benchmarks_int8": {
                "ui_screenshots": {"n": 300, "cer_pct": 1.40},
                "printed_multifont": {"n": 300, "cer_pct": 2.05},
                "bengali_ocr_synthetic_test": {"n": 400, "cer_pct": 3.50},
                "bn_htrd_handwritten": {"n": 300, "cer_pct": 49.20},
            },
            "tesseract_ben_baseline": {
                "printed_multifont": {"n": 150, "cer_pct": 13.45},
                "bn_htrd_handwritten": {"n": 150, "cer_pct": 73.15},
            },
        }

    def test_gate_evaluator_passes_valid_report_and_catches_every_violation(self) -> None:
        ok = evaluate_read_v2_gates(self._passing_report(), strict=True)
        self.assertTrue(ok["passed"])
        self.assertEqual(ok["failures"], [])
        self.assertTrue(ok["targets"]["total_mb_le_6_5"])
        self.assertTrue(ok["targets"]["page_10lines_le_150ms"])

        # Boundary: total_mb == 6.80 passes; 6.81 fails
        rep_edge = self._passing_report()
        rep_edge["onnx_export"]["total_mb"] = 6.80
        self.assertTrue(evaluate_read_v2_gates(rep_edge)["passed"])

        rep_big = self._passing_report()
        rep_big["onnx_export"]["total_mb"] = 6.81
        res_big = evaluate_read_v2_gates(rep_big)
        self.assertFalse(res_big["passed"])
        self.assertIn("total_mb_le_6_8", res_big["failures"])

        # ConvInteger > 0 fails
        rep_ci = self._passing_report()
        rep_ci["onnx_export"]["conv_integer_nodes"] = 1
        res_ci = evaluate_read_v2_gates(rep_ci)
        self.assertFalse(res_ci["passed"])
        self.assertIn("zero_conv_integer", res_ci["failures"])

        # SGM node leak fails
        rep_sgm = self._passing_report()
        rep_sgm["onnx_export"]["sgm_nodes"] = 3
        res_sgm = evaluate_read_v2_gates(rep_sgm)
        self.assertFalse(res_sgm["passed"])
        self.assertIn("zero_sgm_nodes", res_sgm["failures"])

        # Printed INT8 CER >= 2.56 fails
        rep_cer = self._passing_report()
        rep_cer["benchmarks_int8"]["printed_multifont"]["cer_pct"] = DEFAULT_FRONTIER_PRINTED_CER_PCT
        res_cer = evaluate_read_v2_gates(rep_cer)
        self.assertFalse(res_cer["passed"])
        self.assertIn("printed_int8_cer_beats_frontier", res_cer["failures"])

        # Oversized shard (>= 30 MB) and failing handwritten vs Tesseract fail + strict raises ValueError
        rep_bad = self._passing_report()
        rep_bad["onnx_export"]["rec_bytes"] = 30_000_000
        rep_bad["benchmarks_int8"]["bn_htrd_handwritten"]["cer_pct"] = 74.0
        res_bad = evaluate_read_v2_gates(rep_bad)
        self.assertFalse(res_bad["passed"])
        self.assertIn("rec_bytes_under_30mb", res_bad["failures"])
        self.assertIn("handwritten_beats_tesseract", res_bad["failures"])
        with self.assertRaises(ValueError):
            evaluate_read_v2_gates(rep_bad, strict=True)

    def test_karpathy_decision_against_committed_results_tsv(self) -> None:
        tsv = REPO_ROOT / "autoresearch" / "results.tsv"
        self.assertTrue(tsv.is_file())
        cur = best_by_track(load_results(tsv))["read"]

        improved = copy.deepcopy(self._passing_report())
        improved["benchmarks_int8"]["printed_multifont"]["cer_pct"] = round(max(0.10, cur.primary_val - 0.30), 2)
        keep = decide_read_v2_experiment(improved, tsv_path=tsv)
        self.assertEqual(keep["frontier_exp_id"], cur.exp_id)
        self.assertAlmostEqual(keep["frontier_printed_cer_pct"], cur.primary_val, places=2)
        self.assertEqual(keep["status"], "KEEP")
        self.assertLess(keep["delta_vs_frontier_pp"], 0.0)

        # Regressed printed CER (EXP-READ-002 failure mode) -> DISCARD
        regressed = copy.deepcopy(self._passing_report())
        regressed["benchmarks_int8"]["printed_multifont"]["cer_pct"] = round(cur.primary_val + 0.50, 2)
        disc_cer = decide_read_v2_experiment(regressed, tsv_path=tsv)
        self.assertEqual(disc_cer["status"], "DISCARD")

        # Better printed CER but SGM leak or >6.8 MB -> DISCARD
        bad_export = copy.deepcopy(improved)
        bad_export["onnx_export"]["total_mb"] = 7.01
        bad_export["onnx_export"]["sgm_nodes"] = 1
        disc_exp = decide_read_v2_experiment(bad_export, tsv_path=tsv)
        self.assertEqual(disc_exp["status"], "DISCARD")


class TestReadV2SyntaxAndDryRunCLI(unittest.TestCase):
    def test_py_compile_autoresearch_read_v2(self) -> None:
        target = REPO_ROOT / "scripts" / "autoresearch_read_v2.py"
        self.assertTrue(target.is_file())
        with tempfile.TemporaryDirectory() as td:
            cfile = str(Path(td) / "autoresearch_read_v2.pyc")
            py_compile.compile(str(target), cfile=cfile, doraise=True)

    def test_dry_run_cli_exits_zero_without_gpu_or_network(self) -> None:
        cmd = [sys.executable, str(REPO_ROOT / "scripts" / "autoresearch_read_v2.py"), "--dry-run"]
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, f"--dry-run failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["mode"], "dry_run")
        self.assertEqual(payload["experiment_id"], EXPERIMENT_ID)
        self.assertEqual(payload["htrd_filter_self_check"]["kept_source_ids"], ["htrd_clean_exact"])
        self.assertEqual(payload["htrd_filter_self_check"]["summary"]["rejected_pages"], 2)
        self.assertEqual(payload["curriculum_self_check"]["stage1_start_htrd_prob"], 0.0)
        self.assertEqual(payload["curriculum_self_check"]["stage2_start_htrd_prob"], 0.20)
        self.assertEqual(payload["curriculum_self_check"]["stage1_empirical_htrd_rate"], 0.0)
        self.assertAlmostEqual(payload["curriculum_self_check"]["stage2_empirical_htrd_rate"], 0.20, delta=0.025)
        self.assertTrue(payload["gates_self_check"]["pass_case_passed"])
        self.assertEqual(payload["gates_self_check"]["pass_case_status"], "KEEP")
        self.assertFalse(payload["gates_self_check"]["regress_case_passed"])
        self.assertEqual(payload["gates_self_check"]["regress_case_status"], "DISCARD")


if __name__ == "__main__":
    unittest.main()
