"""Pure-Python unit tests for EXP-READ-003 (Shobdo Read v2 Curriculum AutoResearch)."""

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

from scripts.autoresearch_ledger import best_by_track, load_results  # noqa: E402
from scripts.autoresearch_read_v2 import (  # noqa: E402
    DEFAULT_FRONTIER_PRINTED_CER_PCT, DEFAULT_NUM_GLOBAL_BLOCKS, DEFAULT_STAGE1_LR, DEFAULT_STAGE1_STEPS,
    DEFAULT_STAGE2_HTRD_PROB, DEFAULT_STAGE2_LR, DEFAULT_STAGE2_STEPS, DEFAULT_TOTAL_STEPS, EXPERIMENT_ID,
    build_read_v2_plan, decide_read_v2_experiment, detect_valley_bands_from_profile, evaluate_read_v2_gates,
    filter_aligned_htrd_pages, get_curriculum_step_config, sample_curriculum_domain, select_read_v2_swa_candidates,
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
            {"source_id": "page_bands_ok", "gt_lines": ["বাংলা ভাষা আমাদের অহংকার।", "বিজ্ঞান ও প্রযুক্তির উন্নতি।", "শব্দ একটি উন্মুক্ত মডেল।"],
             "bands": [(12, 20, 320, 56), (14, 70, 308, 108), (10, 122, 296, 158)]},
            {"source_id": "page_profile_ok", "label": "ঢাকা শহরের সকালের রোদ সুন্দর।\nচট্টগ্রাম বন্দরের জাহাজ ছাড়ল।\nসিলেটের চা বাগানে বৃষ্টি পড়ছে।",
             "ink_profile": _make_ink_profile(240, [(20, 52), (76, 110), (134, 166)]), "band_x_spans": [(10, 310), (15, 305), (12, 292)]},
        ]
        kept, s = filter_aligned_htrd_pages(pages)
        self.assertEqual((s["total_pages"], s["kept_pages"], s["rejected_pages"], s["kept_lines"], s["rejection_reasons"],
                          [p["source_id"] for p in kept]), (2, 2, 0, 6, {}, ["page_bands_ok", "page_profile_ok"]))
        for p in kept:
            self.assertEqual((p["band_delta"], len(p["aligned_pairs"])), (0, 3))
            self.assertLessEqual(p["height_cv"], 0.35)
            self.assertGreaterEqual(p["min_aspect_ratio"], 1.5)

    def test_rejects_shifted_mismatched_band_counts_with_no_uniform_fallback(self) -> None:
        merged_profile = _make_ink_profile(240, [(20, 54), (72, 168)])
        pages = [
            {"source_id": "missing_one_band", "gt_lines": ["লাইন এক এখানে আছে।", "লাইন দুই এখানে আছে।", "লাইন তিন এখানে আছে।"],
             "bands": [(10, 20, 300, 56), (10, 72, 300, 108)]},
            {"source_id": "extra_one_band", "gt_lines": ["লাইন এক এখানে আছে।", "লাইন দুই এখানে আছে।"],
             "bands": [(10, 20, 300, 56), (10, 72, 300, 108), (10, 124, 300, 160)]},
            {"source_id": "profile_merged_double_line", "gt_lines": ["প্রথম লাইন লেখা।", "দ্বিতীয় লাইন লেখা।", "তৃতীয় লাইন লেখা।"],
             "ink_profile": merged_profile, "page_width": 320},
        ]
        det = detect_valley_bands_from_profile(merged_profile, target_lines=3, max_band_delta=0)
        self.assertEqual((det["matched"], det["bands"]), (False, []))
        kept, s = filter_aligned_htrd_pages(pages)
        self.assertEqual((kept, s["kept_pages"], s["rejected_pages"], s["rejection_reasons"].get("band_count_mismatch")), ([], 0, 3, 3))

    def test_rejects_degenerate_aspect_ratio_and_inconsistent_heights_and_overlaps(self) -> None:
        kept, s = filter_aligned_htrd_pages([
            {"source_id": "bad_aspect_ratio", "gt_lines": ["বাংলা অক্ষর পরীক্ষা।", "দ্বিতীয় লাইন এখানে।"], "bands": [(10, 20, 300, 56), (10, 70, 58, 110)]},
            {"source_id": "inconsistent_row_heights", "gt_lines": ["প্রথম লাইন এখানে।", "দ্বিতীয় লাইন এখানে।", "তৃতীয় লাইন এখানে।"],
             "bands": [(10, 10, 300, 26), (10, 35, 300, 125), (10, 135, 300, 155)]},
            {"source_id": "heavy_overlap", "gt_lines": ["প্রথম লাইন এখানে।", "দ্বিতীয় লাইন এখানে।"], "bands": [(10, 20, 300, 60), (10, 35, 300, 75)]},
            {"source_id": "too_short_band", "gt_lines": ["প্রথম লাইন এখানে।", "দ্বিতীয় লাইন এখানে।"], "bands": [(10, 20, 300, 30), (10, 45, 300, 55)]},
        ])
        self.assertEqual((kept, s["rejected_pages"], s["rejection_reasons"]["degenerate_aspect_ratio"],
                          s["rejection_reasons"]["inconsistent_row_heights"], s["rejection_reasons"]["overlapping_bands"],
                          s["rejection_reasons"]["band_too_short"]), ([], 4, 1, 1, 1, 1))

    def test_optional_tolerance_trims_only_tiny_outer_margin_artifact(self) -> None:
        pages = [
            {"source_id": "tiny_top_header_smudge", "gt_lines": ["লাইন এক বাংলা।", "লাইন দুই বাংলা।", "লাইন তিন বাংলা।"],
             "bands": [(10, 2, 120, 16), (10, 30, 310, 70), (10, 82, 305, 122), (10, 134, 295, 174)]},
            {"source_id": "four_real_lines_for_three_labels", "gt_lines": ["লাইন এক বাংলা।", "লাইন দুই বাংলা।", "লাইন তিন বাংলা।"],
             "bands": [(10, 10, 310, 50), (10, 60, 310, 100), (10, 110, 310, 150), (10, 160, 310, 200)]},
        ]
        self.assertEqual(filter_aligned_htrd_pages(pages, max_band_delta=0)[0], [])
        kept, s = filter_aligned_htrd_pages(pages, max_band_delta=1)
        self.assertEqual(([p["source_id"] for p in kept], len(kept[0]["aligned_bands"]), kept[0]["aligned_bands"][0],
                          s["rejection_reasons"]["band_count_mismatch"]), (["tiny_top_header_smudge"], 3, (10, 30, 310, 70), 1))


class TestTwoStageCurriculumScheduleAndSWA(unittest.TestCase):
    def test_stage1_zero_percent_and_stage2_twenty_percent_handwritten_sampling(self) -> None:
        for step in (0, 500, 4250, DEFAULT_STAGE1_STEPS - 1):
            c = get_curriculum_step_config(step)
            self.assertEqual((c["stage"], c["handwritten_prob"], c["printed_clean_prob"], c["domain_weights"]["bn_htrd"],
                              c["use_ema"], c["collect_swa"]), (1, 0.0, 1.0, 0.0, False, False))
            self.assertAlmostEqual(sum(c["domain_weights"].values()), 1.0, places=6)

        for step in (DEFAULT_STAGE1_STEPS, 9500, DEFAULT_TOTAL_STEPS - 1):
            c = get_curriculum_step_config(step)
            self.assertEqual((c["stage"], c["use_ema"]), (2, True))
            for a, b in ((c["handwritten_prob"], DEFAULT_STAGE2_HTRD_PROB), (c["printed_clean_prob"], 0.80),
                         (c["domain_weights"]["bn_htrd"], 0.20), (sum(c["domain_weights"].values()), 1.0)):
                self.assertAlmostEqual(a, b, places=6)

        rng = random.Random(20261207)
        self.assertEqual([sample_curriculum_domain(3000, rng) for _ in range(5000)].count("bn_htrd"), 0)
        s2 = [sample_curriculum_domain(9800, rng) for _ in range(10000)]
        hf = s2.count("bn_htrd") / len(s2)
        self.assertAlmostEqual(hf, 0.20, delta=0.015)
        self.assertAlmostEqual(1.0 - hf, 0.80, delta=0.015)

    def test_stage2_uses_lower_cosine_lr_and_plan_keeps_num_global_2(self) -> None:
        l1s, l1p, l1m, l1e = (get_curriculum_step_config(st)["lr"] for st in (0, 499, 4500, DEFAULT_STAGE1_STEPS - 1))
        l2s, l2p, l2m, l2e = (get_curriculum_step_config(st)["lr"] for st in (DEFAULT_STAGE1_STEPS, DEFAULT_STAGE1_STEPS + 99, DEFAULT_STAGE1_STEPS + 1300, DEFAULT_TOTAL_STEPS - 1))
        self.assertTrue(l1s < l1p and l1p > l1m > l1e and l2s < l2p < l1p and l2p > l2m > l2e)
        self.assertAlmostEqual(l1p, DEFAULT_STAGE1_LR, places=9)
        self.assertAlmostEqual(l2p, DEFAULT_STAGE2_LR, places=9)

        plan = build_read_v2_plan()
        self.assertEqual((plan["experiment_id"], plan["architecture"]["num_global_blocks"],
                          plan["architecture"]["with_sgm"], plan["architecture"]["sgm_stripped_at_export"],
                          plan["curriculum"]["total_steps"], plan["curriculum"]["stage1"]["num_steps"],
                          plan["curriculum"]["stage2"]["num_steps"]),
                         (EXPERIMENT_ID, DEFAULT_NUM_GLOBAL_BLOCKS, True, True, DEFAULT_TOTAL_STEPS, DEFAULT_STAGE1_STEPS, DEFAULT_STAGE2_STEPS))
        self.assertEqual(plan["architecture"]["num_global_blocks"], 2)

    def test_swa_tail_selection_respects_printed_regression_guard(self) -> None:
        history = [
            {"step": st, "composite_cer": cc, "val_printed_cer": pc}
            for st, cc, pc in ((8750, 4.10, 2.02), (9250, 3.80, 2.90), (9500, float("nan"), 2.05),
                               (9750, 4.25, 2.10), (10000, 4.15, 2.08), (10500, 4.20, 2.12), (11000, 4.30, 2.06))
        ]
        chosen = select_read_v2_swa_candidates(history, stage1_steps=DEFAULT_STAGE1_STEPS, total_steps=DEFAULT_TOTAL_STEPS, top_k=3, best_stage1_printed_cer=2.05)
        self.assertEqual([c["step"] for c in chosen], [10000, 10500, 9750])


class TestReadV2GatesAndKarpathyDecision(unittest.TestCase):
    def _passing_report(self) -> dict:
        return {
            "family": "read_v1", "gpu": "Tesla T4", "elapsed_s": 1820.0,
            "onnx_export": {"ok": True, "det_bytes": 1_505_779, "rec_bytes": 4_688_971, "total_mb": 6.19, "conv_integer_nodes": 0, "sgm_nodes": 0},
            "cpu_1t_page_10lines_total_ms": 141.82, "delta_cer_int8_vs_fp32_printed": 0.03,
            "benchmarks_int8": {"ui_screenshots": {"n": 300, "cer_pct": 1.40}, "printed_multifont": {"n": 300, "cer_pct": 2.05},
                                "bengali_ocr_synthetic_test": {"n": 400, "cer_pct": 3.50}, "bn_htrd_handwritten": {"n": 300, "cer_pct": 49.20}},
            "tesseract_ben_baseline": {"printed_multifont": {"n": 150, "cer_pct": 13.45}, "bn_htrd_handwritten": {"n": 150, "cer_pct": 73.15}},
        }

    def test_gate_evaluator_passes_valid_report_and_catches_every_violation(self) -> None:
        ok = evaluate_read_v2_gates(self._passing_report(), strict=True)
        self.assertEqual((ok["passed"], ok["failures"], ok["targets"]["total_mb_le_6_5"], ok["targets"]["page_10lines_le_150ms"]), (True, [], True, True))

        r = self._passing_report(); r["onnx_export"]["total_mb"] = 6.80
        self.assertTrue(evaluate_read_v2_gates(r)["passed"])
        for mut, fail_key in (
            (("onnx_export", "total_mb", 6.81), "total_mb_le_6_8"),
            (("onnx_export", "conv_integer_nodes", 1), "zero_conv_integer"),
            (("onnx_export", "sgm_nodes", 3), "zero_sgm_nodes"),
            (("benchmarks_int8", "printed_multifont", DEFAULT_FRONTIER_PRINTED_CER_PCT), "printed_int8_cer_beats_frontier"),
        ):
            rep = self._passing_report()
            if mut[0] == "benchmarks_int8":
                rep["benchmarks_int8"]["printed_multifont"]["cer_pct"] = mut[2]
            else:
                rep[mut[0]][mut[1]] = mut[2]
            res = evaluate_read_v2_gates(rep)
            self.assertFalse(res["passed"])
            self.assertIn(fail_key, res["failures"])

        rep_bad = self._passing_report()
        rep_bad["onnx_export"]["rec_bytes"] = 30_000_000
        rep_bad["benchmarks_int8"]["bn_htrd_handwritten"]["cer_pct"] = 74.0
        res_bad = evaluate_read_v2_gates(rep_bad)
        self.assertFalse(res_bad["passed"])
        self.assertTrue("rec_bytes_under_30mb" in res_bad["failures"] and "handwritten_beats_tesseract" in res_bad["failures"])
        with self.assertRaises(ValueError):
            evaluate_read_v2_gates(rep_bad, strict=True)

    def test_karpathy_decision_against_committed_results_tsv(self) -> None:
        tsv = REPO_ROOT / "autoresearch" / "results.tsv"
        cur = best_by_track(load_results(tsv))["read"]

        improved = copy.deepcopy(self._passing_report())
        improved["benchmarks_int8"]["printed_multifont"]["cer_pct"] = round(max(0.10, cur.primary_val - 0.30), 2)
        keep = decide_read_v2_experiment(improved, tsv_path=tsv)
        self.assertEqual((keep["frontier_exp_id"], keep["status"]), (cur.exp_id, "KEEP"))
        self.assertAlmostEqual(keep["frontier_printed_cer_pct"], cur.primary_val, places=2)
        self.assertLess(keep["delta_vs_frontier_pp"], 0.0)

        reg = copy.deepcopy(self._passing_report())
        reg["benchmarks_int8"]["printed_multifont"]["cer_pct"] = round(cur.primary_val + 0.50, 2)
        self.assertEqual(decide_read_v2_experiment(reg, tsv_path=tsv)["status"], "DISCARD")

        bad_exp = copy.deepcopy(improved)
        bad_exp["onnx_export"]["total_mb"], bad_exp["onnx_export"]["sgm_nodes"] = 7.01, 1
        self.assertEqual(decide_read_v2_experiment(bad_exp, tsv_path=tsv)["status"], "DISCARD")


class TestReadV2SyntaxAndDryRunCLI(unittest.TestCase):
    def test_py_compile_autoresearch_read_v2(self) -> None:
        target = REPO_ROOT / "scripts" / "autoresearch_read_v2.py"
        self.assertTrue(target.is_file())
        with tempfile.TemporaryDirectory() as td:
            py_compile.compile(str(target), cfile=str(Path(td) / "autoresearch_read_v2.pyc"), doraise=True)

    def test_dry_run_cli_exits_zero_without_gpu_or_network(self) -> None:
        proc = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "autoresearch_read_v2.py"), "--dry-run"],
                              cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        p = json.loads(proc.stdout)
        self.assertEqual((p["mode"], p["experiment_id"], p["htrd_filter_self_check"]["kept_source_ids"],
                          p["htrd_filter_self_check"]["summary"]["rejected_pages"],
                          p["curriculum_self_check"]["stage1_start_htrd_prob"],
                          p["curriculum_self_check"]["stage2_start_htrd_prob"],
                          p["curriculum_self_check"]["stage1_empirical_htrd_rate"],
                          p["gates_self_check"]["pass_case_passed"], p["gates_self_check"]["pass_case_status"],
                          p["gates_self_check"]["regress_case_passed"], p["gates_self_check"]["regress_case_status"]),
                         ("dry_run", EXPERIMENT_ID, ["htrd_clean_exact"], 2, 0.0, 0.20, 0.0, True, "KEEP", False, "DISCARD"))
        self.assertAlmostEqual(p["curriculum_self_check"]["stage2_empirical_htrd_rate"], 0.20, delta=0.025)


if __name__ == "__main__":
    unittest.main()
