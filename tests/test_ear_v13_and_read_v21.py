"""Pure-Python unit tests for CompactBigramLM shallow fusion, EXP-EAR-005 (Ear v1.3), EXP-READ-004 (Read v2.1), and clean-room provenance."""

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

from scripts.autoresearch_ear_v13 import (  # noqa: E402
    DEFAULT_SYNTH_REPLAY_RATIO, EXPERIMENT_ID as EAR_EXP_ID, VERIFIED_PUBLIC_CORPORA as EAR_CORPORA,
    build_clean_room_ear_lm, compute_adaptive_time_mask_params, compute_ctc_confidence_histogram,
    compute_replay_mix_count, decide_ear_v13_experiment, evaluate_ear_v13_gates,
    sanitize_json_value as ear_sanitize_json, synthesize_voice_v2_replay_items, verify_ear_v13_provenance,
)
from scripts.autoresearch_ledger import best_by_track, load_results  # noqa: E402
from scripts.autoresearch_read_v21 import (  # noqa: E402
    DEFAULT_FRONTIER_PRINTED_CER_PCT as READ_FRONTIER_CER, DEFAULT_NUM_GLOBAL_BLOCKS, DEFAULT_STAGE1_STEPS,
    DEFAULT_STAGE2_HTRD_PROB, DEFAULT_STAGE2_STEPS, DEFAULT_STAGE2_WARMUP, DEFAULT_STAGE3_WARMUP, DEFAULT_SWA_TOP_K,
    DEFAULT_TARGET_HTRD_CER_PCT, DEFAULT_TOTAL_STEPS, EXPERIMENT_ID as READ_EXP_ID, apply_wild_document_aug,
    build_read_v21_plan, build_wild_camera_printed_split, decide_read_v21_experiment, evaluate_read_v21_gates,
    get_curriculum_v21_step_config, load_verified_tesseract_fallback, sample_curriculum_v21_domain,
    select_read_v21_swa_candidates, verify_read_v21_provenance,
)
from shobdo_ear.frontend import ctc_prefix_beam_decode  # noqa: E402
from shobdo_ear.lm_rescore import CompactBigramLM, ctc_prefix_beam_with_lm, rescore_ctc_beam_hypotheses, tokenize_lm_text  # noqa: E402
from tests._helpers import probs_to_logp  # noqa: E402


class TestCompactBigramLMAndShallowFusion(unittest.TestCase):
    def _sample_corpus(self) -> list[str]:
        return [
            "আমি আজ অফিসে যাব এবং meeting শেষ করব", "আজ অফিসে নতুন project এর deadline আছে",
            "বিজ্ঞান ও প্রযুক্তির উন্নতি হচ্ছে", "বিজ্ঞান ও প্রযুক্তির গবেষণায় শিক্ষার্থীরা এগিয়ে",
            "অনুগ্রহ করে PDF report WhatsApp এ পাঠিয়ে দিন", "বাংলা ভাষা আমাদের গর্ব এবং ঐতিহ্য",
        ] * 5

    def test_fit_save_load_score_and_compact_json_budget(self) -> None:
        lm = CompactBigramLM.from_texts(self._sample_corpus(), min_bigram_count=1)
        self.assertTrue(lm.vocab_size > 15 and lm.bigram_count > 15 and lm.unk_logp < 0.0)
        toks = tokenize_lm_text("Office PDF ড\u09bcি")
        self.assertTrue("office" in toks and "\u09dc\u09bf" in toks)
        self.assertGreater(lm.score("আজ অফিসে যাব"), lm.score("আজ আকাশে খাব"))
        self.assertGreater(lm.score("বিজ্ঞান ও প্রযুক্তির"), lm.score("বিগ্যান ও প্রযোক্তির"))
        self.assertGreater(lm.word_log_prob("meeting", prev="এবং"), lm.word_log_prob("unseenword", prev="এবং"))

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "shobdo-ear-lm.json"
            self.assertLess(lm.save(p), 300_000)
            loaded = CompactBigramLM.load(p)
            self.assertEqual((loaded.vocab_size, loaded.bigram_count), (lm.vocab_size, lm.bigram_count))
            self.assertAlmostEqual(loaded.score("আজ অফিসে যাব"), lm.score("আজ অফিসে যাব"), places=6)

        pruned = CompactBigramLM.from_texts([f"শব্দ{i} বাংলা{i + 1} tech{i % 97} deploy{i % 53}" for i in range(600)],
                                            max_unigrams=2000, max_bigrams=3000, max_json_bytes=4096)
        self.assertTrue(0 < pruned.vocab_size and len(pruned.to_json_bytes()) <= 4096)

    def test_rescore_ctc_beam_hypotheses_breaks_homophone_and_conjunct_ties(self) -> None:
        lm = CompactBigramLM.from_texts(self._sample_corpus())
        ranked = rescore_ctc_beam_hypotheses(
            [("বিগ্যান ও প্রযুক্তির", -1.10), ("বিজ্ঞান ও প্রযুক্তির", -1.20), ("বিগ্যান ও প্রযুক্তির", -4.50)],
            lm, lm_weight=0.25, word_bonus=0.15,
        )
        self.assertEqual((len(ranked), ranked[0]["text"], ranked[0]["word_count"]), (2, "বিজ্ঞান ও প্রযুক্তির", 3))
        self.assertGreater(ranked[0]["score"], ranked[1]["score"])

    def test_ctc_prefix_beam_with_lm_parity_and_shallow_fusion_lift(self) -> None:
        lm = CompactBigramLM.from_texts(self._sample_corpus())
        pieces_n = ["<blank>", "\u2581বা", "ড\u09bcি", "\u2581যাব"]
        lp_n = probs_to_logp([[0.999, 0.0003, 0.0004, 0.0003], [0.04, 0.92, 0.02, 0.02],
                              [0.998, 0.0007, 0.0007, 0.0006], [0.04, 0.02, 0.92, 0.02], [0.04, 0.02, 0.02, 0.92]])
        self.assertEqual(ctc_prefix_beam_with_lm(lp_n, pieces_n, blank_id=0, beam_size=8, lm=None),
                         ctc_prefix_beam_decode(lp_n, pieces_n, beam_size=8, blank_id=0))
        self.assertEqual((ctc_prefix_beam_with_lm([], pieces_n, lm=lm), ctc_prefix_beam_with_lm(lp_n, pieces_n, beam_size=0, lm=lm)), ("", ""))

        pieces_h = ["<blank>", "\u2581বিজ্ঞান", "\u2581বিগ্যান", "\u2581ও", "\u2581প্রযুক্তির"]
        lp_h = probs_to_logp([[0.02, 0.46, 0.50, 0.01, 0.01], [0.997, 0.0008, 0.0008, 0.0007, 0.0007],
                              [0.02, 0.01, 0.01, 0.94, 0.02], [0.02, 0.01, 0.01, 0.02, 0.94]])
        self.assertEqual(ctc_prefix_beam_with_lm(lp_h, pieces_h, beam_size=8, lm=None), "বিগ্যান ও প্রযুক্তির")
        self.assertEqual(ctc_prefix_beam_with_lm(lp_h, pieces_h, beam_size=8, lm=lm, lm_weight=0.30), "বিজ্ঞান ও প্রযুক্তির")
        nbest = ctc_prefix_beam_with_lm(lp_h, pieces_h, beam_size=8, lm=lm, lm_weight=0.30, return_nbest=True)
        self.assertTrue(isinstance(nbest, list) and nbest[0]["text"] == "বিজ্ঞান ও প্রযুক্তির")


class TestEarV13AutoResearch(unittest.TestCase):
    def test_provenance_lm_deleaking_specaug_v2_replay_and_histogram(self) -> None:
        prov = verify_ear_v13_provenance()
        self.assertEqual((prov["ok"], tuple(prov["verified_corpora"])), (True, EAR_CORPORA))

        lm, stats = build_clean_room_ear_lm(
            ["আমি আজ অফিসে যাব", "নতুন project deploy করব", "গোপন টেস্ট বাক্য বাদ যাবে"], ["গোপন টেস্ট বাক্য বাদ যাবে"])
        self.assertEqual((stats["leakage_violations"], stats["clean_sentences"]), (0, 2))
        self.assertTrue(stats["scrub"]["exact_dropped"] >= 1 and stats["json_bytes"] < 300_000 and lm.vocab_size > 0)

        m_s, w_s = compute_adaptive_time_mask_params(100)
        m_l, w_l = compute_adaptive_time_mask_params(500)
        self.assertTrue(m_s < m_l and w_s < w_l)

        self.assertEqual(compute_replay_mix_count(920, DEFAULT_SYNTH_REPLAY_RATIO), 80)
        rep_items, rep_info = synthesize_voice_v2_replay_items(Path("/nonexistent/shobdo-voice-v2-lite-int8.onnx"), [])
        self.assertEqual((rep_items, rep_info["enabled"]), ([], False))

        lp_seq = probs_to_logp([[0.05, 0.90, 0.05], [0.95, 0.03, 0.02], [0.05, 0.05, 0.90]])
        hist = compute_ctc_confidence_histogram([lp_seq, lp_seq], utterance_accuracies=[0.92, 0.85])
        self.assertEqual((hist["num_utterances"], len(hist["bins"])), (2, 10))
        self.assertTrue(0.0 <= hist["ece"] <= 1.0)
        self.assertIn('"nan": null', json.dumps(ear_sanitize_json({"nan": float("nan"), "inf": float("inf"), "ok": 1.5}), allow_nan=False))

    def test_gates_karpathy_decision_py_compile_and_dry_run_cli(self) -> None:
        tsv = REPO_ROOT / "autoresearch" / "results.tsv"
        cur_ear = best_by_track(load_results(tsv))["ear"]
        report = {
            "family": "ear_v1", "gpu": "Tesla T4", "elapsed_s": 5100.0, "leakage_violations": 0,
            "streaming_parity_max_err": 2.1e-5, "cpu_1t_rtf": 0.026, "lm_summary": {"json_bytes": 145_000, "json_kb": 141.6},
            "onnx_export": {"ok": True, "size_bytes": 23_305_558, "size_mb": 23.31, "conv_integer_nodes": 0},
            "benchmarks_streaming_int8": {"subakko_bd_test": {"n": 200, "cer_pct": cur_ear.primary_val - 0.5}},
            "benchmarks_streaming_int8_beam8": {"subakko_bd_test": {"n": 200, "cer_pct": cur_ear.primary_val - 1.0}},
            "benchmarks_streaming_int8_beam8_lm": {"subakko_bd_test": {"n": 200, "cer_pct": cur_ear.primary_val - 1.8}},
        }
        keep = decide_ear_v13_experiment(report, tsv_path=tsv)
        self.assertEqual((keep["gates"]["passed"], keep["status"], keep["primary_decoder"]), (True, "KEEP", "beam8_lm"))

        bad = copy.deepcopy(report)
        bad["onnx_export"]["size_bytes"], bad["onnx_export"]["conv_integer_nodes"], bad["streaming_parity_max_err"] = 25_500_000, 1, 2e-3
        g_bad = evaluate_ear_v13_gates(bad)
        self.assertFalse(g_bad["passed"])
        for f in ("size_under_25mb", "zero_conv_integer", "streaming_parity_le_1e3"):
            self.assertIn(f, g_bad["failures"])
        self.assertEqual(decide_ear_v13_experiment(bad, tsv_path=tsv)["status"], "DISCARD")

        with tempfile.TemporaryDirectory() as td:
            for src in (REPO_ROOT / "shobdo_ear" / "lm_rescore.py", REPO_ROOT / "scripts" / "autoresearch_ear_v13.py"):
                py_compile.compile(str(src), cfile=str(Path(td) / (src.stem + ".pyc")), doraise=True)

        proc = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "autoresearch_ear_v13.py"), "--dry-run"],
                              cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        p = json.loads(proc.stdout)
        self.assertEqual((p["mode"], p["experiment_id"], p["lm_self_check"]["leakage_violations"], p["lm_self_check"]["fused_beam_hyp"],
                          p["gates_self_check"]["pass_case_status"], p["gates_self_check"]["fail_case_status"]),
                         ("dry_run", EAR_EXP_ID, 0, "আজ অফিসে", "KEEP", "DISCARD"))


class TestReadV21AutoResearch(unittest.TestCase):
    def _make_grid(self, w: int = 72, h: int = 24) -> list[list[tuple[int, int, int]]]:
        return [[(18, 20, 22) if (5 <= y <= 17 and (x % 8 < 3 or y == 6)) else (246, 244, 240) for x in range(w)] for y in range(h)]

    def test_wild_document_aug_and_deterministic_stress_split(self) -> None:
        self.assertTrue(verify_read_v21_provenance()["ok"])
        grid = self._make_grid()
        aug1, m1 = apply_wild_document_aug(grid, random.Random(42), severity="eval_stress", return_meta=True)
        aug2, m2 = apply_wild_document_aug(grid, random.Random(42), severity="eval_stress", return_meta=True)
        self.assertEqual((aug1, m1, len(aug1), len(aug1[0])), (aug2, m2, len(grid), len(grid[0])))
        for op in ("affine_skew_shear", "stroke_width_jitter", "uneven_illumination_shadow", "gaussian_defocus", "paper_grain"):
            self.assertIn(op, m1["ops"])
        self.assertTrue(all(0 <= r <= 255 and 0 <= g <= 255 and 0 <= b <= 255 for row in aug1 for r, g, b in row))
        self.assertGreater(sum(1 for y in range(len(grid)) for x in range(len(grid[0])) if aug1[y][x] != grid[y][x]), len(grid) * len(grid[0]) // 2)

        sa = build_wild_camera_printed_split([(grid, f"লাইন {i}") for i in range(6)], n=4, seed=20261208)
        sb = build_wild_camera_printed_split([(grid, f"লাইন {i}") for i in range(6)], n=4, seed=20261208)
        self.assertEqual((len(sa), sa), (4, sb))

    def test_three_stage_cosine_warm_restart_curriculum_and_swa_k5(self) -> None:
        s1_s, _ = get_curriculum_v21_step_config(0), get_curriculum_v21_step_config(DEFAULT_STAGE1_STEPS - 1)
        s1_e = get_curriculum_v21_step_config(DEFAULT_STAGE1_STEPS - 1)
        self.assertEqual((s1_s["stage"], s1_s["handwritten_prob"], s1_s["wild_camera_prob"]), (1, 0.0, 0.0))
        self.assertAlmostEqual(sum(s1_s["domain_weights"].values()), 1.0, places=6)

        s2_p = get_curriculum_v21_step_config(DEFAULT_STAGE1_STEPS + DEFAULT_STAGE2_WARMUP - 1)
        s2_e = get_curriculum_v21_step_config(DEFAULT_STAGE1_STEPS + DEFAULT_STAGE2_STEPS - 1)
        self.assertEqual((s2_p["stage"], s2_p["use_ema"], s2_p["collect_swa"]), (2, True, False))
        self.assertAlmostEqual(s2_p["handwritten_prob"], DEFAULT_STAGE2_HTRD_PROB, places=6)
        self.assertAlmostEqual(s2_p["printed_clean_prob"], 0.70, places=6)
        self.assertTrue(s2_p["wild_camera_prob"] > 0.0 and s2_p["lr"] > s1_e["lr"] and s2_p["lr"] > s2_e["lr"])

        s3_start = DEFAULT_STAGE1_STEPS + DEFAULT_STAGE2_STEPS
        s3_p, s3_e = get_curriculum_v21_step_config(s3_start + DEFAULT_STAGE3_WARMUP - 1), get_curriculum_v21_step_config(DEFAULT_TOTAL_STEPS - 1)
        self.assertEqual((s3_p["stage"], s3_e["collect_swa"]), (3, True))
        self.assertTrue(s2_e["lr"] < s3_p["lr"] < s2_p["lr"] and s3_p["lr"] > s3_e["lr"])

        rng = random.Random(20261208)
        draws = [sample_curriculum_v21_domain(DEFAULT_STAGE1_STEPS + 500, rng) for _ in range(5000)]
        self.assertAlmostEqual(draws.count("bn_htrd") / len(draws), 0.30, delta=0.02)
        self.assertGreater(draws.count("printed_wild"), 800)

        hist = [{"step": s3_start + off, "composite_cer": cc, "val_printed_cer": pc, "val_htrd_cer": hc} for off, cc, pc, hc in (
            (600, 4.90, 2.04, 18.8), (900, 4.10, 2.55, 17.5), (1200, 4.70, 2.02, 18.5), (1500, 4.60, 2.01, 18.2),
            (1800, 4.55, 1.99, 18.0), (2100, 4.50, 1.98, 17.9), (2400, 4.48, 1.97, 17.8))]
        chosen = select_read_v21_swa_candidates(hist, best_stage1_printed_cer=2.05, top_k=DEFAULT_SWA_TOP_K)
        self.assertEqual(len(chosen), 5)
        self.assertNotIn(s3_start + 900, [c["step"] for c in chosen])
        plan = build_read_v21_plan()
        self.assertEqual((plan["architecture"]["num_global_blocks"], plan["curriculum"]["stage3"]["swa_top_k"]), (DEFAULT_NUM_GLOBAL_BLOCKS, 5))

    def test_gates_karpathy_tesseract_fallback_py_compile_and_dry_run_cli(self) -> None:
        tsv = REPO_ROOT / "autoresearch" / "results.tsv"
        self.assertLessEqual(best_by_track(load_results(tsv))["read"].primary_val, READ_FRONTIER_CER)
        tess_fb, note = load_verified_tesseract_fallback()
        self.assertTrue("printed_multifont" in tess_fb and "read_v1.json" in note)

        report = {
            "family": "read_v1", "gpu": "Tesla T4", "elapsed_s": 2500.0,
            "onnx_export": {"ok": True, "det_bytes": 1_505_779, "rec_bytes": 4_688_970, "total_mb": 6.19, "conv_integer_nodes": 0, "sgm_nodes": 0},
            "cpu_1t_page_10lines_total_ms": 146.0, "delta_cer_int8_vs_fp32_printed": 0.01,
            "benchmarks_int8": {"ui_screenshots": {"n": 300, "cer_pct": 1.45}, "printed_multifont": {"n": 300, "cer_pct": 1.78},
                                "bengali_ocr_synthetic_test": {"n": 400, "cer_pct": 3.20}, "bn_htrd_handwritten": {"n": 221, "cer_pct": 17.50},
                                "wild_camera_printed": {"n": 200, "cer_pct": 4.20}},
            "tesseract_ben_baseline": {"printed_multifont": {"n": 150, "cer_pct": 13.45},
                                       "bn_htrd_handwritten": {"n": 150, "cer_pct": 73.15}, "wild_camera_printed": {"n": 200, "cer_pct": 36.50}},
        }
        dec = decide_read_v21_experiment(report, tsv_path=tsv)
        self.assertEqual((dec["status"], dec["gates"]["targets"]["htrd_cer_under_19_27"], dec["gates"]["targets"]["wild_camera_evaluated_n200"]),
                         ("KEEP", True, True))
        self.assertLess(report["benchmarks_int8"]["bn_htrd_handwritten"]["cer_pct"], DEFAULT_TARGET_HTRD_CER_PCT)

        bad = copy.deepcopy(report)
        bad["onnx_export"]["sgm_nodes"] = 1
        bad["benchmarks_int8"]["printed_multifont"]["cer_pct"] = 2.14
        g_bad = evaluate_read_v21_gates(bad)
        self.assertFalse(g_bad["passed"])
        self.assertTrue("zero_sgm_nodes" in g_bad["failures"] and "printed_int8_cer_beats_frontier" in g_bad["failures"])
        self.assertEqual(decide_read_v21_experiment(bad, tsv_path=tsv)["status"], "DISCARD")

        with tempfile.TemporaryDirectory() as td:
            src = REPO_ROOT / "scripts" / "autoresearch_read_v21.py"
            py_compile.compile(str(src), cfile=str(Path(td) / "autoresearch_read_v21.pyc"), doraise=True)

        proc = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "autoresearch_read_v21.py"), "--dry-run"],
                              cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        p = json.loads(proc.stdout)
        self.assertEqual((p["mode"], p["experiment_id"], len(p["curriculum_self_check"]["swa_k5_selected_steps"]),
                          p["gates_self_check"]["pass_case_status"], p["gates_self_check"]["regress_case_status"]),
                         ("dry_run", READ_EXP_ID, 5, "KEEP", "DISCARD"))


class TestCleanRoomProvenanceGate(unittest.TestCase):
    def test_verify_provenance_zero_violations(self) -> None:
        from scripts.verify_provenance import verify_registry_and_ast

        self.assertEqual(verify_registry_and_ast(REPO_ROOT)["violations"], [])


if __name__ == "__main__":
    unittest.main()
