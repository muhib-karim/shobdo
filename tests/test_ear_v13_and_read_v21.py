"""Pure-Python unit tests for CompactBigramLM shallow fusion, EXP-EAR-005 (Ear v1.3), EXP-READ-004 (Read v2.1), and clean-room provenance."""

from __future__ import annotations

import copy
import json
import math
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

from scripts.autoresearch_ear_v13 import (
    DEFAULT_SYNTH_REPLAY_RATIO,
    EXPERIMENT_ID as EAR_EXP_ID,
    VERIFIED_PUBLIC_CORPORA as EAR_CORPORA,
    build_clean_room_ear_lm,
    compute_adaptive_time_mask_params,
    compute_ctc_confidence_histogram,
    compute_replay_mix_count,
    decide_ear_v13_experiment,
    evaluate_ear_v13_gates,
    sanitize_json_value as ear_sanitize_json,
    synthesize_voice_v2_replay_items,
    verify_ear_v13_provenance,
)
from scripts.autoresearch_ledger import best_by_track, load_results
from scripts.autoresearch_read_v21 import (
    DEFAULT_FRONTIER_PRINTED_CER_PCT as READ_FRONTIER_CER,
    DEFAULT_NUM_GLOBAL_BLOCKS,
    DEFAULT_STAGE1_STEPS,
    DEFAULT_STAGE2_HTRD_PROB,
    DEFAULT_STAGE2_STEPS,
    DEFAULT_STAGE2_WARMUP,
    DEFAULT_STAGE3_STEPS,
    DEFAULT_STAGE3_WARMUP,
    DEFAULT_SWA_TOP_K,
    DEFAULT_TARGET_HTRD_CER_PCT,
    DEFAULT_TOTAL_STEPS,
    EXPERIMENT_ID as READ_EXP_ID,
    apply_wild_document_aug,
    build_read_v21_plan,
    build_wild_camera_printed_split,
    decide_read_v21_experiment,
    evaluate_read_v21_gates,
    get_curriculum_v21_step_config,
    load_verified_tesseract_fallback,
    sample_curriculum_v21_domain,
    select_read_v21_swa_candidates,
    verify_read_v21_provenance,
)
from shobdo_ear.frontend import ctc_prefix_beam_decode
from shobdo_ear.lm_rescore import (
    CompactBigramLM,
    ctc_prefix_beam_with_lm,
    rescore_ctc_beam_hypotheses,
    tokenize_lm_text,
)


def _probs_to_log_probs(rows: list[list[float]]) -> list[list[float]]:
    return [[math.log(max(p, 1e-12)) for p in row] for row in rows]


class TestCompactBigramLMAndShallowFusion(unittest.TestCase):
    def _sample_corpus(self) -> list[str]:
        return [
            "আমি আজ অফিসে যাব এবং meeting শেষ করব",
            "আজ অফিসে নতুন project এর deadline আছে",
            "বিজ্ঞান ও প্রযুক্তির উন্নতি হচ্ছে",
            "বিজ্ঞান ও প্রযুক্তির গবেষণায় শিক্ষার্থীরা এগিয়ে",
            "অনুগ্রহ করে PDF report WhatsApp এ পাঠিয়ে দিন",
            "বাংলা ভাষা আমাদের গর্ব এবং ঐতিহ্য",
        ] * 5

    def test_fit_save_load_score_and_compact_json_budget(self) -> None:
        lm = CompactBigramLM.from_texts(self._sample_corpus(), min_bigram_count=1)
        self.assertGreater(lm.vocab_size, 15)
        self.assertGreater(lm.bigram_count, 15)
        self.assertIn("office", tokenize_lm_text("Office PDF ড\u09bcি"))
        self.assertIn("\u09dc\u09bf", tokenize_lm_text("Office PDF ড\u09bcি"))

        # Observed Bengali + Banglish bigrams must outscore implausible combinations / OOV
        self.assertGreater(lm.score("আজ অফিসে যাব"), lm.score("আজ আকাশে খাব"))
        self.assertGreater(lm.score("বিজ্ঞান ও প্রযুক্তির"), lm.score("বিগ্যান ও প্রযোক্তির"))
        self.assertGreater(lm.word_log_prob("meeting", prev="এবং"), lm.word_log_prob("unseenword", prev="এবং"))
        self.assertLess(lm.unk_logp, 0.0)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "shobdo-ear-lm.json"
            nbytes = lm.save(p)
            self.assertLess(nbytes, 300_000)
            loaded = CompactBigramLM.load(p)
            self.assertEqual(loaded.vocab_size, lm.vocab_size)
            self.assertEqual(loaded.bigram_count, lm.bigram_count)
            self.assertAlmostEqual(loaded.score("আজ অফিসে যাব"), lm.score("আজ অফিসে যাব"), places=6)

        # Verify automatic pruning enforces tight byte caps cleanly
        big_texts = [f"শব্দ{i} বাংলা{i + 1} tech{i % 97} deploy{i % 53}" for i in range(600)]
        pruned = CompactBigramLM.from_texts(big_texts, max_unigrams=2000, max_bigrams=3000, max_json_bytes=4096)
        self.assertLessEqual(len(pruned.to_json_bytes()), 4096)
        self.assertGreater(pruned.vocab_size, 0)

    def test_rescore_ctc_beam_hypotheses_breaks_homophone_and_conjunct_ties(self) -> None:
        lm = CompactBigramLM.from_texts(self._sample_corpus())
        # Acoustic slightly prefers corrupted conjunct "বিগ্যান", LM decisively rescues "বিজ্ঞান"
        hyps = [
            ("বিগ্যান ও প্রযুক্তির", -1.10),
            ("বিজ্ঞান ও প্রযুক্তির", -1.20),
            ("বিগ্যান ও প্রযুক্তির", -4.50),  # duplicate merges cleanly
        ]
        ranked = rescore_ctc_beam_hypotheses(hyps, lm, lm_weight=0.25, word_bonus=0.15)
        self.assertEqual(len(ranked), 2)
        self.assertEqual(ranked[0]["text"], "বিজ্ঞান ও প্রযুক্তির")
        self.assertGreater(ranked[0]["score"], ranked[1]["score"])
        self.assertEqual(ranked[0]["word_count"], 3)

    def test_ctc_prefix_beam_with_lm_parity_and_shallow_fusion_lift(self) -> None:
        lm = CompactBigramLM.from_texts(self._sample_corpus())

        # 1. With lm=None, must match ctc_prefix_beam_decode exactly (including blank-skip & nukta NFC)
        pieces_nukta = ["<blank>", "\u2581বা", "ড\u09bcি", "\u2581যাব"]
        lp_nukta = _probs_to_log_probs([
            [0.999, 0.0003, 0.0004, 0.0003],
            [0.04, 0.92, 0.02, 0.02],
            [0.998, 0.0007, 0.0007, 0.0006],
            [0.04, 0.02, 0.92, 0.02],
            [0.04, 0.02, 0.02, 0.92],
        ])
        self.assertEqual(
            ctc_prefix_beam_with_lm(lp_nukta, pieces_nukta, blank_id=0, beam_size=8, lm=None),
            ctc_prefix_beam_decode(lp_nukta, pieces_nukta, beam_size=8, blank_id=0),
        )
        self.assertEqual(ctc_prefix_beam_with_lm([], pieces_nukta, lm=lm), "")
        self.assertEqual(ctc_prefix_beam_with_lm(lp_nukta, pieces_nukta, beam_size=0, lm=lm), "")

        # 2. Homophone/conjunct tie: acoustic slightly favors "বিগ্যান" (0.52 vs 0.46), LM rescues "বিজ্ঞান"
        pieces_hom = ["<blank>", "\u2581বিজ্ঞান", "\u2581বিগ্যান", "\u2581ও", "\u2581প্রযুক্তির"]
        lp_hom = _probs_to_log_probs([
            [0.02, 0.46, 0.50, 0.01, 0.01],
            [0.997, 0.0008, 0.0008, 0.0007, 0.0007],
            [0.02, 0.01, 0.01, 0.94, 0.02],
            [0.02, 0.01, 0.01, 0.02, 0.94],
        ])
        self.assertEqual(ctc_prefix_beam_with_lm(lp_hom, pieces_hom, beam_size=8, lm=None), "বিগ্যান ও প্রযুক্তির")
        self.assertEqual(
            ctc_prefix_beam_with_lm(lp_hom, pieces_hom, beam_size=8, lm=lm, lm_weight=0.30),
            "বিজ্ঞান ও প্রযুক্তির",
        )
        nbest = ctc_prefix_beam_with_lm(lp_hom, pieces_hom, beam_size=8, lm=lm, lm_weight=0.30, return_nbest=True)
        self.assertIsInstance(nbest, list)
        self.assertEqual(nbest[0]["text"], "বিজ্ঞান ও প্রযুক্তির")


class TestEarV13AutoResearch(unittest.TestCase):
    def test_provenance_lm_deleaking_specaug_v2_replay_and_histogram(self) -> None:
        prov = verify_ear_v13_provenance()
        self.assertTrue(prov["ok"])
        self.assertEqual(tuple(prov["verified_corpora"]), EAR_CORPORA)

        lm, stats = build_clean_room_ear_lm(
            ["আমি আজ অফিসে যাব", "নতুন project deploy করব", "গোপন টেস্ট বাক্য বাদ যাবে"],
            ["গোপন টেস্ট বাক্য বাদ যাবে"],
        )
        self.assertEqual(stats["leakage_violations"], 0)
        self.assertEqual(stats["clean_sentences"], 2)
        self.assertGreaterEqual(stats["scrub"]["exact_dropped"], 1)
        self.assertLess(stats["json_bytes"], 300_000)
        self.assertGreater(lm.vocab_size, 0)

        # SpecAugment v2 adaptive masks scale with utterance length
        m_short, w_short = compute_adaptive_time_mask_params(100)
        m_long, w_long = compute_adaptive_time_mask_params(500)
        self.assertLess(m_short, m_long)
        self.assertLess(w_short, w_long)

        # 8% replay mix calculation + graceful skip when ONNX path absent
        self.assertEqual(compute_replay_mix_count(920, DEFAULT_SYNTH_REPLAY_RATIO), 80)
        rep_items, rep_info = synthesize_voice_v2_replay_items(Path("/nonexistent/shobdo-voice-v2-lite-int8.onnx"), [])
        self.assertEqual(rep_items, [])
        self.assertFalse(rep_info["enabled"])

        # Calibrated CTC confidence histogram + strict JSON sanitization
        lp_seq = _probs_to_log_probs([[0.05, 0.90, 0.05], [0.95, 0.03, 0.02], [0.05, 0.05, 0.90]])
        hist = compute_ctc_confidence_histogram([lp_seq, lp_seq], utterance_accuracies=[0.92, 0.85])
        self.assertEqual(hist["num_utterances"], 2)
        self.assertEqual(len(hist["bins"]), 10)
        self.assertTrue(0.0 <= hist["ece"] <= 1.0)
        clean_json = json.dumps(ear_sanitize_json({"nan": float("nan"), "inf": float("inf"), "ok": 1.5}), allow_nan=False)
        self.assertIn('"nan": null', clean_json)

    def test_gates_karpathy_decision_py_compile_and_dry_run_cli(self) -> None:
        tsv = REPO_ROOT / "autoresearch" / "results.tsv"
        cur_ear = best_by_track(load_results(tsv))["ear"]

        report = {
            "family": "ear_v1",
            "gpu": "Tesla T4",
            "elapsed_s": 5100.0,
            "leakage_violations": 0,
            "streaming_parity_max_err": 2.1e-5,
            "cpu_1t_rtf": 0.026,
            "lm_summary": {"json_bytes": 145_000, "json_kb": 141.6},
            "onnx_export": {"ok": True, "size_bytes": 23_305_558, "size_mb": 23.31, "conv_integer_nodes": 0},
            "benchmarks_streaming_int8": {"subakko_bd_test": {"n": 200, "cer_pct": cur_ear.primary_val - 0.5}},
            "benchmarks_streaming_int8_beam8": {"subakko_bd_test": {"n": 200, "cer_pct": cur_ear.primary_val - 1.0}},
            "benchmarks_streaming_int8_beam8_lm": {"subakko_bd_test": {"n": 200, "cer_pct": cur_ear.primary_val - 1.8}},
        }
        keep = decide_ear_v13_experiment(report, tsv_path=tsv)
        self.assertTrue(keep["gates"]["passed"])
        self.assertEqual(keep["status"], "KEEP")
        self.assertEqual(keep["primary_decoder"], "beam8_lm")

        # Violations: >25 MB, ConvInteger > 0, parity > 1e-3
        bad = copy.deepcopy(report)
        bad["onnx_export"]["size_bytes"] = 25_500_000
        bad["onnx_export"]["conv_integer_nodes"] = 1
        bad["streaming_parity_max_err"] = 2e-3
        gate_bad = evaluate_ear_v13_gates(bad)
        self.assertFalse(gate_bad["passed"])
        self.assertIn("size_under_25mb", gate_bad["failures"])
        self.assertIn("zero_conv_integer", gate_bad["failures"])
        self.assertIn("streaming_parity_le_1e3", gate_bad["failures"])
        self.assertEqual(decide_ear_v13_experiment(bad, tsv_path=tsv)["status"], "DISCARD")

        # py_compile + --dry-run CLI
        with tempfile.TemporaryDirectory() as td:
            for src in (REPO_ROOT / "shobdo_ear" / "lm_rescore.py", REPO_ROOT / "scripts" / "autoresearch_ear_v13.py"):
                py_compile.compile(str(src), cfile=str(Path(td) / (src.stem + ".pyc")), doraise=True)

        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "autoresearch_ear_v13.py"), "--dry-run"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"EAR v1.3 --dry-run failed:\n{proc.stdout}\n{proc.stderr}")
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["mode"], "dry_run")
        self.assertEqual(payload["experiment_id"], EAR_EXP_ID)
        self.assertEqual(payload["lm_self_check"]["leakage_violations"], 0)
        self.assertEqual(payload["lm_self_check"]["fused_beam_hyp"], "আজ অফিসে")
        self.assertEqual(payload["gates_self_check"]["pass_case_status"], "KEEP")
        self.assertEqual(payload["gates_self_check"]["fail_case_status"], "DISCARD")


class TestReadV21AutoResearch(unittest.TestCase):
    def _make_grid(self, w: int = 72, h: int = 24) -> list[list[tuple[int, int, int]]]:
        return [
            [(18, 20, 22) if (5 <= y <= 17 and (x % 8 < 3 or y == 6)) else (246, 244, 240) for x in range(w)]
            for y in range(h)
        ]

    def test_wild_document_aug_and_deterministic_stress_split(self) -> None:
        prov = verify_read_v21_provenance()
        self.assertTrue(prov["ok"])

        grid = self._make_grid()
        aug1, meta1 = apply_wild_document_aug(grid, random.Random(42), severity="eval_stress", return_meta=True)
        aug2, meta2 = apply_wild_document_aug(grid, random.Random(42), severity="eval_stress", return_meta=True)
        self.assertEqual(aug1, aug2)
        self.assertEqual(meta1, meta2)
        self.assertEqual(len(aug1), len(grid))
        self.assertEqual(len(aug1[0]), len(grid[0]))
        for op in ("affine_skew_shear", "stroke_width_jitter", "uneven_illumination_shadow", "gaussian_defocus", "paper_grain"):
            self.assertIn(op, meta1["ops"])
        for row in aug1:
            for r, g, b in row:
                self.assertTrue(0 <= r <= 255 and 0 <= g <= 255 and 0 <= b <= 255)
        changed = sum(1 for y in range(len(grid)) for x in range(len(grid[0])) if aug1[y][x] != grid[y][x])
        self.assertGreater(changed, len(grid) * len(grid[0]) // 2)

        split_a = build_wild_camera_printed_split([(grid, f"লাইন {i}") for i in range(6)], n=4, seed=20261208)
        split_b = build_wild_camera_printed_split([(grid, f"লাইন {i}") for i in range(6)], n=4, seed=20261208)
        self.assertEqual(len(split_a), 4)
        self.assertEqual(split_a, split_b)

    def test_three_stage_cosine_warm_restart_curriculum_and_swa_k5(self) -> None:
        # Stage 1: 0% htrd, 0% wild
        s1_start = get_curriculum_v21_step_config(0)
        s1_end = get_curriculum_v21_step_config(DEFAULT_STAGE1_STEPS - 1)
        self.assertEqual(s1_start["stage"], 1)
        self.assertEqual(s1_start["handwritten_prob"], 0.0)
        self.assertEqual(s1_start["wild_camera_prob"], 0.0)
        self.assertAlmostEqual(sum(s1_start["domain_weights"].values()), 1.0, places=6)

        # Stage 2: 70/30 printed+wild / BN-HTRd with cosine warm restart (peak > s1_end)
        s2_peak = get_curriculum_v21_step_config(DEFAULT_STAGE1_STEPS + DEFAULT_STAGE2_WARMUP - 1)
        s2_end = get_curriculum_v21_step_config(DEFAULT_STAGE1_STEPS + DEFAULT_STAGE2_STEPS - 1)
        self.assertEqual(s2_peak["stage"], 2)
        self.assertAlmostEqual(s2_peak["handwritten_prob"], DEFAULT_STAGE2_HTRD_PROB, places=6)
        self.assertAlmostEqual(s2_peak["printed_clean_prob"], 0.70, places=6)
        self.assertGreater(s2_peak["wild_camera_prob"], 0.0)
        self.assertGreater(s2_peak["lr"], s1_end["lr"])
        self.assertGreater(s2_peak["lr"], s2_end["lr"])
        self.assertTrue(s2_peak["use_ema"])
        self.assertFalse(s2_peak["collect_swa"])

        # Stage 3: low-LR warm restart (s2_end < s3_peak < s2_peak) + printed-guarded Tail SWA k=5
        s3_start_idx = DEFAULT_STAGE1_STEPS + DEFAULT_STAGE2_STEPS
        s3_peak = get_curriculum_v21_step_config(s3_start_idx + DEFAULT_STAGE3_WARMUP - 1)
        s3_end = get_curriculum_v21_step_config(DEFAULT_TOTAL_STEPS - 1)
        self.assertEqual(s3_peak["stage"], 3)
        self.assertGreater(s3_peak["lr"], s2_end["lr"])
        self.assertLess(s3_peak["lr"], s2_peak["lr"])
        self.assertGreater(s3_peak["lr"], s3_end["lr"])
        self.assertTrue(s3_end["collect_swa"])

        # Monte Carlo check on Stage 2 70/30 split
        rng = random.Random(20261208)
        draws_s2 = [sample_curriculum_v21_domain(DEFAULT_STAGE1_STEPS + 500, rng) for _ in range(5000)]
        self.assertAlmostEqual(draws_s2.count("bn_htrd") / len(draws_s2), 0.30, delta=0.02)
        self.assertGreater(draws_s2.count("printed_wild"), 800)

        # Printed-guarded Tail SWA k=5
        hist = [
            {"step": s3_start_idx + 600, "composite_cer": 4.90, "val_printed_cer": 2.04, "val_htrd_cer": 18.8},
            {"step": s3_start_idx + 900, "composite_cer": 4.10, "val_printed_cer": 2.55, "val_htrd_cer": 17.5},  # regressed!
            {"step": s3_start_idx + 1200, "composite_cer": 4.70, "val_printed_cer": 2.02, "val_htrd_cer": 18.5},
            {"step": s3_start_idx + 1500, "composite_cer": 4.60, "val_printed_cer": 2.01, "val_htrd_cer": 18.2},
            {"step": s3_start_idx + 1800, "composite_cer": 4.55, "val_printed_cer": 1.99, "val_htrd_cer": 18.0},
            {"step": s3_start_idx + 2100, "composite_cer": 4.50, "val_printed_cer": 1.98, "val_htrd_cer": 17.9},
            {"step": s3_start_idx + 2400, "composite_cer": 4.48, "val_printed_cer": 1.97, "val_htrd_cer": 17.8},
        ]
        chosen = select_read_v21_swa_candidates(hist, best_stage1_printed_cer=2.05, top_k=DEFAULT_SWA_TOP_K)
        self.assertEqual(len(chosen), 5)
        self.assertNotIn(s3_start_idx + 900, [c["step"] for c in chosen])

        plan = build_read_v21_plan()
        self.assertEqual(plan["architecture"]["num_global_blocks"], DEFAULT_NUM_GLOBAL_BLOCKS)
        self.assertEqual(plan["curriculum"]["stage3"]["swa_top_k"], 5)

    def test_gates_karpathy_tesseract_fallback_py_compile_and_dry_run_cli(self) -> None:
        tsv = REPO_ROOT / "autoresearch" / "results.tsv"
        cur_read = best_by_track(load_results(tsv))["read"]
        self.assertAlmostEqual(cur_read.primary_val, READ_FRONTIER_CER, places=2)

        tess_fb, note = load_verified_tesseract_fallback()
        self.assertIn("printed_multifont", tess_fb)
        self.assertIn("read_v1.json", note)

        report = {
            "family": "read_v1",
            "gpu": "Tesla T4",
            "elapsed_s": 2500.0,
            "onnx_export": {"ok": True, "det_bytes": 1_505_779, "rec_bytes": 4_688_970, "total_mb": 6.19, "conv_integer_nodes": 0, "sgm_nodes": 0},
            "cpu_1t_page_10lines_total_ms": 146.0,
            "delta_cer_int8_vs_fp32_printed": 0.01,
            "benchmarks_int8": {
                "ui_screenshots": {"n": 300, "cer_pct": 1.45},
                "printed_multifont": {"n": 300, "cer_pct": 1.89},
                "bengali_ocr_synthetic_test": {"n": 400, "cer_pct": 3.20},
                "bn_htrd_handwritten": {"n": 221, "cer_pct": 17.50},
                "wild_camera_printed": {"n": 200, "cer_pct": 4.20},
            },
            "tesseract_ben_baseline": {
                "printed_multifont": {"n": 150, "cer_pct": 13.45},
                "bn_htrd_handwritten": {"n": 150, "cer_pct": 73.15},
                "wild_camera_printed": {"n": 200, "cer_pct": 36.50},
            },
        }
        dec = decide_read_v21_experiment(report, tsv_path=tsv)
        self.assertEqual(dec["status"], "KEEP")
        self.assertTrue(dec["gates"]["targets"]["htrd_cer_under_19_27"])
        self.assertTrue(dec["gates"]["targets"]["wild_camera_evaluated_n200"])
        self.assertLess(report["benchmarks_int8"]["bn_htrd_handwritten"]["cer_pct"], DEFAULT_TARGET_HTRD_CER_PCT)

        # SGM leak or >= 2.14 printed CER -> DISCARD
        bad = copy.deepcopy(report)
        bad["onnx_export"]["sgm_nodes"] = 1
        bad["benchmarks_int8"]["printed_multifont"]["cer_pct"] = 2.14
        g_bad = evaluate_read_v21_gates(bad)
        self.assertFalse(g_bad["passed"])
        self.assertIn("zero_sgm_nodes", g_bad["failures"])
        self.assertIn("printed_int8_cer_beats_frontier", g_bad["failures"])
        self.assertEqual(decide_read_v21_experiment(bad, tsv_path=tsv)["status"], "DISCARD")

        with tempfile.TemporaryDirectory() as td:
            src = REPO_ROOT / "scripts" / "autoresearch_read_v21.py"
            py_compile.compile(str(src), cfile=str(Path(td) / "autoresearch_read_v21.pyc"), doraise=True)

        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "autoresearch_read_v21.py"), "--dry-run"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"READ v2.1 --dry-run failed:\n{proc.stdout}\n{proc.stderr}")
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["mode"], "dry_run")
        self.assertEqual(payload["experiment_id"], READ_EXP_ID)
        self.assertEqual(len(payload["curriculum_self_check"]["swa_k5_selected_steps"]), 5)
        self.assertEqual(payload["gates_self_check"]["pass_case_status"], "KEEP")
        self.assertEqual(payload["gates_self_check"]["regress_case_status"], "DISCARD")


class TestCleanRoomProvenanceGate(unittest.TestCase):
    def test_verify_provenance_zero_violations(self) -> None:
        from scripts.verify_provenance import verify_registry_and_ast

        res = verify_registry_and_ast(REPO_ROOT)
        self.assertEqual(res["violations"], [], f"Provenance violations: {res['violations']}")


if __name__ == "__main__":
    unittest.main()
