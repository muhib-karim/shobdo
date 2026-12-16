"""Unit tests for Shobdo Ear v1.4 Modified Kneser-Ney 3-Gram + Char-4Gram LM and Shobdo Read v2.2 EXP-READ-005."""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import py_compile
import random
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.autoresearch_read_v21 import BANGLA_HASANTA, DEFAULT_NUM_GLOBAL_BLOCKS, DEFAULT_STAGE1_STEPS, DEFAULT_STAGE2_HTRD_PROB, DEFAULT_STAGE2_STEPS, DEFAULT_STAGE2_WILD_PROB, DEFAULT_STAGE3_STEPS, DEFAULT_SWA_TOP_K, EXPERIMENT_ID as READ_DEFAULT_EXP_ID, READ_PRESETS, apply_wild_document_aug, build_read_v21_plan, evaluate_read_v21_gates, get_curriculum_v21_step_config, has_bangla_conjunct, oversample_conjunct_lines, parse_args as parse_read_args, select_read_v21_swa_candidates
from scripts.build_ear_kn_lm import CHAR_BACKOFF_WEIGHTS, EVAL_REPORT_NAME, EXPERIMENT_ID as KN_EXP_ID, LM_ARTIFACT_NAME, LM_WEIGHTS, MAX_GZIP_BUDGET_BYTES, WORD_BONUSES, scrub_and_fit_kn_lm, verify_kn_lm_provenance
from scripts.verify_provenance import verify_registry_and_ast
from shobdo.kn_lm import ModifiedKneserNeyLM, decode_ctc_nbest_with_kn_lm, normalize_kn_text, rescore_ctc_nbest_with_kn_lm, tokenize_kn_text
from shobdo_ear.lm_rescore import ctc_prefix_beam_with_lm
from tests._helpers import REPO_ROOT, probs_to_logp as _probs_to_logp


class TestModifiedKneserNeyLM(unittest.TestCase):
    def _corpus(self) -> list[str]:
        base = ["আমি আজ অফিসে যাব এবং নতুন কাজ করব", "বিজ্ঞান ও প্রযুক্তির উন্নতিতে শিক্ষার্থীরা এগিয়ে যাচ্ছে", "বিজ্ঞান ও প্রযুক্তির গবেষণায় নতুন সাফল্য এসেছে", "বাংলা ভাষা আমাদের গর্ব এবং সাংস্কৃতিক ঐতিহ্য", "আগামীকাল সকালে ঢাকা শহরে বৃষ্টি হতে পারে", "অনুগ্রহ করে নতুন PDF report আজ পাঠিয়ে দিন", "কলকাতা ও ঢাকার সাহিত্যিকরা একসাথে কাজ করছেন", "প্রতিদিন সকালে নিয়মিত ব্যায়াম করলে শরীর সুস্থ থাকে", "কৃষি ও শিল্প খাতে দেশের অর্থনীতি এগিয়ে চলেছে", "আন্তর্জাতিক সম্মেলনে গবেষকরা গুরুত্বপূর্ণ মতামত দিয়েছেন"]
        diverse = ["বই এবং খাতা", "রাত এবং দিন", "শহর এবং গ্রাম", "নদী এবং সাগর", "শিক্ষক এবং ছাত্র", "সকাল এবং বিকেল"]
        return base * 4 + ["স্থিরপূর্ব এককশব্দ"] * 12 + diverse

    def test_mkn_discounts_continuation_and_trigram_interpolation(self) -> None:
        lm = ModifiedKneserNeyLM.from_texts(self._corpus())
        for d1, d2, d3 in (lm.discounts2, lm.discounts3):
            self.assertTrue(0.0 < d1 < 1.0 and d1 <= d2 < 2.0 and d2 <= d3 < 3.0)
        self.assertTrue(lm.vocab_size > 30 and lm.bigram_count > 40 and lm.trigram_count > 40 and lm.char_ngram_count > 40)
        self.assertGreater(lm.unigram_log_prob("এবং"), lm.unigram_log_prob("এককশব্দ"))
        self.assertGreater(lm.word_log_prob("প্রযুক্তির", prev="ও", prev2="বিজ্ঞান"), lm.word_log_prob("বৃষ্টি", prev="ও", prev2="বিজ্ঞান"))
        self.assertGreater(lm.score("বিজ্ঞান ও প্রযুক্তির উন্নতিতে"), lm.score("বিগ্যান ও প্রযোক্তির উন্মতিতে"))
        self.assertEqual(normalize_kn_text("বাড\u09bcি  য\u09bcাব"), "বা\u09dcি \u09dfাব")
        toks = tokenize_kn_text("বাড\u09bcি Office PDF")
        self.assertTrue("বা\u09dcি" in toks and "office" in toks)

    def test_char4_oov_smoothing_protects_proper_nouns_and_penalizes_gibberish(self) -> None:
        lm = ModifiedKneserNeyLM.from_texts(self._corpus())
        oov_p, oov_l, oov_g = "জলপাইগুড়ি", "আন্তর্জাতিকভাবে", "জ্প্্া্ক"
        for w in (oov_p, oov_l, oov_g): self.assertNotIn(w, lm.unigrams)
        for w in (oov_p, oov_g): self.assertAlmostEqual(lm.oov_log_prob(w, char_backoff_weight=0.0), lm.unk_logp, places=6)
        lp_p, lp_l, lp_g = lm.oov_log_prob(oov_p, char_backoff_weight=0.8), lm.oov_log_prob(oov_l, char_backoff_weight=0.8), lm.oov_log_prob(oov_g, char_backoff_weight=0.8)
        self.assertTrue(lm.unk_logp < lp_p < 0.0 and lm.unk_logp < lp_l and lp_p > lp_g + 1.5 and lp_l > lp_g + 1.5 and lp_p < lm.unigram_log_prob("এবং"))

    def test_gzip_serialization_size_budget_and_exact_roundtrip_equality(self) -> None:
        lm = ModifiedKneserNeyLM.from_texts(self._corpus())
        with tempfile.TemporaryDirectory() as td:
            gz_path = Path(td) / LM_ARTIFACT_NAME
            nbytes = lm.save(gz_path)
            self.assertTrue(gz_path.read_bytes().startswith(b"\x1f\x8b") and nbytes <= MAX_GZIP_BUDGET_BYTES)
            loaded = ModifiedKneserNeyLM.load(gz_path)
            self.assertEqual((loaded.vocab_size, loaded.bigram_count, loaded.trigram_count, loaded.char_ngram_count, loaded.discounts2, loaded.discounts3), (lm.vocab_size, lm.bigram_count, lm.trigram_count, lm.char_ngram_count, lm.discounts2, lm.discounts3))
            for sent in ("বিজ্ঞান ও প্রযুক্তির উন্নতিতে", "আমি আজ অফিসে যাব", "জলপাইগুড়ি শহরে বৃষ্টি", "জ্প্্া্ক শহরে বৃষ্টি"):
                for cw in (0.0, 0.5, 1.0):
                    self.assertAlmostEqual(loaded.score(sent, char_backoff_weight=cw), lm.score(sent, char_backoff_weight=cw), places=6)

        pruned = ModifiedKneserNeyLM.from_texts([f"শব্দ{i} বাংলা{i + 1} অঞ্চল{i % 211} প্রকল্প{i % 131} tech{i % 97}" for i in range(1200)], max_unigrams=5000, max_bigrams=6000, max_trigrams=6000, max_gzip_bytes=4096)
        self.assertTrue(len(pruned.to_gzip_bytes()) <= 4096 and pruned.vocab_size > 0)

    def test_nbest_rescoring_homophone_and_ood_proper_noun_and_decode_compat(self) -> None:
        lm = ModifiedKneserNeyLM.from_texts(self._corpus())
        ranked_in = rescore_ctc_nbest_with_kn_lm([("বিগ্যান ও প্রযুক্তির", -1.10), ("বিজ্ঞান ও প্রযুক্তির", -1.22), ("বিগ্যান ও প্রযুক্তির", -5.00)], lm, lm_weight=0.25, word_bonus=0.15, char_backoff_weight=0.70)
        self.assertEqual((len(ranked_in), ranked_in[0]["text"], ranked_in[0]["word_count"], ranked_in[0]["oov_count"]), (2, "বিজ্ঞান ও প্রযুক্তির", 3, 0))
        ranked_ood = rescore_ctc_nbest_with_kn_lm([{"text": "জ্প্্া্ক শহরে বৃষ্টি", "acoustic_score": -1.40}, {"text": "জলপাইগুড়ি শহরে বৃষ্টি", "acoustic_score": -1.55}], lm, lm_weight=0.30, word_bonus=0.10, char_backoff_weight=0.80)
        self.assertEqual((ranked_ood[0]["text"], ranked_ood[0]["oov_count"]), (normalize_kn_text("জলপাইগুড়ি শহরে বৃষ্টি"), 1))
        self.assertIn("\u09dc", ranked_ood[0]["text"])

        pieces = ["<blank>", "\u2581বিজ্ঞান", "\u2581বিগ্যান", "\u2581ও", "\u2581প্রযুক্তির"]
        lp = _probs_to_logp([[0.02, 0.46, 0.50, 0.01, 0.01], [0.996, 0.001, 0.001, 0.001, 0.001], [0.02, 0.01, 0.01, 0.94, 0.02], [0.02, 0.01, 0.01, 0.02, 0.94]])
        self.assertEqual(decode_ctc_nbest_with_kn_lm(lp, pieces, lm, beam_size=8, lm_weight=0.30, word_bonus=0.10, char_backoff_weight=0.70), "বিজ্ঞান ও প্রযুক্তির")
        self.assertEqual(ctc_prefix_beam_with_lm(lp, pieces, beam_size=8, lm=lm, lm_weight=0.30), "বিজ্ঞান ও প্রযুক্তির")


class TestBuildEarKnLmScript(unittest.TestCase):
    def test_provenance_antileak_4layer_and_dry_run_cli(self) -> None:
        prov = verify_kn_lm_provenance()
        self.assertTrue(prov["ok"])
        for k in ("mehedihasanbijoy/BanglaPRCorpus", "nahid-hub/BanglaGEC", "SUST-CSE-Speech/SUBAK.KO", "SPRINGLab/IndicTTS_Bengali", "google/fleurs"):
            self.assertIn(k, prov["entries"])

        lm, summ = scrub_and_fit_kn_lm(["বাংলা ভাষা আমাদের গর্ব এবং ঐতিহ্য", "বিজ্ঞান ও প্রযুক্তির উন্নতি হচ্ছে", "এই বাক্যটি হেল্ডআউট সেটে আছে তাই বাদ যাবে"], ["এই বাক্যটি হেল্ডআউট সেটে আছে তাই বাদ যাবে"])
        self.assertTrue(summ["leakage_violations"] == 0 and summ["clean_sentences"] == 2 and summ["scrub"]["exact_dropped"] >= 1 and len(summ["antileak_layers"]) == 4 and summ["under_1_5mb"] and lm.vocab_size > 0)
        self.assertEqual(len(LM_WEIGHTS) * len(WORD_BONUSES) * len(CHAR_BACKOFF_WEIGHTS), 24)
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "knlm_dry"
            proc = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "build_ear_kn_lm.py"), "--dry-run", "--out-dir", str(out_dir)], cwd=str(REPO_ROOT), capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            pl = json.loads(proc.stdout)
            self.assertEqual((pl["experiment_id"], pl["dry_run"], pl["grid_dimensions"]["total_cells"], pl["lm_artifact"]["leakage_violations"], pl["lm_artifact"]["under_1_5mb"], pl["lm_artifact"]["roundtrip_max_abs_err"]), (KN_EXP_ID, True, 24, 0, True, 0.0))
            self.assertTrue((out_dir / LM_ARTIFACT_NAME).is_file() and (out_dir / EVAL_REPORT_NAME).is_file() and (out_dir / LM_ARTIFACT_NAME).stat().st_size <= MAX_GZIP_BUDGET_BYTES)
            for sp in ("subakko_bd_test", "indictts_in_test", "fleurs_bn_test"):
                self.assertEqual(pl["splits"][sp]["grid_count"], 24)
                self.assertTrue({"ci_low", "ci_high", "p_value"} <= set(pl["splits"][sp]["paired_bootstrap_cer_opt_minus_beam8"]))
            self.assertLess(pl["splits"]["fleurs_bn_test"]["optimal_cell"]["cer_pct"], pl["splits"]["fleurs_bn_test"]["beam8"]["cer_pct"])


class TestReadV22ExpRead005FrontierPreset(unittest.TestCase):
    def _make_grid(self, w: int = 72, h: int = 24) -> list[list[tuple[int, int, int]]]:
        return [[(18, 20, 22) if (5 <= y <= 17 and (x % 8 < 3 or y == 6)) else (246, 244, 240) for x in range(w)] for y in range(h)]

    def test_read_presets_cli_defaults_and_overrides(self) -> None:
        self.assertTrue("exp_read_004" in READ_PRESETS and "exp_read_005_a100" in READ_PRESETS)
        d = parse_read_args([])
        self.assertEqual((d.exp_id, d.stage1_steps, d.stage2_steps, d.stage3_steps, d.swa_top_k, d.conjunct_boost, d.wild_enhanced, d.num_global_blocks), (READ_DEFAULT_EXP_ID, DEFAULT_STAGE1_STEPS, DEFAULT_STAGE2_STEPS, DEFAULT_STAGE3_STEPS, DEFAULT_SWA_TOP_K, 1, False, DEFAULT_NUM_GLOBAL_BLOCKS))
        for a, v in (("stage2_htrd_prob", DEFAULT_STAGE2_HTRD_PROB), ("stage2_wild_prob", DEFAULT_STAGE2_WILD_PROB), ("max_minutes", 45.0)): self.assertAlmostEqual(getattr(d, a), v)

        p = parse_read_args(["--preset", "exp_read_005_a100"])
        self.assertEqual((p.exp_id, p.num_global_blocks, p.stage1_steps, p.stage2_steps, p.stage3_steps, p.swa_top_k, p.conjunct_boost, p.wild_enhanced), ("EXP-READ-005", 2, 9500, 7500, 5000, 6, 2, True))
        for a, v in (("stage2_htrd_prob", 0.38), ("stage2_wild_prob", 0.28), ("max_minutes", 145.0)): self.assertAlmostEqual(getattr(p, a), v)
        ov = parse_read_args(["--preset", "exp_read_005_a100", "--max-minutes", "120", "--swa-top-k", "5"])
        self.assertAlmostEqual(ov.max_minutes, 120.0); self.assertEqual(ov.swa_top_k, 5)

        plan = build_read_v21_plan(gpu_name="NVIDIA A100-SXM4-40GB", preset="exp_read_005_a100")
        self.assertEqual((plan["experiment_id"], plan["revision"], plan["architecture"]["num_global_blocks"], plan["curriculum"]["total_steps"], plan["curriculum"]["stage1"]["num_steps"], plan["curriculum"]["stage2"]["num_steps"], plan["curriculum"]["stage3"]["num_steps"], plan["curriculum"]["stage3"]["swa_top_k"], plan["conjunct_oversampling"]["enabled"], plan["conjunct_oversampling"]["boost"], plan["wild_document_aug"]["enhanced"]), ("EXP-READ-005", "v2.2", 2, 22000, 9500, 7500, 5000, 6, True, 2, True))
        for op in ("perspective_trapezoid_jitter", "jpeg_block_quantization"): self.assertIn(op, plan["wild_document_aug"]["ops"])
        self.assertAlmostEqual(plan["curriculum"]["stage2"]["htrd_prob"], 0.38)
        self.assertAlmostEqual(plan["curriculum"]["stage2"]["wild_prob"], 0.28)
        self.assertAlmostEqual(plan["max_minutes"], 145.0)

        s2 = get_curriculum_v21_step_config(9700, stage1_steps=9500, stage2_steps=7500, stage3_steps=5000, stage2_htrd_prob=0.38, stage2_wild_prob=0.28)
        self.assertAlmostEqual(s2["handwritten_prob"], 0.38, places=6); self.assertAlmostEqual(s2["wild_camera_prob"], 0.28, places=6); self.assertAlmostEqual(sum(s2["domain_weights"].values()), 1.0, places=6)

    def test_oversample_conjunct_lines_all_row_formats(self) -> None:
        self.assertTrue(has_bangla_conjunct("বিজ্ঞান") and has_bangla_conjunct("আন্তর্জাতিক") and not has_bangla_conjunct("বাংলা ভাষা") and BANGLA_HASANTA in "বিজ্ঞান")
        trows = [("img0", "বাংলা ভাষা"), ("img1", "বিজ্ঞান ও প্রযুক্তি"), ("img2", "নতুন দিন"), ("img3", "যুক্তাক্ষর")]
        bt = oversample_conjunct_lines(trows, boost=2)
        self.assertEqual((len(bt), bt.count(("img1", "বিজ্ঞান ও প্রযুক্তি")), bt.count(("img3", "যুক্তাক্ষর")), bt.count(("img0", "বাংলা ভাষা")), oversample_conjunct_lines(trows, boost=1)), (6, 2, 2, 1, trows))
        self.assertEqual((len(oversample_conjunct_lines([{"text": "সাধারণ লেখা"}, {"text": "প্রযুক্তির উন্নয়ন"}], boost=3)), len(oversample_conjunct_lines(["দিন", "সন্ধ্যা"], boost=2))), (4, 3))

    def test_enhanced_wild_aug_backward_compat_and_new_ops(self) -> None:
        grid = self._make_grid()
        aug_base, meta_base = apply_wild_document_aug(grid, random.Random(77), severity="eval_stress", return_meta=True)
        self.assertTrue("perspective_trapezoid_jitter" not in meta_base["ops"] and "jpeg_block_quantization" not in meta_base["ops"])
        aug_e1, meta_e1 = apply_wild_document_aug(grid, random.Random(77), severity="eval_stress", return_meta=True, enhanced=True)
        aug_e2, meta_e2 = apply_wild_document_aug(grid, random.Random(77), severity="eval_stress", return_meta=True, enhanced=True)
        self.assertEqual((aug_e1, meta_e1, len(aug_e1), len(aug_e1[0])), (aug_e2, meta_e2, len(grid), len(grid[0])))
        self.assertTrue("perspective_trapezoid_jitter" in meta_e1["ops"] and "jpeg_block_quantization" in meta_e1["ops"] and aug_base != aug_e1 and all(0 <= c <= 255 for r in aug_e1 for px in r for c in px))

    def test_tail_swa_k6_gates_and_preset_dry_run_cli(self) -> None:
        hist = [{"step": st, "composite_cer": cc, "val_printed_cer": vp, "val_htrd_cer": vh} for st, cc, vp, vh in ((18200, 4.90, 2.01, 14.3), (18600, 3.90, 2.60, 13.4), (19000, 4.70, 1.99, 13.9), (19600, 4.55, 1.97, 13.6), (20200, 4.45, 1.96, 13.4), (20800, 4.38, 1.95, 13.2), (21400, 4.32, 1.94, 13.0), (21900, 4.28, 1.93, 12.9))]
        chosen = select_read_v21_swa_candidates(hist, stage1_steps=9500, stage2_steps=7500, stage3_steps=5000, best_stage1_printed_cer=2.02, top_k=6)
        self.assertTrue(len(chosen) == 6 and 18600 not in [c["step"] for c in chosen])
        g = evaluate_read_v21_gates({"onnx_export": {"det_bytes": 1_505_779, "rec_bytes": 4_688_970, "total_mb": 6.19, "conv_integer_nodes": 0, "sgm_nodes": 0}, "delta_cer_int8_vs_fp32_printed": 0.01, "cpu_1t_page_10lines_total_ms": 149.0, "benchmarks_int8": {"printed_multifont": {"n": 300, "cer_pct": 1.82}, "bn_htrd_handwritten": {"n": 221, "cer_pct": 13.10}, "wild_camera_printed": {"n": 200, "cer_pct": 4.10}}, "tesseract_ben_baseline": {"printed_multifont": {"n": 150, "cer_pct": 13.45}, "bn_htrd_handwritten": {"n": 150, "cer_pct": 60.48}, "wild_camera_printed": {"n": 200, "cer_pct": 21.02}}}, frontier_printed_cer_pct=2.02, target_htrd_cer_pct=14.0, target_wild_cer_pct=4.5)
        self.assertTrue(g["passed"] and g["targets"]["total_mb_under_7_0"] and g["targets"]["htrd_cer_meets_target"] and g["targets"]["wild_camera_meets_target"])

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "read005_dry"
            proc = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "autoresearch_read_v21.py"), "--preset", "exp_read_005_a100", "--dry-run", "--out-dir", str(out_dir)], cwd=str(REPO_ROOT), capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            pl = json.loads(proc.stdout)
            self.assertEqual((pl["mode"], pl["experiment_id"], pl["preset"], pl["revision"], pl["curriculum_self_check"]["total_steps"], len(pl["curriculum_self_check"]["swa_selected_steps"]), pl["conjunct_oversampling_self_check"]["boost"], pl["gates_self_check"]["pass_case_status"], pl["gates_self_check"]["pass_case_htrd_target_met"], pl["gates_self_check"]["pass_case_wild_target_met"]), ("dry_run", "EXP-READ-005", "exp_read_005_a100", "v2.2", 22000, 6, 2, "KEEP", True, True))
            self.assertAlmostEqual(pl["curriculum_self_check"]["stage2_htrd_prob"], 0.38); self.assertAlmostEqual(pl["curriculum_self_check"]["stage2_wild_prob"], 0.28)
            self.assertTrue("perspective_trapezoid_jitter" in pl["wild_aug_self_check"]["ops"] and "jpeg_block_quantization" in pl["wild_aug_self_check"]["ops"] and (out_dir / "read_dry_run_report.json").is_file())


class TestHygieneAndProvenance(unittest.TestCase):
    def test_compile_zero_em_dashes_and_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for p in (REPO_ROOT / "shobdo" / "kn_lm.py", REPO_ROOT / "scripts" / "build_ear_kn_lm.py", REPO_ROOT / "scripts" / "autoresearch_read_v21.py", REPO_ROOT / "tests" / "test_ear_kn_lm_and_read_v22.py"):
                src = p.read_text(encoding="utf-8")
                self.assertNotIn("\u2014", src)
                ast.parse(src, filename=str(p))
                py_compile.compile(str(p), cfile=str(Path(td) / (p.stem + ".pyc")), doraise=True)
        self.assertEqual(verify_registry_and_ast(REPO_ROOT)["violations"], [])

    def test_sdk_load_ear_lm_supports_shipped_kn3_gzip_and_bigram_json(self) -> None:
        from shobdo import CompactBigramLM, ModifiedKneserNeyLM, load_ear_lm

        kn3_path, bi_path = REPO_ROOT / "web" / "models" / "shobdo-ear-kn3-lm.json.gz", REPO_ROOT / "web" / "models" / "shobdo-ear-lm-v1.json"
        self.assertTrue(kn3_path.is_file() and kn3_path.stat().st_size < 1_500_000)
        kn3 = load_ear_lm(kn3_path)
        self.assertTrue(isinstance(kn3, ModifiedKneserNeyLM) and len(kn3.unigrams) > 10000)
        self.assertIsInstance(load_ear_lm(bi_path), CompactBigramLM)


if __name__ == "__main__":
    unittest.main()
