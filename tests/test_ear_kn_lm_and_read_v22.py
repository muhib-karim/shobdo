"""Comprehensive pure-Python unit tests for Shobdo Ear v1.4 Modified Kneser-Ney 3-Gram + Char-4Gram LM
(`shobdo_ear/kn_lm.py`, `scripts/build_ear_kn_lm.py`) and Shobdo Read v2.2 EXP-READ-005 A100/L4 Frontier
(`scripts/autoresearch_read_v21.py`).
"""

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

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.autoresearch_read_v21 import (
    BANGLA_HASANTA,
    DEFAULT_NUM_GLOBAL_BLOCKS,
    DEFAULT_STAGE1_STEPS,
    DEFAULT_STAGE2_HTRD_PROB,
    DEFAULT_STAGE2_STEPS,
    DEFAULT_STAGE2_WILD_PROB,
    DEFAULT_STAGE3_STEPS,
    DEFAULT_SWA_TOP_K,
    EXPERIMENT_ID as READ_DEFAULT_EXP_ID,
    READ_PRESETS,
    apply_wild_document_aug,
    build_read_v21_plan,
    evaluate_read_v21_gates,
    get_curriculum_v21_step_config,
    has_bangla_conjunct,
    oversample_conjunct_lines,
    parse_args as parse_read_args,
    select_read_v21_swa_candidates,
)
from scripts.build_ear_kn_lm import (
    CHAR_BACKOFF_WEIGHTS,
    EVAL_REPORT_NAME,
    EXPERIMENT_ID as KN_EXP_ID,
    LM_ARTIFACT_NAME,
    LM_WEIGHTS,
    MAX_GZIP_BUDGET_BYTES,
    WORD_BONUSES,
    scrub_and_fit_kn_lm,
    verify_kn_lm_provenance,
)
from scripts.verify_provenance import verify_registry_and_ast
from shobdo.kn_lm import (
    ModifiedKneserNeyLM,
    decode_ctc_nbest_with_kn_lm,
    normalize_kn_text,
    rescore_ctc_nbest_with_kn_lm,
    tokenize_kn_text,
)
from shobdo_ear.lm_rescore import ctc_prefix_beam_with_lm


def _probs_to_logp(rows: list[list[float]]) -> list[list[float]]:
    return [[math.log(max(p, 1e-12)) for p in row] for row in rows]


class TestModifiedKneserNeyLM(unittest.TestCase):
    def _corpus(self) -> list[str]:
        base = [
            "আমি আজ অফিসে যাব এবং নতুন কাজ করব",
            "বিজ্ঞান ও প্রযুক্তির উন্নতিতে শিক্ষার্থীরা এগিয়ে যাচ্ছে",
            "বিজ্ঞান ও প্রযুক্তির গবেষণায় নতুন সাফল্য এসেছে",
            "বাংলা ভাষা আমাদের গর্ব এবং সাংস্কৃতিক ঐতিহ্য",
            "আগামীকাল সকালে ঢাকা শহরে বৃষ্টি হতে পারে",
            "অনুগ্রহ করে নতুন PDF report আজ পাঠিয়ে দিন",
            "কলকাতা ও ঢাকার সাহিত্যিকরা একসাথে কাজ করছেন",
            "প্রতিদিন সকালে নিয়মিত ব্যায়াম করলে শরীর সুস্থ থাকে",
            "কৃষি ও শিল্প খাতে দেশের অর্থনীতি এগিয়ে চলেছে",
            "আন্তর্জাতিক সম্মেলনে গবেষকরা গুরুত্বপূর্ণ মতামত দিয়েছেন",
        ]
        # Classic Kneser-Ney continuation contrast:
        # "এককশব্দ" appears 12x ONLY after "স্থিরপূর্ব" (1 unique left context),
        # while "এবং" appears across many distinct left contexts.
        rigid = ["স্থিরপূর্ব এককশব্দ"] * 12
        diverse = [
            "বই এবং খাতা",
            "রাত এবং দিন",
            "শহর এবং গ্রাম",
            "নদী এবং সাগর",
            "শিক্ষক এবং ছাত্র",
            "সকাল এবং বিকেল",
        ]
        return base * 4 + rigid + diverse

    def test_mkn_discounts_continuation_and_trigram_interpolation(self) -> None:
        lm = ModifiedKneserNeyLM.from_texts(self._corpus())

        # Valid Chen-Goodman discount ordering: 0 < D1 <= D2 <= D3+ < 3
        for d1, d2, d3 in (lm.discounts2, lm.discounts3):
            self.assertGreater(d1, 0.0)
            self.assertLess(d1, 1.0)
            self.assertGreaterEqual(d2, d1)
            self.assertLess(d2, 2.0)
            self.assertGreaterEqual(d3, d2)
            self.assertLess(d3, 3.0)

        self.assertGreater(lm.vocab_size, 30)
        self.assertGreater(lm.bigram_count, 40)
        self.assertGreater(lm.trigram_count, 40)
        self.assertGreater(lm.char_ngram_count, 40)

        # Classic Kneser-Ney continuation property:
        # "এবং" has many unique left contexts so its KN unigram beats rigid single-context "এককশব্দ"
        self.assertGreater(lm.unigram_log_prob("এবং"), lm.unigram_log_prob("এককশব্দ"))

        # Trigram context ("বিজ্ঞান", "ও") strongly boosts "প্রযুক্তির" over implausible continuation
        self.assertGreater(
            lm.word_log_prob("প্রযুক্তির", prev="ও", prev2="বিজ্ঞান"),
            lm.word_log_prob("বৃষ্টি", prev="ও", prev2="বিজ্ঞান"),
        )
        # Observed 3-gram sentence decisively outscores corrupted / implausible order
        self.assertGreater(
            lm.score("বিজ্ঞান ও প্রযুক্তির উন্নতিতে"),
            lm.score("বিগ্যান ও প্রযোক্তির উন্মতিতে"),
        )

        # NFC + Bengali nukta normalization parity
        self.assertEqual(normalize_kn_text("বাড\u09bcি  য\u09bcাব"), "বা\u09dcি \u09dfাব")
        self.assertIn("বা\u09dcি", tokenize_kn_text("বাড\u09bcি Office PDF"))
        self.assertIn("office", tokenize_kn_text("বাড\u09bcি Office PDF"))

    def test_char4_oov_smoothing_protects_proper_nouns_and_penalizes_gibberish(self) -> None:
        lm = ModifiedKneserNeyLM.from_texts(self._corpus())

        valid_oov_proper = "জলপাইগুড়ি"
        valid_oov_long = "আন্তর্জাতিকভাবে"
        corrupted_ctc_oov = "জ্প্্া্ক"

        self.assertNotIn(valid_oov_proper, lm.unigrams)
        self.assertNotIn(valid_oov_long, lm.unigrams)
        self.assertNotIn(corrupted_ctc_oov, lm.unigrams)

        # With char_backoff_weight=0.0, all OOVs collapse to flat unk_logp
        self.assertAlmostEqual(lm.oov_log_prob(valid_oov_proper, char_backoff_weight=0.0), lm.unk_logp, places=6)
        self.assertAlmostEqual(lm.oov_log_prob(corrupted_ctc_oov, char_backoff_weight=0.0), lm.unk_logp, places=6)

        # With char_backoff_weight > 0, valid Bengali proper nouns are NOT crushed to harsh unk_logp
        lp_proper = lm.oov_log_prob(valid_oov_proper, char_backoff_weight=0.8)
        lp_long = lm.oov_log_prob(valid_oov_long, char_backoff_weight=0.8)
        lp_garbage = lm.oov_log_prob(corrupted_ctc_oov, char_backoff_weight=0.8)

        self.assertGreater(lp_proper, lm.unk_logp)
        self.assertGreater(lp_long, lm.unk_logp)
        # Valid OOV proper nouns (even long ones) decisively beat corrupted CTC gibberish
        self.assertGreater(lp_proper, lp_garbage + 1.5)
        self.assertGreater(lp_long, lp_garbage + 1.5)
        # Still bounded strictly <= 0 and below frequent in-vocabulary function words
        self.assertLess(lp_proper, 0.0)
        self.assertLess(lp_proper, lm.unigram_log_prob("এবং"))

    def test_gzip_serialization_size_budget_and_exact_roundtrip_equality(self) -> None:
        lm = ModifiedKneserNeyLM.from_texts(self._corpus())
        with tempfile.TemporaryDirectory() as td:
            gz_path = Path(td) / LM_ARTIFACT_NAME
            nbytes = lm.save(gz_path)
            raw = gz_path.read_bytes()
            self.assertTrue(raw.startswith(b"\x1f\x8b"))
            self.assertLessEqual(nbytes, MAX_GZIP_BUDGET_BYTES)

            loaded = ModifiedKneserNeyLM.load(gz_path)
            self.assertEqual(loaded.vocab_size, lm.vocab_size)
            self.assertEqual(loaded.bigram_count, lm.bigram_count)
            self.assertEqual(loaded.trigram_count, lm.trigram_count)
            self.assertEqual(loaded.char_ngram_count, lm.char_ngram_count)
            self.assertEqual(loaded.discounts2, lm.discounts2)
            self.assertEqual(loaded.discounts3, lm.discounts3)

            probes = [
                "বিজ্ঞান ও প্রযুক্তির উন্নতিতে",
                "আমি আজ অফিসে যাব",
                "জলপাইগুড়ি শহরে বৃষ্টি",
                "জ্প্্া্ক শহরে বৃষ্টি",
            ]
            for sent in probes:
                for cw in (0.0, 0.5, 1.0):
                    self.assertAlmostEqual(
                        loaded.score(sent, char_backoff_weight=cw),
                        lm.score(sent, char_backoff_weight=cw),
                        places=6,
                    )

        # Verify tight gzip byte budget triggers automatic pruning cleanly
        large_synth = [
            f"শব্দ{i} বাংলা{i + 1} অঞ্চল{i % 211} প্রকল্প{i % 131} tech{i % 97}"
            for i in range(1200)
        ]
        pruned = ModifiedKneserNeyLM.from_texts(
            large_synth,
            max_unigrams=5000,
            max_bigrams=6000,
            max_trigrams=6000,
            max_gzip_bytes=4096,
        )
        self.assertLessEqual(len(pruned.to_gzip_bytes()), 4096)
        self.assertGreater(pruned.vocab_size, 0)

    def test_nbest_rescoring_homophone_and_ood_proper_noun_and_decode_compat(self) -> None:
        lm = ModifiedKneserNeyLM.from_texts(self._corpus())

        # 1. In-domain conjunct/homophone rescue + duplicate NFC merge
        hyps_in = [
            ("বিগ্যান ও প্রযুক্তির", -1.10),
            ("বিজ্ঞান ও প্রযুক্তির", -1.22),
            ("বিগ্যান ও প্রযুক্তির", -5.00),
        ]
        ranked_in = rescore_ctc_nbest_with_kn_lm(hyps_in, lm, lm_weight=0.25, word_bonus=0.15, char_backoff_weight=0.70)
        self.assertEqual(len(ranked_in), 2)
        self.assertEqual(ranked_in[0]["text"], "বিজ্ঞান ও প্রযুক্তির")
        self.assertEqual(ranked_in[0]["word_count"], 3)
        self.assertEqual(ranked_in[0]["oov_count"], 0)

        # 2. Dict-format input compatibility + OOD FLEURS proper noun rescue over CTC gibberish
        hyps_ood = [
            {"text": "জ্প্্া্ক শহরে বৃষ্টি", "acoustic_score": -1.40},
            {"text": "জলপাইগুড়ি শহরে বৃষ্টি", "acoustic_score": -1.55},
        ]
        ranked_ood = rescore_ctc_nbest_with_kn_lm(hyps_ood, lm, lm_weight=0.30, word_bonus=0.10, char_backoff_weight=0.80)
        self.assertEqual(ranked_ood[0]["text"], normalize_kn_text("জলপাইগুড়ি শহরে বৃষ্টি"))
        self.assertIn("\u09dc", ranked_ood[0]["text"])
        self.assertEqual(ranked_ood[0]["oov_count"], 1)

        # 3. End-to-end CTC decode + KN3 rescoring & duck-type compatibility with ctc_prefix_beam_with_lm
        pieces = ["<blank>", "\u2581বিজ্ঞান", "\u2581বিগ্যান", "\u2581ও", "\u2581প্রযুক্তির"]
        lp = _probs_to_logp([
            [0.02, 0.46, 0.50, 0.01, 0.01],
            [0.996, 0.001, 0.001, 0.001, 0.001],
            [0.02, 0.01, 0.01, 0.94, 0.02],
            [0.02, 0.01, 0.01, 0.02, 0.94],
        ])
        self.assertEqual(
            decode_ctc_nbest_with_kn_lm(lp, pieces, lm, beam_size=8, lm_weight=0.30, word_bonus=0.10, char_backoff_weight=0.70),
            "বিজ্ঞান ও প্রযুক্তির",
        )
        self.assertEqual(
            ctc_prefix_beam_with_lm(lp, pieces, beam_size=8, lm=lm, lm_weight=0.30),
            "বিজ্ঞান ও প্রযুক্তির",
        )


class TestBuildEarKnLmScript(unittest.TestCase):
    def test_provenance_antileak_4layer_and_dry_run_cli(self) -> None:
        prov = verify_kn_lm_provenance()
        self.assertTrue(prov["ok"])
        self.assertIn("mehedihasanbijoy/BanglaPRCorpus", prov["entries"])
        self.assertIn("nahid-hub/BanglaGEC", prov["entries"])
        self.assertIn("SUST-CSE-Speech/SUBAK.KO", prov["entries"])
        self.assertIn("SPRINGLab/IndicTTS_Bengali", prov["entries"])
        self.assertIn("google/fleurs", prov["entries"])

        lm, summ = scrub_and_fit_kn_lm(
            [
                "বাংলা ভাষা আমাদের গর্ব এবং ঐতিহ্য",
                "বিজ্ঞান ও প্রযুক্তির উন্নতি হচ্ছে",
                "এই বাক্যটি হেল্ডআউট সেটে আছে তাই বাদ যাবে",
            ],
            ["এই বাক্যটি হেল্ডআউট সেটে আছে তাই বাদ যাবে"],
        )
        self.assertEqual(summ["leakage_violations"], 0)
        self.assertEqual(summ["clean_sentences"], 2)
        self.assertGreaterEqual(summ["scrub"]["exact_dropped"], 1)
        self.assertEqual(len(summ["antileak_layers"]), 4)
        self.assertTrue(summ["under_1_5mb"])
        self.assertGreater(lm.vocab_size, 0)

        # Full --dry-run CLI verification (zero network/GPU/ort)
        self.assertEqual(len(LM_WEIGHTS) * len(WORD_BONUSES) * len(CHAR_BACKOFF_WEIGHTS), 24)
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "knlm_dry"
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "scripts" / "build_ear_kn_lm.py"), "--dry-run", "--out-dir", str(out_dir)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"build_ear_kn_lm --dry-run failed:\n{proc.stdout}\n{proc.stderr}")
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["experiment_id"], KN_EXP_ID)
            self.assertTrue(payload["dry_run"])
            self.assertEqual(payload["grid_dimensions"]["total_cells"], 24)
            self.assertEqual(payload["lm_artifact"]["leakage_violations"], 0)
            self.assertTrue(payload["lm_artifact"]["under_1_5mb"])
            self.assertEqual(payload["lm_artifact"]["roundtrip_max_abs_err"], 0.0)

            lm_file = out_dir / LM_ARTIFACT_NAME
            eval_file = out_dir / EVAL_REPORT_NAME
            self.assertTrue(lm_file.is_file())
            self.assertTrue(eval_file.is_file())
            self.assertLessEqual(lm_file.stat().st_size, MAX_GZIP_BUDGET_BYTES)

            # Confirm all 3 splits have 24-cell sweeps + paired bootstrap CIs & permutation p-values
            for sp in ("subakko_bd_test", "indictts_in_test", "fleurs_bn_test"):
                self.assertIn(sp, payload["splits"])
                sp_rep = payload["splits"][sp]
                self.assertEqual(sp_rep["grid_count"], 24)
                ci = sp_rep["paired_bootstrap_cer_opt_minus_beam8"]
                self.assertIn("ci_low", ci)
                self.assertIn("ci_high", ci)
                self.assertIn("p_value", ci)
            # On OOD FLEURS-bn synthetic test, KN3+Char4 rescues the proper noun over CTC gibberish
            self.assertLess(
                payload["splits"]["fleurs_bn_test"]["optimal_cell"]["cer_pct"],
                payload["splits"]["fleurs_bn_test"]["beam8"]["cer_pct"],
            )


class TestReadV22ExpRead005FrontierPreset(unittest.TestCase):
    def _make_grid(self, w: int = 72, h: int = 24) -> list[list[tuple[int, int, int]]]:
        return [
            [(18, 20, 22) if (5 <= y <= 17 and (x % 8 < 3 or y == 6)) else (246, 244, 240) for x in range(w)]
            for y in range(h)
        ]

    def test_read_presets_cli_defaults_and_overrides(self) -> None:
        self.assertIn("exp_read_004", READ_PRESETS)
        self.assertIn("exp_read_005_a100", READ_PRESETS)

        # Default (no --preset) preserves EXP-READ-004 backward compatibility 100%
        d_args = parse_read_args([])
        self.assertEqual(d_args.exp_id, READ_DEFAULT_EXP_ID)
        self.assertEqual(d_args.stage1_steps, DEFAULT_STAGE1_STEPS)
        self.assertEqual(d_args.stage2_steps, DEFAULT_STAGE2_STEPS)
        self.assertEqual(d_args.stage3_steps, DEFAULT_STAGE3_STEPS)
        self.assertAlmostEqual(d_args.stage2_htrd_prob, DEFAULT_STAGE2_HTRD_PROB)
        self.assertAlmostEqual(d_args.stage2_wild_prob, DEFAULT_STAGE2_WILD_PROB)
        self.assertEqual(d_args.swa_top_k, DEFAULT_SWA_TOP_K)
        self.assertEqual(d_args.conjunct_boost, 1)
        self.assertFalse(d_args.wild_enhanced)
        self.assertAlmostEqual(d_args.max_minutes, 45.0)
        self.assertEqual(d_args.num_global_blocks, DEFAULT_NUM_GLOBAL_BLOCKS)

        # EXP-READ-005 (exp_read_005_a100) preset specs
        p_args = parse_read_args(["--preset", "exp_read_005_a100"])
        self.assertEqual(p_args.exp_id, "EXP-READ-005")
        self.assertEqual(p_args.num_global_blocks, 2)
        self.assertEqual(p_args.stage1_steps, 9500)
        self.assertEqual(p_args.stage2_steps, 7500)
        self.assertEqual(p_args.stage3_steps, 5000)
        self.assertEqual(p_args.stage1_steps + p_args.stage2_steps + p_args.stage3_steps, 22000)
        self.assertAlmostEqual(p_args.stage2_htrd_prob, 0.38)
        self.assertAlmostEqual(p_args.stage2_wild_prob, 0.28)
        self.assertEqual(p_args.swa_top_k, 6)
        self.assertEqual(p_args.conjunct_boost, 2)
        self.assertTrue(p_args.wild_enhanced)
        self.assertAlmostEqual(p_args.max_minutes, 145.0)

        # Explicit CLI override beats preset
        ov_args = parse_read_args(["--preset", "exp_read_005_a100", "--max-minutes", "120", "--swa-top-k", "5"])
        self.assertAlmostEqual(ov_args.max_minutes, 120.0)
        self.assertEqual(ov_args.swa_top_k, 5)

        # Plan & curriculum verification
        plan = build_read_v21_plan(gpu_name="NVIDIA A100-SXM4-40GB", preset="exp_read_005_a100")
        self.assertEqual(plan["experiment_id"], "EXP-READ-005")
        self.assertEqual(plan["revision"], "v2.2")
        self.assertEqual(plan["architecture"]["num_global_blocks"], 2)
        self.assertEqual(plan["curriculum"]["total_steps"], 22000)
        self.assertEqual(plan["curriculum"]["stage1"]["num_steps"], 9500)
        self.assertEqual(plan["curriculum"]["stage2"]["num_steps"], 7500)
        self.assertEqual(plan["curriculum"]["stage3"]["num_steps"], 5000)
        self.assertAlmostEqual(plan["curriculum"]["stage2"]["htrd_prob"], 0.38)
        self.assertAlmostEqual(plan["curriculum"]["stage2"]["wild_prob"], 0.28)
        self.assertEqual(plan["curriculum"]["stage3"]["swa_top_k"], 6)
        self.assertTrue(plan["conjunct_oversampling"]["enabled"])
        self.assertEqual(plan["conjunct_oversampling"]["boost"], 2)
        self.assertTrue(plan["wild_document_aug"]["enhanced"])
        self.assertIn("perspective_trapezoid_jitter", plan["wild_document_aug"]["ops"])
        self.assertIn("jpeg_block_quantization", plan["wild_document_aug"]["ops"])
        self.assertAlmostEqual(plan["max_minutes"], 145.0)

        # Stage 2 domain weights sum to 1.0 cleanly at htrd=0.38, wild=0.28
        s2_cfg = get_curriculum_v21_step_config(
            9500 + 200,
            stage1_steps=9500,
            stage2_steps=7500,
            stage3_steps=5000,
            stage2_htrd_prob=0.38,
            stage2_wild_prob=0.28,
        )
        self.assertAlmostEqual(s2_cfg["handwritten_prob"], 0.38, places=6)
        self.assertAlmostEqual(s2_cfg["wild_camera_prob"], 0.28, places=6)
        self.assertAlmostEqual(sum(s2_cfg["domain_weights"].values()), 1.0, places=6)

    def test_oversample_conjunct_lines_all_row_formats(self) -> None:
        self.assertTrue(has_bangla_conjunct("বিজ্ঞান"))
        self.assertTrue(has_bangla_conjunct("আন্তর্জাতিক"))
        self.assertFalse(has_bangla_conjunct("বাংলা ভাষা"))
        self.assertIn(BANGLA_HASANTA, "বিজ্ঞান")

        # 1. (img, text) tuples
        tuple_rows = [("img0", "বাংলা ভাষা"), ("img1", "বিজ্ঞান ও প্রযুক্তি"), ("img2", "নতুন দিন"), ("img3", "যুক্তাক্ষর")]
        boosted_t = oversample_conjunct_lines(tuple_rows, boost=2)
        self.assertEqual(len(boosted_t), 6)  # 2 non-conjunct (1x) + 2 conjunct (2x)
        self.assertEqual(boosted_t.count(("img1", "বিজ্ঞান ও প্রযুক্তি")), 2)
        self.assertEqual(boosted_t.count(("img3", "যুক্তাক্ষর")), 2)
        self.assertEqual(boosted_t.count(("img0", "বাংলা ভাষা")), 1)
        # boost=1 is an exact no-op
        self.assertEqual(oversample_conjunct_lines(tuple_rows, boost=1), tuple_rows)

        # 2. Dict rows
        dict_rows = [{"text": "সাধারণ লেখা"}, {"text": "প্রযুক্তির উন্নয়ন"}]
        boosted_d = oversample_conjunct_lines(dict_rows, boost=3)
        self.assertEqual(len(boosted_d), 4)

        # 3. Raw strings
        str_rows = ["দিন", "সন্ধ্যা"]
        self.assertEqual(len(oversample_conjunct_lines(str_rows, boost=2)), 3)

    def test_enhanced_wild_aug_backward_compat_and_new_ops(self) -> None:
        grid = self._make_grid()
        # Default enhanced=False must NOT emit v2.2 ops
        aug_base, meta_base = apply_wild_document_aug(grid, random.Random(77), severity="eval_stress", return_meta=True)
        self.assertNotIn("perspective_trapezoid_jitter", meta_base["ops"])
        self.assertNotIn("jpeg_block_quantization", meta_base["ops"])

        # enhanced=True emits both new camera degradation ops deterministically
        aug_e1, meta_e1 = apply_wild_document_aug(grid, random.Random(77), severity="eval_stress", return_meta=True, enhanced=True)
        aug_e2, meta_e2 = apply_wild_document_aug(grid, random.Random(77), severity="eval_stress", return_meta=True, enhanced=True)
        self.assertEqual(aug_e1, aug_e2)
        self.assertEqual(meta_e1, meta_e2)
        self.assertIn("perspective_trapezoid_jitter", meta_e1["ops"])
        self.assertIn("jpeg_block_quantization", meta_e1["ops"])
        self.assertEqual(len(aug_e1), len(grid))
        self.assertEqual(len(aug_e1[0]), len(grid[0]))
        for row in aug_e1:
            for r, g, b in row:
                self.assertTrue(0 <= r <= 255 and 0 <= g <= 255 and 0 <= b <= 255)
        self.assertNotEqual(aug_base, aug_e1)

    def test_tail_swa_k6_gates_and_preset_dry_run_cli(self) -> None:
        # Tail SWA k=6 over 22k schedule (Stage 3 = 17,000..22,000)
        hist = [
            {"step": 18200, "composite_cer": 4.90, "val_printed_cer": 2.01, "val_htrd_cer": 14.3},
            {"step": 18600, "composite_cer": 3.90, "val_printed_cer": 2.60, "val_htrd_cer": 13.4},  # printed regressed
            {"step": 19000, "composite_cer": 4.70, "val_printed_cer": 1.99, "val_htrd_cer": 13.9},
            {"step": 19600, "composite_cer": 4.55, "val_printed_cer": 1.97, "val_htrd_cer": 13.6},
            {"step": 20200, "composite_cer": 4.45, "val_printed_cer": 1.96, "val_htrd_cer": 13.4},
            {"step": 20800, "composite_cer": 4.38, "val_printed_cer": 1.95, "val_htrd_cer": 13.2},
            {"step": 21400, "composite_cer": 4.32, "val_printed_cer": 1.94, "val_htrd_cer": 13.0},
            {"step": 21900, "composite_cer": 4.28, "val_printed_cer": 1.93, "val_htrd_cer": 12.9},
        ]
        chosen = select_read_v21_swa_candidates(
            hist,
            stage1_steps=9500,
            stage2_steps=7500,
            stage3_steps=5000,
            best_stage1_printed_cer=2.02,
            top_k=6,
        )
        self.assertEqual(len(chosen), 6)
        self.assertNotIn(18600, [c["step"] for c in chosen])

        # Gate check with EXP-READ-005 targets (< 7.0 MB, < 2.02% printed, < 14% HTRd, < 4.5% Wild Cam)
        mock_v22 = {
            "onnx_export": {"det_bytes": 1_505_779, "rec_bytes": 4_688_970, "total_mb": 6.19, "conv_integer_nodes": 0, "sgm_nodes": 0},
            "delta_cer_int8_vs_fp32_printed": 0.01,
            "cpu_1t_page_10lines_total_ms": 149.0,
            "benchmarks_int8": {
                "printed_multifont": {"n": 300, "cer_pct": 1.82},
                "bn_htrd_handwritten": {"n": 221, "cer_pct": 13.10},
                "wild_camera_printed": {"n": 200, "cer_pct": 4.10},
            },
            "tesseract_ben_baseline": {
                "printed_multifont": {"n": 150, "cer_pct": 13.45},
                "bn_htrd_handwritten": {"n": 150, "cer_pct": 60.48},
                "wild_camera_printed": {"n": 200, "cer_pct": 21.02},
            },
        }
        g = evaluate_read_v21_gates(
            mock_v22,
            frontier_printed_cer_pct=2.02,
            target_htrd_cer_pct=14.0,
            target_wild_cer_pct=4.5,
        )
        self.assertTrue(g["passed"])
        self.assertTrue(g["targets"]["total_mb_under_7_0"])
        self.assertTrue(g["targets"]["htrd_cer_meets_target"])
        self.assertTrue(g["targets"]["wild_camera_meets_target"])

        # Full CLI dry-run with --preset exp_read_005_a100 --out-dir
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "read005_dry"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "autoresearch_read_v21.py"),
                    "--preset",
                    "exp_read_005_a100",
                    "--dry-run",
                    "--out-dir",
                    str(out_dir),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"Read v2.2 --dry-run failed:\n{proc.stdout}\n{proc.stderr}")
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["mode"], "dry_run")
            self.assertEqual(payload["experiment_id"], "EXP-READ-005")
            self.assertEqual(payload["preset"], "exp_read_005_a100")
            self.assertEqual(payload["revision"], "v2.2")
            self.assertEqual(payload["curriculum_self_check"]["total_steps"], 22000)
            self.assertAlmostEqual(payload["curriculum_self_check"]["stage2_htrd_prob"], 0.38)
            self.assertAlmostEqual(payload["curriculum_self_check"]["stage2_wild_prob"], 0.28)
            self.assertEqual(len(payload["curriculum_self_check"]["swa_selected_steps"]), 6)
            self.assertIn("perspective_trapezoid_jitter", payload["wild_aug_self_check"]["ops"])
            self.assertIn("jpeg_block_quantization", payload["wild_aug_self_check"]["ops"])
            self.assertEqual(payload["conjunct_oversampling_self_check"]["boost"], 2)
            self.assertEqual(payload["gates_self_check"]["pass_case_status"], "KEEP")
            self.assertTrue(payload["gates_self_check"]["pass_case_htrd_target_met"])
            self.assertTrue(payload["gates_self_check"]["pass_case_wild_target_met"])
            self.assertTrue((out_dir / "read_dry_run_report.json").is_file())


class TestHygieneAndProvenance(unittest.TestCase):
    def test_compile_zero_em_dashes_and_provenance(self) -> None:
        owned = [
            REPO_ROOT / "shobdo" / "kn_lm.py",
            REPO_ROOT / "scripts" / "build_ear_kn_lm.py",
            REPO_ROOT / "scripts" / "autoresearch_read_v21.py",
            REPO_ROOT / "tests" / "test_ear_kn_lm_and_read_v22.py",
        ]
        with tempfile.TemporaryDirectory() as td:
            for p in owned:
                src = p.read_text(encoding="utf-8")
                self.assertNotIn("\u2014", src, f"Unicode em-dash found in {p}")
                ast.parse(src, filename=str(p))
                py_compile.compile(str(p), cfile=str(Path(td) / (p.stem + ".pyc")), doraise=True)

        prov_res = verify_registry_and_ast(REPO_ROOT)
        self.assertEqual(prov_res["violations"], [], f"Provenance violations: {prov_res['violations']}")

    def test_sdk_load_ear_lm_supports_shipped_kn3_gzip_and_bigram_json(self) -> None:
        from shobdo import CompactBigramLM, ModifiedKneserNeyLM, load_ear_lm

        kn3_path = REPO_ROOT / "web" / "models" / "shobdo-ear-kn3-lm.json.gz"
        bi_path = REPO_ROOT / "web" / "models" / "shobdo-ear-lm-v1.json"
        self.assertTrue(kn3_path.is_file(), f"Missing shipped KN3 LM: {kn3_path}")
        self.assertLess(kn3_path.stat().st_size, 1_500_000)
        kn3 = load_ear_lm(kn3_path)
        self.assertIsInstance(kn3, ModifiedKneserNeyLM)
        self.assertGreater(len(kn3.unigrams), 10000)
        bi = load_ear_lm(bi_path)
        self.assertIsInstance(bi, CompactBigramLM)


if __name__ == "__main__":
    unittest.main()
