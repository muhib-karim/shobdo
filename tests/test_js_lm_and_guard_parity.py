"""Bit-for-bit Python <-> JavaScript ESM parity tests for CompactBigramLM and CalibratedRepairGuard."""

from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path
import subprocess
import sys
import unittest
import wave

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shobdo.pipeline import CalibratedRepairGuard
from shobdo_ear.lm_rescore import (
    CompactBigramLM,
    rescore_ctc_beam_hypotheses,
    tokenize_lm_text,
)

EAR_LM_JSON = REPO_ROOT / "web" / "models" / "shobdo-ear-lm-v1.json"
EAR_LM_JS = REPO_ROOT / "web" / "src" / "ear_lm.js"
REPAIR_GUARD_JS = REPO_ROOT / "web" / "src" / "repair_guard.js"
DOCS_INDEX_JSON = REPO_ROOT / "web" / "assets" / "docs_index.json"


def _run_node_json(js_source: str, payload: object) -> object:
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", js_source],
        input=json.dumps(payload, ensure_ascii=False),
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"Node ESM parity runner failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return json.loads(proc.stdout)


class TestJsEarLmParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lm = CompactBigramLM.load(EAR_LM_JSON)

    def test_compact_bigram_lm_score_tokenize_and_word_log_prob_parity(self) -> None:
        score_texts = [
            "",
            "   । , ! ? - ",
            "আমি আজ সকালে বাড়ি যাব",
            "বাড\u09bcি এবং গাড\u09bcি করে যায\u09bc",
            "এই কাজ করা হয়েছে এবং তা থেকে অনেক মানুষ উপকৃত হবে",
            "বাংলাদেশ",
            "অপরিচিতশব্দ৯৯৯",
            "আজকে office এ নতুন project এর meeting আছে",
            "We don't need e-mail or Wi-Fi for offline-first v2",
            "x d a e 1 2 3 k 2026",
            "constructor toString valueOf hasOwnProperty __proto__",
            "ঢাকা থেকে চট্টগ্রাম, সকাল ৮:৩০ - ১০০% নিশ্চিত!",
            "না না না হয় না",
            "শিক্ষা ও প্রযুক্তির উন্নতির জন্য দেশের প্রতিটি বিদ্যালয়ে নতুন গবেষণাগার স্থাপন করা হবে",
            "HELLO WORLD DEPLOY SERVER PDF WHATSAPP",
            "xylophone quasar hyperdimensional",
            "\n\t  তিনি  করে  নিয়ে  \t\n",
            "হতে পারে",
            "২০২৬ সালের ১২ ডিসেম্বর",
            "ধীরে ধীরে এগিয়ে যেতে হবে",
        ]
        self.assertGreaterEqual(len(score_texts), 15)

        # Pick live observed unigrams, bigrams, backoffs, and OOVs from web/models/shobdo-ear-lm-v1.json
        first_ctx = next(iter(self.lm.bigrams))
        first_nxt = next(iter(self.lm.bigrams[first_ctx]))
        word_prob_queries = [
            ("ও", None),
            ("করে", None),
            ("unseen_oov_xyz", None),
            ("toString", None),
            ("constructor", None),
            ("__proto__", None),
            (first_nxt, first_ctx),
            ("unseen_oov_xyz", first_ctx),
            ("ও", "unseen_prev_ctx"),
            ("unseen_oov_xyz", "unseen_prev_ctx"),
            ("</s>", first_ctx),
            ("</s>", "unseen_prev_ctx"),
        ]

        js_code = """
import fs from 'node:fs';
import { CompactBigramLM, tokenizeLmText } from './web/src/ear_lm.js';
const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const rawLm = JSON.parse(fs.readFileSync(req.lm_path, 'utf8'));
const lm = CompactBigramLM.fromDict(rawLm);
const out = {
  vocab_size: lm.vocabSize,
  bigram_count: lm.bigramCount,
  unk_logp: lm.unkLogp,
  tokens: req.texts.map((t) => tokenizeLmText(t)),
  scores_eos: req.texts.map((t) => lm.score(t, true)),
  scores_no_eos: req.texts.map((t) => lm.score(t, false)),
  scores_opts: req.texts.map((t) => lm.score(t, { includeEos: false })),
  word_probs: req.word_queries.map(([w, p]) => lm.wordLogProb(w, p)),
};
console.log(JSON.stringify(out));
"""
        got = _run_node_json(
            js_code,
            {"lm_path": str(EAR_LM_JSON), "texts": score_texts, "word_queries": word_prob_queries},
        )
        self.assertEqual(got["vocab_size"], self.lm.vocab_size)
        self.assertEqual(got["bigram_count"], self.lm.bigram_count)
        self.assertAlmostEqual(got["unk_logp"], self.lm.unk_logp, delta=1e-12)

        for idx, text in enumerate(score_texts):
            py_toks = tokenize_lm_text(text)
            self.assertEqual(got["tokens"][idx], py_toks, f"Tokenize mismatch for case {idx}: {text!r}")

            py_eos = self.lm.score(text, include_eos=True)
            py_no_eos = self.lm.score(text, include_eos=False)
            self.assertLessEqual(abs(got["scores_eos"][idx] - py_eos), 1e-9, f"EOS score mismatch for {text!r}")
            self.assertLessEqual(abs(got["scores_no_eos"][idx] - py_no_eos), 1e-9, f"No-EOS score mismatch for {text!r}")
            self.assertLessEqual(abs(got["scores_opts"][idx] - py_no_eos), 1e-9, f"Opts-object score mismatch for {text!r}")

        for idx, (word, prev) in enumerate(word_prob_queries):
            py_lp = self.lm.word_log_prob(word, prev)
            self.assertLessEqual(
                abs(got["word_probs"][idx] - py_lp),
                1e-9,
                f"wordLogProb mismatch for ({word!r}, {prev!r}): py={py_lp} js={got['word_probs'][idx]}",
            )

    def test_rescore_ctc_beam_hypotheses_nbest_and_tiebreak_parity(self) -> None:
        cases = [
            {
                "name": "real_lm_rescue_default_operating_point",
                "use_lm": True,
                "lm_weight": 0.10,
                "word_bonus": 0.20,
                "hyps": [
                    ["এই কাজ কড়া হইছে", -2.10],
                    ["এই কাজ করা হয়েছে", -2.25],
                    ["এই কাজ কোরা হইছে", -2.50],
                ],
            },
            {
                "name": "nfc_nukta_and_whitespace_dedup_merge",
                "use_lm": True,
                "lm_weight": 0.10,
                "word_bonus": 0.20,
                "hyps": [
                    ["বাড\u09bcি  থেকে  যায\u09bc", -1.80],
                    ["বাড়ি থেকে যায়", -1.80],
                    ["  বাড\u09bcি থেকে যায\u09bc  ", -3.10],
                    ["বাড়ি থেকে যাবে", -1.15],
                ],
            },
            {
                "name": "exact_score_tie_broken_by_acoustic_score",
                "use_lm": True,
                "lm_weight": 0.0,
                "word_bonus": 0.50,
                "hyps": [
                    ["এক", -1.00],          # total = -1.0 + 0.5 = -0.50, ac = -1.00
                    ["এক দুই", -1.50],      # total = -1.5 + 1.0 = -0.50, ac = -1.50
                ],
            },
            {
                "name": "exact_score_and_acoustic_tie_broken_by_lexicographical_text",
                "use_lm": False,
                "lm_weight": 0.10,
                "word_bonus": 0.20,
                "hyps": [
                    ["কমল", -1.25],
                    ["অমল", -1.25],
                    ["আমল", -1.25],
                    ["zebra", -1.25],
                    ["alpha", -1.25],
                ],
            },
            {
                "name": "empty_and_punctuation_only_hyps",
                "use_lm": True,
                "lm_weight": 0.10,
                "word_bonus": 0.20,
                "hyps": [
                    ["", -0.50],
                    ["   ", -0.50],
                    ["। , !", -0.40],
                    ["তিনি করে নিয়ে", -1.60],
                ],
            },
            {
                "name": "null_lm_still_applies_word_bonus",
                "use_lm": False,
                "lm_weight": 0.25,
                "word_bonus": 0.30,
                "hyps": [
                    ["এক", -1.00],
                    ["এক দুই তিন", -1.50],
                ],
            },
            {
                "name": "banglish_case_preservation_and_lowercase_lm_scoring",
                "use_lm": True,
                "lm_weight": 0.10,
                "word_bonus": 0.20,
                "hyps": [
                    ["Office এ meeting আছে", -1.70],
                    ["office এ meeting আছে", -1.70],
                    ["OFFICE এ MEETING আছে", -1.90],
                ],
            },
            {
                "name": "neg_inf_acoustic_merge_and_ordering",
                "use_lm": True,
                "lm_weight": 0.10,
                "word_bonus": 0.20,
                "hyps": [
                    ["হতে পারে", "-inf"],
                    ["হতে পারে", -2.30],
                    ["করা হবে", -2.40],
                    ["অসম্ভব", "-inf"],
                ],
            },
            {
                "name": "six_way_nbest_with_duplicates_higher_lm_weight",
                "use_lm": True,
                "lm_weight": 0.25,
                "word_bonus": 0.15,
                "hyps": [
                    ["তিনি এই কাজের জন্য", -3.00],
                    ["তিনি এই কাজের জন্য", -3.40],
                    ["তিনি এই কাযের জন্ন্য", -2.45],
                    ["তা থেকে একটি নতুন", -2.80],
                    ["constructor toString", -2.10],
                    ["একটি নতুন কাজ করা হবে", -3.20],
                ],
            },
            {
                "name": "empty_hypothesis_list",
                "use_lm": True,
                "lm_weight": 0.10,
                "word_bonus": 0.20,
                "hyps": [],
            },
        ]
        self.assertGreaterEqual(len(cases), 8)

        js_code = """
import fs from 'node:fs';
import { CompactBigramLM, rescoreCtcBeamHypotheses } from './web/src/ear_lm.js';
const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const lm = CompactBigramLM.fromDict(JSON.parse(fs.readFileSync(req.lm_path, 'utf8')));
const decodeScore = (v) => (v === '-inf' ? -Infinity : Number(v));
const encodeNum = (v) => (v === -Infinity ? '-inf' : v);
const out = req.cases.map((c) => {
  const pairs = c.hyps.map(([h, s]) => [h, decodeScore(s)]);
  const ranked = rescoreCtcBeamHypotheses(pairs, c.use_lm ? lm : null, c.lm_weight, c.word_bonus);
  return ranked.map((r) => ({
    text: r.text,
    score: encodeNum(r.score),
    acoustic_score: encodeNum(r.acoustic_score),
    lm_score: encodeNum(r.lm_score),
    word_count: r.word_count,
  }));
});
console.log(JSON.stringify(out));
"""
        got_all = _run_node_json(js_code, {"lm_path": str(EAR_LM_JSON), "cases": cases})

        for c, js_ranked in zip(cases, got_all):
            py_pairs = [(h, (-math.inf if s == "-inf" else float(s))) for h, s in c["hyps"]]
            py_ranked = rescore_ctc_beam_hypotheses(
                py_pairs,
                self.lm if c["use_lm"] else None,
                lm_weight=c["lm_weight"],
                word_bonus=c["word_bonus"],
            )
            self.assertEqual(len(js_ranked), len(py_ranked), f"Length mismatch in {c['name']}")
            for rank, (py_r, js_r) in enumerate(zip(py_ranked, js_ranked)):
                self.assertEqual(js_r["text"], py_r["text"], f"Text mismatch in {c['name']} rank {rank}")
                self.assertEqual(js_r["word_count"], py_r["word_count"], f"word_count mismatch in {c['name']} rank {rank}")
                for key in ("score", "acoustic_score", "lm_score"):
                    js_val = -math.inf if js_r[key] == "-inf" else float(js_r[key])
                    py_val = float(py_r[key])
                    if math.isinf(py_val):
                        self.assertEqual(js_val, py_val, f"Inf mismatch for {key} in {c['name']} rank {rank}")
                    else:
                        self.assertLessEqual(
                            abs(js_val - py_val),
                            1e-9,
                            f"{key} mismatch in {c['name']} rank {rank}: py={py_val} js={js_val}",
                        )


class TestJsRepairGuardParity(unittest.TestCase):
    def test_calibrated_repair_guard_adversarial_parity_and_presets(self) -> None:
        # 35 adversarial cases spanning tau=0.60/rho=0.08, default, forAsr, forOcr, and evaluateRepairGuard
        cases = [
            # 1-4: Empty / whitespace inputs & rewrites
            {"name": "empty_raw", "preset": "calibrated", "raw": "", "cand": "বাংলাদেশ", "conf": 0.40},
            {"name": "whitespace_raw", "preset": "calibrated", "raw": "   \t\n ", "cand": "বাংলাদেশ", "conf": 0.40},
            {"name": "empty_rewrite", "preset": "calibrated", "raw": "আমি বাড়ি যাব", "cand": "", "conf": 0.40},
            {"name": "whitespace_rewrite", "preset": "calibrated", "raw": "আমি বাড়ি যাব", "cand": "   ", "conf": 0.40},
            # 5-6: Identity rewrites (exact and NFC-nukta equivalent)
            {"name": "identity_exact", "preset": "calibrated", "raw": "আমি আজ সকালে বাড়ি যাব", "cand": "আমি আজ সকালে বাড়ি যাব", "conf": 0.50},
            {"name": "identity_nfc_nukta", "preset": "calibrated", "raw": "আমি আজ বাড\u09bcি যাব", "cand": "আমি আজ বাড়ি যাব", "conf": 0.50},
            # 7-11: Confidence bypasses, boundary equality, None conf, and force_sense
            {"name": "bypass_above_tau_060", "preset": "calibrated", "raw": "আমি আজ সকালে বাড়ি যাব", "cand": "হ্যালো ওয়ার্ল্ড", "conf": 0.65},
            {"name": "bypass_exact_boundary_060", "preset": "calibrated", "raw": "আমি আজ সকালে বাড়ি যাব", "cand": "হ্যালো ওয়ার্ল্ড", "conf": 0.60},
            {"name": "bypass_ocr_preset", "preset": "ocr", "raw": "আত্মজীবনী লেখা", "cand": "ভুল বাক্য", "conf": 0.95},
            {"name": "bypass_asr_preset", "preset": "asr", "raw": "আমি বাংলায় গান গাই", "cand": "ভুল বাক্য", "conf": 0.88},
            {"name": "none_conf_routes", "preset": "calibrated", "raw": "আমি আজ সকালে বাংলাদেশ যাবো", "cand": "আমি আজ সকালে বাংলাদেশ যাব", "conf": None},
            {"name": "force_sense_overrides_high_conf", "preset": "ocr", "raw": "বাংলাদেশ সুন্দর দেশ", "cand": "কলকাতা শহরের বাজার", "conf": 0.99, "force_sense": True},
            # 13-16: Malformed Bengali NFC forcing & rejection
            {"name": "malformed_leading_kar_forces_repair_high_conf", "preset": "calibrated", "raw": "\u09bfবাংলাদেশ আজ অনেক এগিয়ে", "cand": "বাংলাদেশ আজ অনেক এগিয়ে", "conf": 0.99},
            {"name": "malformed_leading_hasanta_forces_repair", "preset": "ocr", "raw": "\u09cdবাংলাদেশ আজ সুন্দর", "cand": "বাংলাদেশ আজ সুন্দর", "conf": 0.99},
            {"name": "malformed_double_hasanta_forces_repair", "preset": "asr", "raw": "বাংলা\u09cd\u09cdদেশ আজ সুন্দর", "cand": "বাংলাদেশ আজ সুন্দর", "conf": 0.99},
            {"name": "rewrite_introduces_leading_kar_rejected", "preset": "asr", "raw": "আমি আজ সকালে বাড়ি যাব", "cand": "আমি আজ সকালে \u09bfবাড়ি যাব", "conf": 0.50},
            # 17-25: All loop detectors (dependent mark, 4x char, subword, 1/2/3/4-gram, non-consecutive)
            {"name": "double_kar_loop", "preset": "asr", "raw": "সম্মানসূচক ডিগ্রি প্রদান", "cand": "সম্মানসুূূক ডিগ্রি প্রদান", "conf": 0.50},
            {"name": "double_hasanta_loop", "preset": "asr", "raw": "আমি আজ সকালে বাড়ি যাব", "cand": "আমি আজ সকালে ব\u09cd\u09cdাড়ি যাব", "conf": 0.50},
            {"name": "four_repeat_char_loop", "preset": "asr", "raw": "আমি আজ সকালে বাড়ি যাব", "cand": "আমি আজ সকালে আআআআ বাড়ি যাব", "conf": 0.50},
            {"name": "subword_period_loop", "preset": "asr", "raw": "আমি আজ বাংলা শিখি", "cand": "আমি আজ বাংলাবাংলাবাংলা শিখি", "conf": 0.50},
            {"name": "word_1gram_3x_loop", "preset": "default", "raw": "আমি আজ সকালে বাড়ি যাব", "cand": "আমি আজ সকালে বাড়ি যাব যাব যাব", "conf": 0.50},
            {"name": "word_2gram_3x_loop", "preset": "default", "raw": "আমি আজ বাড়ি যাব", "cand": "আমি আজ বাড়ি যাব বাড়ি যাব বাড়ি যাব", "conf": 0.50},
            {"name": "word_3gram_2x_loop", "preset": "default", "raw": "আমি আজ সকালে বাড়ি যাব", "cand": "আমি আজ সকালে আমি আজ সকালে বাড়ি যাব", "conf": 0.50},
            {"name": "word_4gram_2x_loop", "preset": "default", "raw": "আমি আজ সকালে বাড়ি যাব", "cand": "আমি আজ সকালে বাড়ি আমি আজ সকালে বাড়ি যাব", "conf": 0.50},
            {"name": "nonconsecutive_2gram_explosion", "preset": "default", "raw": "আমি আজ বাড়ি যাব", "cand": "বাড়ি যাব আমি বাড়ি যাব আজ বাড়ি যাব", "conf": 0.50},
            # 26-27: Legitimate 2x Bengali reduplication allowed!
            {"name": "legit_reduplication_preserved_asr", "preset": "asr", "raw": "ধীরে ধীরে হেঁটে বারি যাব", "cand": "ধীরে ধীরে হেঁটে বাড়ি যাব।", "conf": 0.55},
            {"name": "legit_reduplication_preserved_calibrated", "preset": "calibrated", "raw": "ধীরে ধীরে হেঁটে বাংলাদেশ যাবো", "cand": "ধীরে ধীরে হেঁটে বাংলাদেশ যাব", "conf": 0.55},
            # 28-33: Script-switch & tag-leak detection + code-mixed preservation
            {"name": "spurious_latin_leak", "preset": "asr", "raw": "আমি আজ সকালে বাড়ি যাব", "cand": "আমি আজ সকালে বাড়ি যাব ok", "conf": 0.50},
            {"name": "spurious_arabic_leak", "preset": "asr", "raw": "আমি আজ সকালে বাড়ি যাব", "cand": "আমি আজ সকালে مرحبا যাব", "conf": 0.50},
            {"name": "spurious_devanagari_leak", "preset": "asr", "raw": "আমি আজ সকালে বাড়ি যাব", "cand": "আমি আজ সকালে नमस्ते যাব", "conf": 0.50},
            {"name": "leaked_mode_tag_fix", "preset": "asr", "raw": "আমি আজ সকালে বাড়ি যাব", "cand": "<fix> আমি আজ সকালে বাড়ি যাব", "conf": 0.50},
            {"name": "leaked_dialect_tag_barishal", "preset": "asr", "raw": "আমি আজ সকালে বাড়ি যাব", "cand": "[Barishal] আমি আজ সকালে বাড়ি যাব", "conf": 0.50},
            {"name": "bengali_replaced_by_digits_only", "preset": "asr", "raw": "আমি বাড়ি যাব", "cand": "123456789012", "conf": 0.50},
            {"name": "codemixed_banglish_allows_latin", "preset": "asr", "raw": "আমার office এ আজকে meeting আচে", "cand": "আমার office এ আজকে meeting আছে", "conf": 0.55},
            {"name": "codemixed_short_latin_pdf_deleted_long_sentence", "preset": "calibrated", "raw": "আজকে সকালে আমরা সবাই মিলে ঢাকার বড় বড় অফিসে গিয়ে একটি জরুরি PDF ফাইল জমা দিয়ে বাড়ি ফিরে আসব", "cand": "আজকে সকালে আমরা সবাই মিলে ঢাকার বড় বড় অফিসে গিয়ে একটি জরুরি ফাইল জমা দিয়ে বাড়ি ফিরে আসব", "conf": 0.50},
            {"name": "codemixed_latin_overwritten_by_bengali", "preset": "asr", "raw": "আজকে সকালে আমরা সবাই মিলে ঢাকার অফিসে গিয়ে PDF ফাইল জমা দেব", "cand": "আজকে সকালে আমরা সবাই মিলে ঢাকার অফিসে গিয়ে পিডিএফ ফাইল জমা দেব", "conf": 0.50},
            {"name": "codemixed_latin_typo_repair_allowed", "preset": "asr", "raw": "আজকের deeliveery-এর সময় সকাল দশটা", "cand": "আজকের delivery-এর সময় সকাল দশটা", "conf": 0.55},
            {"name": "ocr_single_char_latin_glitch_removal_allowed", "preset": "calibrated", "raw": "আজকে সকালে শহরে অsংখ্য মানুষ জড়ো হয়েছে", "cand": "আজকে সকালে শহরে অসংখ্য মানুষ জড়ো হয়েছে", "conf": 0.55},
            # 35-38: Strict edit-ratio rho=0.08 vs relaxed rho=0.22 + length-ratio bounds
            {"name": "edit_ratio_rejected_at_rho_008", "preset": "calibrated", "raw": "আমি আজ সকালে বারি যাব", "cand": "আমি আজ সকালে বাড়ি যাব।", "conf": 0.55},
            {"name": "edit_ratio_accepted_at_rho_022", "preset": "asr", "raw": "আমি আজ সকালে বারি যাব", "cand": "আমি আজ সকালে বাড়ি যাব।", "conf": 0.55},
            {"name": "edit_ratio_accepted_at_rho_008", "preset": "calibrated", "raw": "আমাদের বিদ্যালয়ে আজকে বার্ষিক অনুষ্ঠান হচে", "cand": "আমাদের বিদ্যালয়ে আজকে বার্ষিক অনুষ্ঠান হচ্ছে", "conf": 0.55},
            {"name": "severe_truncation_length_ratio", "preset": "asr", "raw": "আমি আজ সকালে ঢাকা থেকে চট্টগ্রাম যাব", "cand": "আমি আজ ঢাকা যাব", "conf": 0.50},
            {"name": "severe_expansion_length_ratio", "preset": "asr", "raw": "আমি ঢাকা যাব", "cand": "আমি আজ সকালে ট্রেনে করে ঢাকা শহরে যাব", "conf": 0.50},
        ]
        self.assertGreaterEqual(len(cases), 25)

        js_code = """
import fs from 'node:fs';
import { CalibratedRepairGuard, evaluateRepairGuard } from './web/src/repair_guard.js';

const cases = JSON.parse(fs.readFileSync(0, 'utf8'));
const makeGuard = (preset) => {
  if (preset === 'calibrated') return CalibratedRepairGuard.calibrated();
  if (preset === 'asr') return CalibratedRepairGuard.forAsr();
  if (preset === 'ocr') return CalibratedRepairGuard.forOcr();
  return new CalibratedRepairGuard();
};

const results = cases.map((c) => {
  const g = makeGuard(c.preset);
  let called = 0;
  const dec = g.repair(
    c.raw,
    () => { called += 1; return c.cand; },
    c.conf,
    { forceSense: Boolean(c.force_sense) }
  );
  // Also cross-check functional wrapper evaluateRepairGuard for calibrated preset
  let fnMatch = true;
  if (c.preset === 'calibrated') {
    const fnDec = evaluateRepairGuard(c.raw, c.cand, c.conf, { forceSense: Boolean(c.force_sense) });
    fnMatch = JSON.stringify(fnDec) === JSON.stringify(dec);
  }
  return { dec, called, fnMatch };
});

// Verify invalid guard params throw RangeError
const badConfigs = [
  { confThreshold: -0.1 },
  { confThreshold: 1.5 },
  { maxEditRatio: -0.01 },
  { minLengthRatio: 0.0 },
  { minLengthRatio: 1.5, maxLengthRatio: 1.2 },
  { maxNgramRepeats: 1 },
];
let badRejected = 0;
for (const cfg of badConfigs) {
  try { new CalibratedRepairGuard(cfg); } catch (e) { if (e instanceof RangeError) badRejected += 1; }
}
console.log(JSON.stringify({ results, badRejected, badTotal: badConfigs.length }));
"""
        got = _run_node_json(js_code, cases)
        self.assertEqual(got["badRejected"], got["badTotal"], "All invalid CalibratedRepairGuard configs must throw RangeError")

        def _make_py_guard(preset: str) -> CalibratedRepairGuard:
            if preset == "calibrated":
                return CalibratedRepairGuard(conf_threshold=0.60, max_edit_ratio=0.08)
            if preset == "asr":
                return CalibratedRepairGuard.for_asr()
            if preset == "ocr":
                return CalibratedRepairGuard.for_ocr()
            return CalibratedRepairGuard()

        for c, js_item in zip(cases, got["results"]):
            py_guard = _make_py_guard(c["preset"])
            py_calls = 0

            def _py_fn(_raw: str, _cand: str = c["cand"]) -> str:
                nonlocal py_calls
                py_calls += 1
                return _cand

            py_dec = asdict(
                py_guard.repair(
                    c["raw"],
                    _py_fn,
                    confidence=c["conf"],
                    force_sense=bool(c.get("force_sense", False)),
                )
            )
            js_dec = js_item["dec"]
            self.assertTrue(js_item["fnMatch"], f"evaluateRepairGuard diverged from CalibratedRepairGuard in {c['name']}")
            self.assertEqual(js_item["called"], py_calls, f"Bypass call-count mismatch in {c['name']}")
            self.assertEqual(js_dec, py_dec, f"Decision mismatch in {c['name']}:\nPY={py_dec}\nJS={js_dec}")


class TestJsAssetsHygieneAndSync(unittest.TestCase):
    def test_node_syntax_no_emdash_loc_budget_docs_index_and_voice_v2_wavs(self) -> None:
        # 1. Node syntax check on both new modules
        for js_path in (EAR_LM_JS, REPAIR_GUARD_JS):
            self.assertTrue(js_path.is_file(), f"Missing {js_path}")
            chk = subprocess.run(["node", "--check", str(js_path)], capture_output=True, text=True, check=False)
            self.assertEqual(chk.returncode, 0, f"node --check failed for {js_path}: {chk.stderr}")

        # 2. Zero em-dashes across owned files
        for path in (EAR_LM_JS, REPAIR_GUARD_JS, DOCS_INDEX_JSON, Path(__file__).resolve()):
            self.assertNotIn("\u2014", path.read_text(encoding="utf-8"), f"Raw em-dash found in {path}")

        # 3. Ear JS LOC budget (web/src/*ear*.js <= 500 LOC)
        ear_js_files = sorted((REPO_ROOT / "web" / "src").glob("*ear*.js"))
        ear_js_loc = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in ear_js_files)
        self.assertLessEqual(ear_js_loc, 500, f"web/src/*ear*.js exceeded 500 LOC budget: {ear_js_loc}")

        # 4. Docs Portal index includes SHOWCASE_OUTPUTS, RESEARCH_ATLAS, ARCHITECTURE_DEEP_DIVE
        idx = json.loads(DOCS_INDEX_JSON.read_text(encoding="utf-8"))
        paths = {e["path"] for e in idx.get("entries", [])}
        self.assertEqual(idx.get("count"), len(idx.get("entries", [])))
        for required_doc in (
            "docs/SHOWCASE_OUTPUTS.md",
            "docs/RESEARCH_ATLAS.md",
            "docs/ARCHITECTURE_DEEP_DIVE.md",
        ):
            self.assertIn(required_doc, paths, f"Missing {required_doc} in web/assets/docs_index.json")

        # 5. Voice v2 WAV samples sync check (valid 24 kHz mono PCM + referenced in app.js and sw.js)
        samples_dir = REPO_ROOT / "web" / "assets" / "samples"
        app_js = (REPO_ROOT / "web" / "src" / "app.js").read_text(encoding="utf-8")
        sw_js = (REPO_ROOT / "web" / "sw.js").read_text(encoding="utf-8")
        expected_wavs = (
            "voice_v2_bd_female.wav",
            "voice_v2_bd_male.wav",
            "voice_v2_in_female.wav",
            "voice_v2_in_male.wav",
        )
        for name in expected_wavs:
            wp = samples_dir / name
            self.assertTrue(wp.is_file(), f"Missing sample WAV: {wp}")
            self.assertIn(name, app_js, f"{name} missing from web/src/app.js")
            self.assertIn(f"./assets/samples/{name}", sw_js, f"{name} missing from web/sw.js")
            with wave.open(str(wp), "rb") as wf:
                self.assertEqual(wf.getnchannels(), 1)
                self.assertEqual(wf.getsampwidth(), 2)
                self.assertEqual(wf.getframerate(), 24000)
                self.assertGreater(wf.getnframes(), 24000)


if __name__ == "__main__":
    unittest.main()
