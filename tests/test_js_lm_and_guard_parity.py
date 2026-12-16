"""Bit-for-bit Python <-> JavaScript ESM parity tests for CompactBigramLM, ModifiedKneserNeyLM, and CalibratedRepairGuard."""
from __future__ import annotations

from dataclasses import asdict
import importlib.util
import json
import math
from pathlib import Path
import unittest
import wave

from shobdo.kn_lm import ModifiedKneserNeyLM, _bangla_orthography_penalty_per_char, normalize_kn_text, rescore_ctc_nbest_with_kn_lm, tokenize_kn_text
from shobdo.pipeline import CalibratedRepairGuard
from shobdo_ear.lm_rescore import CompactBigramLM, rescore_ctc_beam_hypotheses, tokenize_lm_text
from tests._helpers import EM_DASH, MODELS_DIR, WEB_DIR, run_node_check, run_node_json as _run_node_json

EAR_LM_JSON, EAR_KN3_LM_GZ = MODELS_DIR / "shobdo-ear-lm-v1.json", MODELS_DIR / "shobdo-ear-kn3-lm.json.gz"
EAR_LM_JS, KN_LM_JS, REPAIR_GUARD_JS = WEB_DIR / "src" / "ear_lm.js", WEB_DIR / "src" / "kn_lm.js", WEB_DIR / "src" / "repair_guard.js"
DOCS_INDEX_JSON = WEB_DIR / "assets" / "docs_index.json"


class TestJsEarLmParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lm = CompactBigramLM.load(EAR_LM_JSON)

    def test_compact_bigram_lm_score_tokenize_and_word_log_prob_parity(self) -> None:
        texts = ["", "   । , ! ? - ", "আমি আজ সকালে বাড়ি যাব", "বাড\u09bcি এবং গাড\u09bcি করে যায\u09bc", "এই কাজ করা হয়েছে এবং তা থেকে অনেক মানুষ উপকৃত হবে",
                 "বাংলাদেশ", "অপরিচিতশব্দ৯৯৯", "আজকে office এ নতুন project এর meeting আছে", "We don't need e-mail or Wi-Fi for offline-first v2",
                 "x d a e 1 2 3 k 2026", "constructor toString valueOf hasOwnProperty __proto__", "ঢাকা থেকে চট্টগ্রাম, সকাল ৮:৩০ - ১০০% নিশ্চিত!", "না না না হয় না",
                 "শিক্ষা ও প্রযুক্তির উন্নতির জন্য দেশের প্রতিটি বিদ্যালয়ে নতুন গবেষণাগার স্থাপন করা হবে", "HELLO WORLD DEPLOY SERVER PDF WHATSAPP",
                 "xylophone quasar hyperdimensional", "\n\t  তিনি  করে  নিয়ে  \t\n", "হতে পারে", "২০২৬ সালের ১২ ডিসেম্বর", "ধীরে ধীরে এগিয়ে যেতে হবে"]
        c0 = next(iter(self.lm.bigrams)); w0 = next(iter(self.lm.bigrams[c0]))
        wq = [("ও", None), ("করে", None), ("unseen_oov_xyz", None), ("toString", None), ("constructor", None), ("__proto__", None),
              (w0, c0), ("unseen_oov_xyz", c0), ("ও", "unseen_prev_ctx"), ("unseen_oov_xyz", "unseen_prev_ctx"), ("</s>", c0), ("</s>", "unseen_prev_ctx")]
        js = """import fs from 'node:fs'; import { CompactBigramLM, tokenizeLmText } from './web/src/ear_lm.js';
const req = JSON.parse(fs.readFileSync(0, 'utf8')), lm = CompactBigramLM.fromDict(JSON.parse(fs.readFileSync(req.lm_path, 'utf8')));
console.log(JSON.stringify({ vocab_size: lm.vocabSize, bigram_count: lm.bigramCount, unk_logp: lm.unkLogp, tokens: req.texts.map((t) => tokenizeLmText(t)),
  scores_eos: req.texts.map((t) => lm.score(t, true)), scores_no_eos: req.texts.map((t) => lm.score(t, false)), scores_opts: req.texts.map((t) => lm.score(t, { includeEos: false })), word_probs: req.word_queries.map(([w, p]) => lm.wordLogProb(w, p)) }));"""
        got = _run_node_json(js, {"lm_path": str(EAR_LM_JSON), "texts": texts, "word_queries": wq})
        self.assertTrue((got["vocab_size"], got["bigram_count"]) == (self.lm.vocab_size, self.lm.bigram_count) and abs(got["unk_logp"] - self.lm.unk_logp) <= 1e-12)
        for i, t in enumerate(texts):
            pe, pn = self.lm.score(t, include_eos=True), self.lm.score(t, include_eos=False)
            self.assertTrue(got["tokens"][i] == tokenize_lm_text(t) and abs(got["scores_eos"][i] - pe) <= 1e-9 and abs(got["scores_no_eos"][i] - pn) <= 1e-9 and abs(got["scores_opts"][i] - pn) <= 1e-9)
        for i, (w, p) in enumerate(wq):
            self.assertLessEqual(abs(got["word_probs"][i] - self.lm.word_log_prob(w, p)), 1e-9)

    def test_rescore_ctc_beam_hypotheses_nbest_and_tiebreak_parity(self) -> None:
        cases = [
            {"name": "real_lm", "use_lm": True, "lm_weight": 0.10, "word_bonus": 0.20, "hyps": [["এই কাজ কড়া হইছে", -2.10], ["এই কাজ করা হয়েছে", -2.25], ["এই কাজ কোরা হইছে", -2.50]]},
            {"name": "nfc_dedup", "use_lm": True, "lm_weight": 0.10, "word_bonus": 0.20, "hyps": [["বাড\u09bcি  থেকে  যায\u09bc", -1.80], ["বাড়ি থেকে যায়", -1.80], ["  বাড\u09bcি থেকে যায\u09bc  ", -3.10], ["বাড়ি থেকে যাবে", -1.15]]},
            {"name": "score_tie", "use_lm": True, "lm_weight": 0.0, "word_bonus": 0.50, "hyps": [["এক", -1.00], ["এক দুই", -1.50]]},
            {"name": "lex_tie", "use_lm": False, "lm_weight": 0.10, "word_bonus": 0.20, "hyps": [["কমল", -1.25], ["অমল", -1.25], ["আমল", -1.25], ["zebra", -1.25], ["alpha", -1.25]]},
            {"name": "empty_punct", "use_lm": True, "lm_weight": 0.10, "word_bonus": 0.20, "hyps": [["", -0.50], ["   ", -0.50], ["। , !", -0.40], ["তিনি করে নিয়ে", -1.60]]},
            {"name": "null_lm", "use_lm": False, "lm_weight": 0.25, "word_bonus": 0.30, "hyps": [["এক", -1.00], ["এক দুই তিন", -1.50]]},
            {"name": "banglish", "use_lm": True, "lm_weight": 0.10, "word_bonus": 0.20, "hyps": [["Office এ meeting আছে", -1.70], ["office এ meeting আছে", -1.70], ["OFFICE এ MEETING আছে", -1.90]]},
            {"name": "neg_inf", "use_lm": True, "lm_weight": 0.10, "word_bonus": 0.20, "hyps": [["হতে পারে", "-inf"], ["হতে পারে", -2.30], ["করা হবে", -2.40], ["অসম্ভব", "-inf"]]},
            {"name": "six_way", "use_lm": True, "lm_weight": 0.25, "word_bonus": 0.15, "hyps": [["তিনি এই কাজের জন্য", -3.00], ["তিনি এই কাজের জন্য", -3.40], ["তিনি এই কাযের জন্ন্য", -2.45], ["তা থেকে একটি নতুন", -2.80], ["constructor toString", -2.10], ["একটি নতুন কাজ করা হবে", -3.20]]},
            {"name": "empty", "use_lm": True, "lm_weight": 0.10, "word_bonus": 0.20, "hyps": []},
        ]
        js = """import fs from 'node:fs'; import { CompactBigramLM, rescoreCtcBeamHypotheses } from './web/src/ear_lm.js';
const req = JSON.parse(fs.readFileSync(0, 'utf8')), lm = CompactBigramLM.fromDict(JSON.parse(fs.readFileSync(req.lm_path, 'utf8')));
const dec = (v) => (v === '-inf' ? -Infinity : Number(v)), enc = (v) => (v === -Infinity ? '-inf' : v);
console.log(JSON.stringify(req.cases.map((c) => rescoreCtcBeamHypotheses(c.hyps.map(([h, s]) => [h, dec(s)]), c.use_lm ? lm : null, c.lm_weight, c.word_bonus).map((r) => ({ text: r.text, score: enc(r.score), acoustic_score: enc(r.acoustic_score), lm_score: enc(r.lm_score), word_count: r.word_count })))));"""
        for c, js_ranked in zip(cases, _run_node_json(js, {"lm_path": str(EAR_LM_JSON), "cases": cases})):
            py_ranked = rescore_ctc_beam_hypotheses([(h, (-math.inf if s == "-inf" else float(s))) for h, s in c["hyps"]], self.lm if c["use_lm"] else None, lm_weight=c["lm_weight"], word_bonus=c["word_bonus"])
            self.assertEqual(len(js_ranked), len(py_ranked))
            for pr, jr in zip(py_ranked, js_ranked):
                self.assertEqual((jr["text"], jr["word_count"]), (pr["text"], pr["word_count"]))
                for k in ("score", "acoustic_score", "lm_score"):
                    jv, pv = (-math.inf if jr[k] == "-inf" else float(jr[k])), float(pr[k])
                    self.assertTrue((jv == pv) if math.isinf(pv) else abs(jv - pv) <= 1e-9)


class TestJsRepairGuardParity(unittest.TestCase):
    def test_calibrated_repair_guard_adversarial_parity_and_presets(self) -> None:
        raw_rows = [
            ("empty_raw", "calibrated", "", "বাংলাদেশ", 0.40), ("ws_raw", "calibrated", "   \t\n ", "বাংলাদেশ", 0.40),
            ("empty_rew", "calibrated", "আমি বাড়ি যাব", "", 0.40), ("ws_rew", "calibrated", "আমি বাড়ি যাব", "   ", 0.40),
            ("id_exact", "calibrated", "আমি আজ সকালে বাড়ি যাব", "আমি আজ সকালে বাড়ি যাব", 0.50), ("id_nukta", "calibrated", "আমি আজ বাড\u09bcি যাব", "আমি আজ বাড়ি যাব", 0.50),
            ("byp_065", "calibrated", "আমি আজ সকালে বাড়ি যাব", "হ্যালো ওয়ার্ল্ড", 0.65), ("byp_060", "calibrated", "আমি আজ সকালে বাড়ি যাব", "হ্যালো ওয়ার্ল্ড", 0.60),
            ("byp_ocr", "ocr", "আত্মজীবনী লেখা", "ভুল বাক্য", 0.95), ("byp_asr", "asr", "আমি বাংলায় গান গাই", "ভুল বাক্য", 0.88),
            ("none_conf", "calibrated", "আমি আজ সকালে বাংলাদেশ যাবো", "আমি আজ সকালে বাংলাদেশ যাব", None),
            ("force", "ocr", "বাংলাদেশ সুন্দর দেশ", "কলকাতা শহরের বাজার", 0.99, True),
            ("bad_kar_hi", "calibrated", "\u09bfবাংলাদেশ আজ অনেক এগিয়ে", "বাংলাদেশ আজ অনেক এগিয়ে", 0.99),
            ("bad_has_hi", "ocr", "\u09cdবাংলাদেশ আজ সুন্দর", "বাংলাদেশ আজ সুন্দর", 0.99), ("dbl_has_hi", "asr", "বাংলা\u09cd\u09cdদেশ আজ সুন্দর", "বাংলাদেশ আজ সুন্দর", 0.99),
            ("rew_kar", "asr", "আমি আজ সকালে বাড়ি যাব", "আমি আজ সকালে \u09bfবাড়ি যাব", 0.50), ("dbl_kar", "asr", "সম্মানসূচক ডিগ্রি প্রদান", "সম্মানসুূূক ডিগ্রি প্রদান", 0.50),
            ("dbl_has", "asr", "আমি আজ সকালে বাড়ি যাব", "আমি আজ সকালে ব\u09cd\u09cdাড়ি যাব", 0.50), ("rep4", "asr", "আমি আজ সকালে বাড়ি যাব", "আমি আজ সকালে আআআআ বাড়ি যাব", 0.50),
            ("sub_loop", "asr", "আমি আজ বাংলা শিখি", "আমি আজ বাংলাবাংলাবাংলা শিখি", 0.50), ("w1g", "default", "আমি আজ সকালে বাড়ি যাব", "আমি আজ সকালে বাড়ি যাব যাব যাব", 0.50),
            ("w2g", "default", "আমি আজ বাড়ি যাব", "আমি আজ বাড়ি যাব বাড়ি যাব বাড়ি যাব", 0.50), ("w3g", "default", "আমি আজ সকালে বাড়ি যাব", "আমি আজ সকালে আমি আজ সকালে বাড়ি যাব", 0.50),
            ("w4g", "default", "আমি আজ সকালে বাড়ি যাব", "আমি আজ সকালে বাড়ি আমি আজ সকালে বাড়ি যাব", 0.50),
            ("nonconsec", "default", "আমি আজ বাড়ি যাব", "বাড়ি যাব আমি বাড়ি যাব আজ বাড়ি যাব", 0.50),
            ("redup_asr", "asr", "ধীরে ধীরে হেঁটে বারি যাব", "ধীরে ধীরে হেঁটে বাড়ি যাব।", 0.55), ("redup_cal", "calibrated", "ধীরে ধীরে হেঁটে বাংলাদেশ যাবো", "ধীরে ধীরে হেঁটে বাংলাদেশ যাব", 0.55),
            ("lat_leak", "asr", "আমি আজ সকালে বাড়ি যাব", "আমি আজ সকালে বাড়ি যাব ok", 0.50), ("arab_leak", "asr", "আমি আজ সকালে বাড়ি যাব", "আমি আজ সকালে مرحبا যাব", 0.50),
            ("dev_leak", "asr", "আমি আজ সকালে বাড়ি যাব", "আমি আজ সকালে नमस्ते যাব", 0.50), ("tag_fix", "asr", "আমি আজ সকালে বাড়ি যাব", "<fix> আমি আজ সকালে বাড়ি যাব", 0.50),
            ("tag_bar", "asr", "আমি আজ সকালে বাড়ি যাব", "[Barishal] আমি আজ সকালে বাড়ি যাব", 0.50), ("dig_only", "asr", "আমি বাড়ি যাব", "123456789012", 0.50),
            ("cm_allow", "asr", "আমার office এ আজকে meeting আচে", "আমার office এ আজকে meeting আছে", 0.55),
            ("cm_del", "calibrated", "আজকে সকালে আমরা সবাই মিলে ঢাকার বড় বড় অফিসে গিয়ে একটি জরুরি PDF ফাইল জমা দিয়ে বাড়ি ফিরে আসব", "আজকে সকালে আমরা সবাই মিলে ঢাকার বড় বড় অফিসে গিয়ে একটি জরুরি ফাইল জমা দিয়ে বাড়ি ফিরে আসব", 0.50),
            ("cm_over", "asr", "আজকে সকালে আমরা সবাই মিলে ঢাকার অফিসে গিয়ে PDF ফাইল জমা দেব", "আজকে সকালে আমরা সবাই মিলে ঢাকার অফিসে গিয়ে পিডিএফ ফাইল জমা দেব", 0.50),
            ("cm_typo", "asr", "আজকের deeliveery-এর সময় সকাল দশটা", "আজকের delivery-এর সময় সকাল দশটা", 0.55),
            ("ocr_lat1", "calibrated", "আজকে সকালে শহরে অsংখ্য মানুষ জড়ো হয়েছে", "আজকে সকালে শহরে অসংখ্য মানুষ জড়ো হয়েছে", 0.55),
            ("rho_rej", "calibrated", "আমি আজ সকালে বারি যাব", "আমি আজ সকালে বাড়ি যাব।", 0.55), ("rho_asr", "asr", "আমি আজ সকালে বারি যাব", "আমি আজ সকালে বাড়ি যাব।", 0.55),
            ("rho_acc", "calibrated", "আমাদের বিদ্যালয়ে আজকে বার্ষিক অনুষ্ঠান হচে", "আমাদের বিদ্যালয়ে আজকে বার্ষিক অনুষ্ঠান হচ্ছে", 0.55),
            ("trunc", "asr", "আমি আজ সকালে ঢাকা থেকে চট্টগ্রাম যাব", "আমি আজ ঢাকা যাব", 0.50), ("expand", "asr", "আমি ঢাকা যাব", "আমি আজ সকালে ট্রেনে করে ঢাকা শহরে যাব", 0.50),
        ]
        cases = [{"name": r[0], "preset": r[1], "raw": r[2], "cand": r[3], "conf": r[4], **({"force_sense": r[5]} if len(r) > 5 else {})} for r in raw_rows]
        js = """import fs from 'node:fs'; import { CalibratedRepairGuard, evaluateRepairGuard } from './web/src/repair_guard.js';
const cases = JSON.parse(fs.readFileSync(0, 'utf8'));
const mk = (p) => p === 'calibrated' ? CalibratedRepairGuard.calibrated() : p === 'asr' ? CalibratedRepairGuard.forAsr() : p === 'ocr' ? CalibratedRepairGuard.forOcr() : new CalibratedRepairGuard();
const results = cases.map((c) => { let called = 0; const dec = mk(c.preset).repair(c.raw, () => { called += 1; return c.cand; }, c.conf, { forceSense: Boolean(c.force_sense) });
  return { dec, called, fnMatch: c.preset !== 'calibrated' || JSON.stringify(evaluateRepairGuard(c.raw, c.cand, c.conf, { forceSense: Boolean(c.force_sense) })) === JSON.stringify(dec) }; });
const badConfigs = [{ confThreshold: -0.1 }, { confThreshold: 1.5 }, { maxEditRatio: -0.01 }, { minLengthRatio: 0.0 }, { minLengthRatio: 1.5, maxLengthRatio: 1.2 }, { maxNgramRepeats: 1 }];
let badRejected = 0; for (const cfg of badConfigs) { try { new CalibratedRepairGuard(cfg); } catch (e) { if (e instanceof RangeError) badRejected += 1; } }
console.log(JSON.stringify({ results, badRejected, badTotal: badConfigs.length }));"""
        got = _run_node_json(js, cases)
        self.assertEqual(got["badRejected"], got["badTotal"])
        makers = {"calibrated": lambda: CalibratedRepairGuard(conf_threshold=0.60, max_edit_ratio=0.08), "asr": CalibratedRepairGuard.for_asr, "ocr": CalibratedRepairGuard.for_ocr}
        for c, ji in zip(cases, got["results"]):
            py_cnt = [0]
            py_dec = asdict(makers.get(c["preset"], CalibratedRepairGuard)().repair(c["raw"], lambda _r, _c=c["cand"], _n=py_cnt: (_n.__setitem__(0, _n[0] + 1), _c)[1], confidence=c["conf"], force_sense=bool(c.get("force_sense", False))))
            self.assertTrue(ji["fnMatch"] and ji["called"] == py_cnt[0] and ji["dec"] == py_dec, c["name"])


class TestJsKn3LmParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kn_lm = ModifiedKneserNeyLM.load(EAR_KN3_LM_GZ)

    def test_kn3_gzip_load_scores_oov_orthography_and_proto_safety_parity(self) -> None:
        texts = ["", "   । , ! ? - ", "আমি আজ সকালে বাড়ি যাব", "বাড\u09bcি এবং গাড\u09bcি করে যায\u09bc", "এই কাজ করা হয়েছে এবং তা থেকে অনেক মানুষ উপকৃত হবে",
                 "বাংলাদেশ", "ফ্লেউর্সবন অপরিচিতনামকরণ চাঁদপুরবাসী", "অপরিচিতশব্দ৯৯৯", "আজকে office এ নতুন project এর meeting আছে", "We don't need e-mail or Wi-Fi for offline-first v2",
                 "constructor toString valueOf hasOwnProperty __proto__", "ঢাকা থেকে চট্টগ্রাম, সকাল ৮:৩০ - ১০০% নিশ্চিত!",
                 "শিক্ষা ও প্রযুক্তির উন্নতির জন্য দেশের প্রতিটি বিদ্যালয়ে নতুন গবেষণাগার স্থাপন করা হবে", "ক\u09cd\u09cdষ \u09beভুল \u09cdভুল বাংলা\u09cd ক\u09be\u09bfর ক\u09be\u09cdর ক\u0982\u09cdর", "ধীরে ধীরে এগিয়ে যেতে হবে"]
        ortho = ["", "বাংলাদেশ", "বিজ্ঞান", "ফ্লেউর্সবন", "office", "__proto__", "constructor", "\u09beক", "\u09cdক", "\u0982ক", "বাংলা\u09cd", "\u09cd", "ক\u09cd\u09cdষ", "ক\u09be\u09cdর", "ক\u09be\u09bfর", "ক\u09cd\u09beর", "ক\u0982\u09cdর", "\u09beক\u09cd\u09cd\u09be\u09bf\u09cd"]
        tc, bc = next(iter(self.kn_lm.trigrams)), next(iter(self.kn_lm.bigrams))
        tw, bw = next(iter(self.kn_lm.trigrams[tc])), next(iter(self.kn_lm.bigrams[bc]))
        wq = [(tw, tc[1], tc[0]), ("unseen_oov_xyz", tc[1], tc[0]), (bw, bc, None), ("ফ্লেউর্সবন", bc, "unseen_prev2"), ("ক\u09cd\u09cdষ", None, None),
              ("__proto__", "constructor", "toString"), ("hasOwnProperty", "valueOf", "__proto__"), ("</s>", tc[1], tc[0]), ("</s>", "unseen_ctx", "unseen_ctx2")]
        cw_grid = [0.0, 0.5, 0.7]
        js = """import fs from 'node:fs'; import { CompactBigramLM, ModifiedKneserNeyLM, loadEarLmFromBytes as loadViaEar } from './web/src/ear_lm.js';
import { Char4GramBackoffLM, banglaOrthographyPenaltyPerChar, loadEarLmFromBytes, normalizeKnText, tokenizeKnText } from './web/src/kn_lm.js';
const req = JSON.parse(fs.readFileSync(0, 'utf8')), gz = fs.readFileSync(req.kn3_path), bi = await loadEarLmFromBytes(fs.readFileSync(req.bigram_path));
const lm = await loadEarLmFromBytes(gz), lve = await loadViaEar(gz);
if (!(lm instanceof ModifiedKneserNeyLM) || !(lve instanceof ModifiedKneserNeyLM) || !(lm.charLm instanceof Char4GramBackoffLM) || !(bi instanceof CompactBigramLM)) throw new Error('Wrong LM class');
console.log(JSON.stringify({ vocab_size: lm.vocabSize, bigram_count: lm.bigramCount, trigram_count: lm.trigramCount, char_ngram_count: lm.charNgramCount,
  unk_logp: lm.unkLogp, tail_uni_logp: lm.tailUniLogp, oov_ceil_logp: lm.oovCeilLogp, char_slope: lm.charSlope, default_cw: lm.defaultCharBackoffWeight,
  norm: req.texts.map((t) => normalizeKnText(t)), tokens: req.texts.map((t) => tokenizeKnText(t)), ortho: req.ortho_words.map((w) => banglaOrthographyPenaltyPerChar(w)),
  char_avg4: req.ortho_words.map((w) => lm.charLm.avgWordCharLogProb(w, 4)), char_avg1: req.ortho_words.map((w) => lm.charLm.avgWordCharLogProb(w, 1)),
  by_cw: req.cw_grid.map((cw) => ({ scores_eos: req.texts.map((t) => lm.score(t, true, cw)), scores_no_eos: req.texts.map((t) => lm.score(t, false, cw)),
    word_probs: req.word_queries.map(([w, p1, p2]) => lm.wordLogProb(w, p1, p2, cw)), oov_probs: req.ortho_words.map((w) => lm.oovLogProb(w, cw)) })) }));"""
        got = _run_node_json(js, {"kn3_path": str(EAR_KN3_LM_GZ), "bigram_path": str(EAR_LM_JSON), "texts": texts, "ortho_words": ortho, "word_queries": wq, "cw_grid": cw_grid})
        self.assertEqual((got["vocab_size"], got["bigram_count"], got["trigram_count"], got["char_ngram_count"]), (self.kn_lm.vocab_size, self.kn_lm.bigram_count, self.kn_lm.trigram_count, self.kn_lm.char_ngram_count))
        for jk, pv in (("unk_logp", self.kn_lm.unk_logp), ("tail_uni_logp", self.kn_lm.tail_uni_logp), ("oov_ceil_logp", self.kn_lm.oov_ceil_logp), ("char_slope", self.kn_lm.char_slope), ("default_cw", self.kn_lm.default_char_backoff_weight)):
            self.assertAlmostEqual(got[jk], pv, delta=1e-12)
        for i, t in enumerate(texts):
            self.assertEqual((got["norm"][i], got["tokens"][i]), (normalize_kn_text(t), tokenize_kn_text(t)))
        for i, w in enumerate(ortho):
            self.assertTrue(abs(got["ortho"][i] - _bangla_orthography_penalty_per_char(w)) <= 1e-12 and abs(got["char_avg4"][i] - self.kn_lm.char_lm.avg_word_char_log_prob(w, max_order=4)) <= 1e-12 and abs(got["char_avg1"][i] - self.kn_lm.char_lm.avg_word_char_log_prob(w, max_order=1)) <= 1e-12)
        md = 0.0
        for cw, bkt in zip(cw_grid, got["by_cw"]):
            for i, t in enumerate(texts):
                md = max(md, abs(bkt["scores_eos"][i] - self.kn_lm.score(t, include_eos=True, char_backoff_weight=cw)), abs(bkt["scores_no_eos"][i] - self.kn_lm.score(t, include_eos=False, char_backoff_weight=cw)))
            for i, (w, p1, p2) in enumerate(wq):
                md = max(md, abs(bkt["word_probs"][i] - self.kn_lm.word_log_prob(w, prev=p1, prev2=p2, char_backoff_weight=cw)))
            for i, w in enumerate(ortho):
                md = max(md, abs(bkt["oov_probs"][i] - self.kn_lm.oov_log_prob(w, char_backoff_weight=cw)))
        self.assertLessEqual(md, 1e-12)

    def test_kn3_nbest_rescoring_parity_across_cw_grid(self) -> None:
        base = [
            {"name": "real", "use_lm": True, "lm_weight": 0.20, "word_bonus": 0.15, "hyps": [["এই কাজ কড়া হইছে", -2.10], ["এই কাজ করা হয়েছে", -2.25], ["এই কাজ কোরা হইছে", -2.50]]},
            {"name": "nfc_oov", "use_lm": True, "lm_weight": 0.20, "word_bonus": 0.15, "hyps": [["বাড\u09bcি থেকে ফ্লেউর্সবন যায\u09bc", -1.90], ["বাড়ি থেকে ফ্লেউর্সবন যায়", -1.90], ["বাড়ি থেকে ক\u09cd\u09cdষ\u09be\u09bf যায়", -1.55]]},
            {"name": "proto", "use_lm": True, "lm_weight": 0.20, "word_bonus": 0.15, "hyps": [["__proto__ constructor toString", -2.20], ["hasOwnProperty valueOf", "-inf"], ["hasOwnProperty valueOf", -2.35], ["তিনি এই কাজের জন্য", -2.40]]},
            {"name": "null_lm", "use_lm": False, "lm_weight": 0.20, "word_bonus": 0.15, "hyps": [["কমল", -1.25], ["অমল", -1.25], ["আমল", -1.25]]},
            {"name": "empty", "use_lm": True, "lm_weight": 0.20, "word_bonus": 0.15, "hyps": []},
        ]
        cases = [{**bc, "name": f"{bc['name']}_cw_{cw}", "cw": cw} for cw in (0.0, 0.5, 0.7) for bc in base]
        js = """import fs from 'node:fs'; import { loadEarLmFromBytes, rescoreCtcNbestWithKnLm } from './web/src/kn_lm.js';
const req = JSON.parse(fs.readFileSync(0, 'utf8')), lm = await loadEarLmFromBytes(fs.readFileSync(req.kn3_path));
const dec = (v) => (v === '-inf' ? -Infinity : Number(v)), enc = (v) => (v === -Infinity ? '-inf' : v);
console.log(JSON.stringify(req.cases.map((c) => rescoreCtcNbestWithKnLm(c.hyps.map(([h, s]) => [h, dec(s)]), c.use_lm ? lm : null, c.lm_weight, c.word_bonus, c.cw).map((r) => ({ text: r.text, score: enc(r.score), acoustic_score: enc(r.acoustic_score), lm_score: enc(r.lm_score), word_count: r.word_count, oov_count: r.oov_count })))));"""
        for c, js_ranked in zip(cases, _run_node_json(js, {"kn3_path": str(EAR_KN3_LM_GZ), "cases": cases})):
            py_ranked = rescore_ctc_nbest_with_kn_lm([(h, (-math.inf if s == "-inf" else float(s))) for h, s in c["hyps"]], self.kn_lm if c["use_lm"] else None, lm_weight=c["lm_weight"], word_bonus=c["word_bonus"], char_backoff_weight=c["cw"])
            self.assertEqual(len(js_ranked), len(py_ranked))
            for pr, jr in zip(py_ranked, js_ranked):
                self.assertEqual((jr["text"], jr["word_count"], jr["oov_count"]), (pr["text"], pr["word_count"], pr["oov_count"]))
                for k in ("score", "acoustic_score", "lm_score"):
                    jv, pv = (-math.inf if jr[k] == "-inf" else float(jr[k])), float(pr[k])
                    self.assertTrue((jv == pv) if math.isinf(pv) else abs(jv - pv) <= 1e-12)


class TestSenseActTelemetryParity(unittest.TestCase):
    def test_python_and_js_sense_act_pareto_telemetry_all_10_modes(self) -> None:
        expected = {"<g2p>": (2, 50.0), "<roman>": (2, 50.0), "<norm>": (3, 25.0), "<fix>": (3, 25.0), "<register>": (3, 25.0), "<en>": (3, 25.0), "<dialect>": (4, 0.0), "<bn>": (4, 0.0), "<mix>": (4, 0.0), "<punct>": (4, 0.0)}
        js = """import fs from 'node:fs'; import { ShobdoSenseEngine } from './web/src/onnx_sense.js';
const req = JSON.parse(fs.readFileSync(0, 'utf8')), pieces = ['<pad>', '</s>', '<unk>', '\\u2581শব্দ'];
globalThis.window = { ort: { Tensor: class Tensor { constructor(t, d, dims) { this.type = t; this.data = d; this.dims = dims; } } } };
const eng = new ShobdoSenseEngine('./models');
eng.meta = { config: { max_src_len: 64, max_tgt_len: 16, enc_loops: 4, dec_layers: 1, dec_n_heads: 2, dec_d_kv: 4, pad_id: 0, bos_id: 0, eos_id: 1 }, frontend: { version: 2 } };
eng.tok = { pieces };
eng.encSession = { async run(f) { const s = f.src_ids.dims[1], z = new window.ort.Tensor('float32', new Float32Array(2 * s * 4), [1, 2, s, 4]); return { cross_k_0: z, cross_v_0: z }; } };
eng.decSession = { async run(f) { const st = Number(f.step_pos.data[0]), lg = new Float32Array(pieces.length).fill(-10); lg[st === 0 ? 3 : 1] = 10; const p = f.past_k_0.dims[2], pr = new window.ort.Tensor('float32', new Float32Array(2 * (p + 1) * 4), [1, 2, p + 1, 4]); return { logits: new window.ort.Tensor('float32', lg, [1, pieces.length]), present_k_0: pr, present_v_0: pr }; } };
const out = {}; for (const m of req.modes) { const r = await eng.run('shobdo', m, { beamSize: 1 }); out[m] = { output: r.output, encLoops: r.encLoops, recommendedExitLoop: r.recommendedExitLoop, estimatedFlopsSavedPct: r.estimatedFlopsSavedPct, encodeMs: r.encodeMs, decodeMs: r.decodeMs }; }
console.log(JSON.stringify(out));"""
        js_out = _run_node_json(js, {"modes": list(expected.keys())})
        for mode, (rl, spct) in expected.items():
            it = js_out[mode]
            self.assertTrue((it["output"], it["encLoops"], it["recommendedExitLoop"]) == ("শব্দ", 4, rl) and abs(it["estimatedFlopsSavedPct"] - spct) <= 1e-9 and it["encodeMs"] >= 0.0 and it["decodeMs"] >= 0.0)
        if importlib.util.find_spec("numpy") is None:
            return
        import numpy as np
        from shobdo import SenseONNX
        pieces = ["<pad>", "</s>", "<unk>", "\u2581শব্দ"]
        class _Enc:
            def run(self, _o, feed): return [np.zeros((1, 2, feed["src_ids"].shape[1], 4), dtype=np.float32) for _ in range(2)]
        class _Dec:
            def run(self, _o, feed):
                b, lg, pr = feed["token_id"].shape[0], np.full((feed["token_id"].shape[0], len(pieces)), -10.0, dtype=np.float32), np.zeros((feed["token_id"].shape[0], 2, feed["past_k_0"].shape[2] + 1, 4), dtype=np.float32)
                lg[:, 3 if int(feed["step_pos"][0]) == 0 else 1] = 10.0
                return [lg, pr, pr]
        s = SenseONNX.__new__(SenseONNX)
        s.meta, s.frontend_schema, s.tok, s.enc, s.dec, s.last_telemetry = {"config": {"max_src_len": 64, "max_tgt_len": 16, "enc_loops": 4, "dec_layers": 1, "dec_n_heads": 2, "dec_d_kv": 4, "pad_id": 0, "bos_id": 0, "eos_id": 1}, "frontend": {"version": 2}}, 2, {"pieces": pieces}, _Enc(), _Dec(), None
        for mode, (rl, spct) in expected.items():
            det, det_b = s.run_with_details("shobdo", mode=mode, beam_size=1), s.run_with_details("shobdo", mode=mode, beam_size=2)
            self.assertTrue((det["text"], det["mode"], det["enc_loops"], det["recommended_exit_loop"], det_b["recommended_exit_loop"]) == ("শব্দ", mode, 4, rl, rl)
                            and abs(det["estimated_flops_saved_pct"] - spct) <= 1e-9 and abs(det_b["estimated_flops_saved_pct"] - spct) <= 1e-9 and det["encode_ms"] >= 0.0 and det["decode_ms"] >= 0.0)


class TestJsAssetsHygieneAndSync(unittest.TestCase):
    def test_node_syntax_no_emdash_loc_budget_docs_index_and_voice_v2_wavs(self) -> None:
        for jp in (EAR_LM_JS, KN_LM_JS, REPAIR_GUARD_JS):
            self.assertTrue(jp.is_file() and run_node_check(jp).returncode == 0)
        for p in (EAR_LM_JS, KN_LM_JS, REPAIR_GUARD_JS, DOCS_INDEX_JSON, Path(__file__).resolve()):
            self.assertNotIn(EM_DASH, p.read_text(encoding="utf-8"))
        ear_js = [p for p in (WEB_DIR / "src").glob("*ear*.js") if p.name != "onnx_clear.js"]
        self.assertLessEqual(sum(len(p.read_text(encoding="utf-8").splitlines()) for p in ear_js), 500)
        idx = json.loads(DOCS_INDEX_JSON.read_text(encoding="utf-8"))
        paths = {e["path"] for e in idx.get("entries", [])}
        self.assertTrue(idx.get("count") == len(idx.get("entries", [])) and {"docs/SHOWCASE_OUTPUTS.md", "docs/RESEARCH_ATLAS.md", "docs/ARCHITECTURE_DEEP_DIVE.md"} <= paths)
        app_js, sw_js = (WEB_DIR / "src" / "app.js").read_text(encoding="utf-8"), (WEB_DIR / "sw.js").read_text(encoding="utf-8")
        for name in ("voice_v2_bd_female.wav", "voice_v2_bd_male.wav", "voice_v2_in_female.wav", "voice_v2_in_male.wav"):
            wp = WEB_DIR / "assets" / "samples" / name
            self.assertTrue(wp.is_file() and name in app_js and f"./assets/samples/{name}" in sw_js)
            with wave.open(str(wp), "rb") as wf:
                self.assertTrue((wf.getnchannels(), wf.getsampwidth(), wf.getframerate()) == (1, 2, 24000) and wf.getnframes() > 24000)


if __name__ == "__main__":
    unittest.main()
