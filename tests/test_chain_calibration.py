"""Unit tests for calibrated selective edit-guarded cross-modal repair (EXP-CHAIN-001)."""
from __future__ import annotations

import ast
import importlib
import math
from pathlib import Path
import py_compile
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests._helpers import EM_DASH, REPO_ROOT, probs_to_logp, strict_json_loads

CAL_SCRIPT = REPO_ROOT / "scripts" / "colab_exp_chain_calibration.py"
INTRA_REPO_ROOTS = frozenset({"shobdo", "shobdo_voice", "shobdo_sense", "shobdo_ear", "shobdo_read", "shobdo_norm", "shobdo_interp", "scripts", "bench"})


class TestCtcConfidenceMetrics(unittest.TestCase):
    def test_reexports_match_frontend_decoders(self) -> None:
        from shobdo_ear.decode import ctc_greedy_decode, ctc_prefix_beam_decode
        from shobdo_ear.frontend import ctc_greedy_decode as fg_greedy, ctc_prefix_beam_decode as fg_beam
        self.assertTrue(ctc_greedy_decode is fg_greedy and ctc_prefix_beam_decode is fg_beam)

    def test_spiky_high_conf_vs_uncertain_and_span_peak_collapse(self) -> None:
        from shobdo_ear.decode import ctc_confidence_metrics

        spiky_lp = probs_to_logp([[0.98, 0.005, 0.005, 0.005, 0.005], [0.01, 0.96, 0.01, 0.01, 0.01], [0.98, 0.005, 0.005, 0.005, 0.005], [0.01, 0.94, 0.02, 0.02, 0.01], [0.20, 0.05, 0.60, 0.10, 0.05], [0.02, 0.01, 0.95, 0.01, 0.01], [0.97, 0.01, 0.01, 0.005, 0.005]])
        hi = ctc_confidence_metrics(spiky_lp, blank_id=0, temperature=1.0)
        self.assertEqual((hi["num_frames"], hi["num_emitted_spans"]), (7, 3))
        self.assertAlmostEqual(hi["blank_ratio"], 3.0 / 7.0, places=5); self.assertAlmostEqual(hi["mean_nonblank_prob"], (0.96 + 0.94 + 0.95) / 3.0, places=4); self.assertAlmostEqual(hi["min_span_prob"], 0.94, places=4)
        self.assertTrue(hi["mean_frame_entropy"] < 0.35 and 0.86 < hi["calibrated_confidence"] <= 1.0)

        crisp = ctc_confidence_metrics(probs_to_logp([[0.98, 0.005, 0.005, 0.005, 0.005], [0.01, 0.96, 0.01, 0.01, 0.01], [0.01, 0.01, 0.96, 0.01, 0.01]]))
        self.assertTrue(crisp["mean_frame_entropy"] < 0.20 and crisp["calibrated_confidence"] > 0.92)
        self.assertEqual(hi, ctc_confidence_metrics([[v + 9.25 for v in row] for row in spiky_lp], blank_id=0, temperature=1.0))

        mid = ctc_confidence_metrics(probs_to_logp([[0.98, 0.005, 0.005, 0.005, 0.005], [0.01, 0.96, 0.01, 0.01, 0.01], [0.25, 0.15, 0.35, 0.15, 0.10], [0.98, 0.005, 0.005, 0.005, 0.005]]))
        self.assertAlmostEqual(mid["min_span_prob"], 0.35, places=4); self.assertLess(mid["calibrated_confidence"], hi["calibrated_confidence"])
        unif_row = [0.1 - 1e-4, 0.1 + 1e-4] + [0.1] * 8
        unif = ctc_confidence_metrics(probs_to_logp([unif_row] * 4))
        self.assertTrue(unif["mean_frame_entropy"] > 0.99 and unif["calibrated_confidence"] < 0.10)

    def test_temperature_scaling_and_edge_cases(self) -> None:
        from shobdo_ear.decode import ctc_confidence_metrics

        lp = probs_to_logp([[0.95, 0.02, 0.02, 0.01], [0.05, 0.85, 0.07, 0.03], [0.05, 0.04, 0.82, 0.09]])
        sharp, base, soft = (ctc_confidence_metrics(lp, temperature=t) for t in (0.5, 1.0, 2.0))
        self.assertTrue(sharp["mean_nonblank_prob"] > base["mean_nonblank_prob"] > soft["mean_nonblank_prob"])
        self.assertTrue(sharp["mean_frame_entropy"] < base["mean_frame_entropy"] < soft["mean_frame_entropy"])
        self.assertTrue(sharp["calibrated_confidence"] > base["calibrated_confidence"] > soft["calibrated_confidence"])

        empty = ctc_confidence_metrics([])
        self.assertEqual((empty["num_frames"], empty["num_emitted_spans"], empty["blank_ratio"], empty["calibrated_confidence"]), (0, 0, 1.0, 0.0))
        all_blank = ctc_confidence_metrics(probs_to_logp([[0.99, 0.005, 0.005]] * 5))
        self.assertTrue((all_blank["blank_ratio"], all_blank["num_emitted_spans"], all_blank["calibrated_confidence"]) == (1.0, 0, 0.0) and all_blank["mean_frame_entropy"] < 0.10)

        class _FakeArray:
            def tolist(self): return [[0.0, -math.inf, -5.0], [-5.0, -math.inf, 0.0]]
        masked = ctc_confidence_metrics(_FakeArray(), blank_id=2)
        self.assertEqual(masked["num_emitted_spans"], 1); self.assertAlmostEqual(masked["blank_ratio"], 0.5, places=4); self.assertGreater(masked["calibrated_confidence"], 0.95)
        for kwargs in ({"temperature": 0.0}, {"temperature": -1.0}, {"blank_id": -1}):
            with self.assertRaises(ValueError): ctc_confidence_metrics(lp, **kwargs)


class TestCalibratedRepairGuard(unittest.TestCase):
    def test_high_confidence_bypass_and_malformed_nfc_override(self) -> None:
        from shobdo.pipeline import CalibratedRepairGuard

        guard = CalibratedRepairGuard.for_ocr(conf_threshold=0.92, max_edit_ratio=0.18); calls: list[str] = []
        dec_hi = guard.repair("আমি আজ সকালে বাড়ি যাব", lambda txt: (calls.append(txt), txt + "।")[1], confidence=0.96)
        self.assertEqual((dec_hi.bypassed, dec_hi.reason, dec_hi.text, calls), (True, "high_confidence_bypass", "আমি আজ সকালে বাড়ি যাব", []))
        dec_nfc = guard.repair("\u09bfবাংলাদেশ", lambda _t: "বাংলাদেশ", confidence=0.99)
        self.assertEqual((dec_nfc.bypassed, dec_nfc.accepted, dec_nfc.text), (False, True, "বাংলাদেশ"))

    def test_accepts_surgical_bengali_nukta_spelling_fix_and_reduplication(self) -> None:
        from shobdo.pipeline import CalibratedRepairGuard

        guard = CalibratedRepairGuard.for_asr(conf_threshold=0.85, max_edit_ratio=0.22)
        dec = guard.repair("আমি আজ সকালে বারি যাব", lambda _t: "আমি আজ সকালে বাড়ি যাব।", confidence=0.72)
        self.assertTrue((dec.bypassed, dec.accepted, dec.reason, dec.text) == (False, True, "accepted", "আমি আজ সকালে বাড়ি যাব।") and dec.edit_ratio <= 0.15)
        dec_red = guard.repair("ধীরে ধীরে হেঁটে বারি যাব", lambda _t: "ধীরে ধীরে হেঁটে বাড়ি যাব।", confidence=0.70)
        self.assertEqual((dec_red.accepted, dec_red.text), (True, "ধীরে ধীরে হেঁটে বাড়ি যাব।"))

    def test_rejects_hallucination_loops_excessive_edits_truncation_and_script_switches(self) -> None:
        from shobdo.pipeline import CalibratedRepairGuard

        guard, raw = CalibratedRepairGuard(conf_threshold=0.90, max_edit_ratio=0.20), "আমি আজ সকালে বাড়ি যাব"
        for src, cand, conf, reason in (
            (raw, "আমি আজ সকালে বাড়ি যাব যাব যাব", 0.65, "degenerate_repetition"),
            (raw, "আমি আজ বাড়ি যাব বাড়ি যাব বাড়ি যাব", 0.65, "degenerate_repetition"),
            ("সম্মানসূচক ডিগ্রি প্রদান", "সম্মানসুূূক ডিগ্রি প্রদান", 0.65, "degenerate_repetition"),
            ("বাংলাদেশ সুন্দর দেশ", "কলকাতা শহরের বাজার", 0.65, "edit_ratio_exceeded"),
            ("আমি আজ সকালে ঢাকা থেকে চট্টগ্রাম যাব", "আমি আজ ঢাকা যাব", 0.65, "length_ratio_out_of_bounds"),
            (raw, "আমি আজ সকালে বাড়ি যাব Hello", 0.65, "spurious_script_switch"),
            (raw, "[Sylhet] আমি আজ সকালে বাড়ি যাব", 0.65, "spurious_script_switch"),
            ("আজকে সকালে আমরা সবাই মিলে ঢাকার বড় বড় অফিসে গিয়ে একটি জরুরি PDF ফাইল জমা দিয়ে বাড়ি ফিরে আসব", "আজকে সকালে আমরা সবাই মিলে ঢাকার বড় বড় অফিসে গিয়ে একটি জরুরি ফাইল জমা দিয়ে বাড়ি ফিরে আসব", 0.50, "latin_token_deleted"),
        ):
            dec = guard.repair(src, lambda _t, c=cand: c, confidence=conf)
            self.assertEqual((dec.accepted, dec.reason, dec.text), (False, reason, src))
        mix_fix = "আমার office-এ আজকে meeting আছে"
        dec_mix = guard.repair("আমার office-এ আজকে meeting আচে", lambda _t: mix_fix, confidence=0.72)
        self.assertEqual((dec_mix.accepted, dec_mix.text), (True, mix_fix))


class TestShobdoPipelineWithRepairGuard(unittest.TestCase):
    def test_speech_to_speech_and_image_to_speech_guard_integration(self) -> None:
        from shobdo.pipeline import CalibratedRepairGuard, ShobdoPipeline

        class _V:
            def __init__(self): self.spoken = []
            def speak(self, text, voice="female", speed=1.0): self.spoken.append(text); return [0.0, 0.1, -0.1], 24000
        class _S:
            def __init__(self, table): self._table, self.calls = table, []
            def run(self, text, mode="<fix>"): self.calls.append((text, mode)); return self._table.get(text, text)
        class _E:
            def __init__(self, text, conf=None): self._text, self.last_confidence = text, conf
            def transcribe(self, _pcm, sample_rate=16000): return self._text
        class _R:
            def __init__(self, lines): self._lines = lines
            def read_image(self, _img): return list(self._lines)

        asr_guard = CalibratedRepairGuard.for_asr(conf_threshold=0.85, max_edit_ratio=0.22)
        s_hi, v_hi = _S({"আমি বাংলায় গান গাই": "হ্যালো ওয়ার্ল্ড"}), _V()
        res_hi = ShobdoPipeline(voice=v_hi, sense=s_hi, ear=_E("আমি বাংলায় গান গাই", conf=0.93), repair_guard=asr_guard).speech_to_speech([0.0] * 320, sense_mode="<fix>")
        self.assertEqual((s_hi.calls, res_hi["sense_text"], res_hi["repair_decision"]["bypassed"]), ([], "আমি বাংলায় গান গাই", True))

        s_ok, v_ok = _S({"আমি আজ সকালে বারি যাব": "আমি আজ সকালে বাড়ি যাব।"}), _V()
        res_ok = ShobdoPipeline(voice=v_ok, sense=s_ok, ear=_E("আমি আজ সকালে বারি যাব", conf=0.71)).speech_to_speech([0.0] * 320, sense_mode="<fix>", repair_guard=asr_guard)
        self.assertEqual((len(s_ok.calls), res_ok["sense_text"], res_ok["repair_decision"]["accepted"]), (1, "আমি আজ সকালে বাড়ি যাব।", True))

        s_bad, v_bad = _S({"আমি আজ সকালে বারি যাব": "আমি আজ সকালে যাব যাব যাব যাব"}), _V()
        res_bad = ShobdoPipeline(voice=v_bad, sense=s_bad, ear=_E("আমি আজ সকালে বারি যাব")).speech_to_speech([0.0] * 320, sense_mode="<fix>", repair_guard=asr_guard, ear_confidence=0.62)
        self.assertEqual((len(s_bad.calls), res_bad["sense_text"], v_bad.spoken, res_bad["repair_decision"]["reason"]), (1, "আমি আজ সকালে বারি যাব", ["আমি আজ সকালে বারি যাব"], "degenerate_repetition"))

        ocr_guard = CalibratedRepairGuard.for_ocr(conf_threshold=0.92, max_edit_ratio=0.18)
        s_ocr = _S({"আত্মজীবনী লেখা": "আত্মজীবনী লেখা", "আহ্মজীবনী ও সাহিত্য": "আত্মজীবনী ও সাহিত্য", "হজম করা সহজ": "completely hallucinated english"})
        read_mock = _R([{"text": "আত্মজীবনী লেখা", "conf": 0.98}, {"text": "আহ্মজীবনী ও সাহিত্য", "conf": 0.80}, {"text": "হজম করা সহজ", "conf": 0.78}])
        res_ocr = ShobdoPipeline(voice=_V(), sense=s_ocr, read=read_mock, repair_guard=ocr_guard).image_to_speech(b"img")
        self.assertEqual(([c[0] for c in s_ocr.calls], res_ocr["text"], len(res_ocr["repair_decisions"]), res_ocr["repair_decisions"][0]["bypassed"], res_ocr["repair_decisions"][1]["accepted"], res_ocr["repair_decisions"][2]["accepted"], res_ocr["repair_decisions"][2]["reason"]), (["আহ্মজীবনী ও সাহিত্য", "হজম করা সহজ"], "আত্মজীবনী লেখা আত্মজীবনী ও সাহিত্য হজম করা সহজ", 3, True, True, False, "spurious_script_switch"))

        s_fs = _S({"বাংলাদেশ সুন্দর দেশ": "কলকাতা শহরের বাজার"})
        res_fs = ShobdoPipeline(voice=_V(), sense=s_fs, read=_R([{"text": "বাংলাদেশ সুন্দর দেশ", "conf": 0.99}])).image_to_speech(b"img", force_sense=True, repair_guard=ocr_guard)
        self.assertEqual((len(s_fs.calls), res_fs["text"], res_fs["repair_decision"]["reason"]), (1, "বাংলাদেশ সুন্দর দেশ", "edit_ratio_exceeded"))


class TestChainCalibrationExperimentRunner(unittest.TestCase):
    def test_py_compile_no_emdash_loc_budget_and_provenance(self) -> None:
        from scripts.verify_provenance import verify_registry_and_ast

        with tempfile.TemporaryDirectory() as tmp:
            for p in (REPO_ROOT / "shobdo_ear" / "decode.py", REPO_ROOT / "shobdo" / "pipeline.py", CAL_SCRIPT, Path(__file__).resolve()):
                self.assertTrue(p.is_file(), f"Missing {p}")
                src = p.read_text(encoding="utf-8"); self.assertNotIn(EM_DASH, src, f"Raw em-dash in {p}")
                ast.parse(src, filename=str(p)); py_compile.compile(str(p), cfile=str(Path(tmp) / f"{p.stem}.pyc"), doraise=True)
        self.assertLessEqual(len((REPO_ROOT / "shobdo_ear" / "decode.py").read_text(encoding="utf-8").splitlines()), 150)
        self.assertEqual(verify_registry_and_ast(REPO_ROOT)["violations"], [])

        tree = ast.parse(CAL_SCRIPT.read_text(encoding="utf-8"), filename=str(CAL_SCRIPT))
        missing: list[str] = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or not node.module or node.module.split(".")[0] not in INTRA_REPO_ROOTS: continue
            rel = Path(*node.module.split("."))
            if not (REPO_ROOT / f"{rel}.py").is_file() and not (REPO_ROOT / rel / "__init__.py").is_file():
                missing.append(f"missing module {node.module}"); continue
            try: mod = importlib.import_module(node.module)
            except ImportError: mod = None
            for alias in node.names:
                if alias.name != "*" and mod is not None and not hasattr(mod, alias.name): missing.append(f"missing symbol {alias.name!r} in {node.module}")
        self.assertEqual(missing, [], f"Broken intra-repo imports: {missing}")

    def test_cli_dry_run_end_to_end_and_strict_json_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "chain_calibration_v1.json"
            res = subprocess.run([sys.executable, str(CAL_SCRIPT), "--dry-run", "--out", str(out_json), "--bootstrap-resamples", "200"], cwd=REPO_ROOT, capture_output=True, text=True)
            self.assertTrue(res.returncode == 0 and out_json.is_file(), f"--dry-run failed:\n{res.stdout}\n{res.stderr}")
            data = strict_json_loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual((data["experiment_id"], data["dry_run"], data["grid_spec"]["conf_thresholds"], data["grid_spec"]["max_edit_ratios"]), ("EXP-CHAIN-001", True, [0.6, 0.7, 0.8, 0.85, 0.9, 0.92, 0.95], [0.08, 0.12, 0.18, 0.25, 1.0]))
            self.assertTrue(all(data["gates"][gk] for gk in ("strict_json_finite", "grid_complete_35_cells_per_split", "optimal_beats_or_matches_unconditional_all_splits", "optimal_non_degrading_vs_raw_all_splits")))
            for mod_key, split_names in (("ear_to_sense", ("subakko_bd_test", "fleurs_bn_test")), ("read_to_sense", ("printed_multifont", "bengali_ocr_synthetic_test"))):
                mod = data["modalities"][mod_key]; self.assertIn("pooled_optimal", mod)
                for sp_name in split_names:
                    sp = mod["splits"][sp_name]; opt, raw, unc = sp["optimal_guard"], sp["raw"], sp["unconditional_sense_fix"]
                    self.assertTrue((sp["n"], len(sp["grid"])) == (40, 35) and opt["cer_pct"] < raw["cer_pct"] and opt["cer_pct"] < unc["cer_pct"] and opt["bypass_rate_pct"] > 0.0 and opt["rejection_rate_pct"] > 0.0 and opt["amortized_ms_per_item"] < unc["amortized_ms_per_item"])
                    for ci_key in ("optimal_vs_raw_cer_pct", "optimal_vs_raw_wer_pct", "optimal_vs_unconditional_cer_pct", "optimal_vs_unconditional_wer_pct"):
                        ci = sp["paired_bootstrap_ci"][ci_key]
                        self.assertTrue(ci["n"] == 40 and ci["ci_low"] <= ci["ci_high"] and 0.0 <= ci["p_value"] <= 1.0)


if __name__ == "__main__":
    unittest.main()
