"""Unit tests for calibrated selective edit-guarded cross-modal repair (EXP-CHAIN-001)."""

from __future__ import annotations

import ast
import importlib
import json
import math
from pathlib import Path
import py_compile
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CAL_SCRIPT = REPO_ROOT / "scripts" / "colab_exp_chain_calibration.py"
INTRA_REPO_ROOTS = frozenset(
    {
        "shobdo",
        "shobdo_voice",
        "shobdo_sense",
        "shobdo_ear",
        "shobdo_read",
        "shobdo_norm",
        "shobdo_interp",
        "scripts",
        "bench",
    }
)


def _probs_to_log_probs(rows: list[list[float]]) -> list[list[float]]:
    return [[math.log(max(p, 1e-12)) for p in row] for row in rows]


def _resolve_module_file(module_name: str) -> Path | None:
    rel = Path(*module_name.split("."))
    py_file = REPO_ROOT / f"{rel}.py"
    if py_file.is_file():
        return py_file
    pkg_init = REPO_ROOT / rel / "__init__.py"
    if pkg_init.is_file():
        return pkg_init
    return None


class TestCtcConfidenceMetrics(unittest.TestCase):
    def test_reexports_match_frontend_decoders(self) -> None:
        from shobdo_ear.decode import ctc_greedy_decode, ctc_prefix_beam_decode
        from shobdo_ear.frontend import (
            ctc_greedy_decode as fg_greedy,
            ctc_prefix_beam_decode as fg_beam,
        )

        self.assertIs(ctc_greedy_decode, fg_greedy)
        self.assertIs(ctc_prefix_beam_decode, fg_beam)

    def test_spiky_high_conf_vs_uncertain_and_span_peak_collapse(self) -> None:
        from shobdo_ear.decode import ctc_confidence_metrics

        # 5-token vocab (0=<blank>), two spans of token 1 separated by blank + one multi-frame span of token 2
        spiky_lp = _probs_to_log_probs(
            [
                [0.98, 0.005, 0.005, 0.005, 0.005],  # blank
                [0.01, 0.96, 0.01, 0.01, 0.01],      # span 1 (tok 1, peak 0.96)
                [0.98, 0.005, 0.005, 0.005, 0.005],  # blank separates repeated token 1
                [0.01, 0.94, 0.02, 0.02, 0.01],      # span 2 (tok 1, peak 0.94)
                [0.20, 0.05, 0.60, 0.10, 0.05],      # span 3 frame 1 (tok 2, p=0.60)
                [0.02, 0.01, 0.95, 0.01, 0.01],      # span 3 frame 2 (tok 2, peak=0.95)
                [0.97, 0.01, 0.01, 0.005, 0.005],    # blank
            ]
        )
        hi = ctc_confidence_metrics(spiky_lp, blank_id=0, temperature=1.0)
        self.assertEqual(hi["num_frames"], 7)
        self.assertEqual(hi["num_emitted_spans"], 3)
        self.assertAlmostEqual(hi["blank_ratio"], 3.0 / 7.0, places=5)
        self.assertAlmostEqual(hi["mean_nonblank_prob"], (0.96 + 0.94 + 0.95) / 3.0, places=4)
        self.assertAlmostEqual(hi["min_span_prob"], 0.94, places=4)
        self.assertLess(hi["mean_frame_entropy"], 0.35)
        self.assertGreater(hi["calibrated_confidence"], 0.86)
        self.assertLessEqual(hi["calibrated_confidence"], 1.0)

        # Purely crisp frames (no blurry transition) achieve <0.20 entropy and >0.92 calibrated confidence
        crisp = ctc_confidence_metrics(
            _probs_to_log_probs(
                [
                    [0.98, 0.005, 0.005, 0.005, 0.005],
                    [0.01, 0.96, 0.01, 0.01, 0.01],
                    [0.01, 0.01, 0.96, 0.01, 0.01],
                ]
            )
        )
        self.assertLess(crisp["mean_frame_entropy"], 0.20)
        self.assertGreater(crisp["calibrated_confidence"], 0.92)

        # Shift invariance: unnormalized logits (lp + 9.25) yield identical metrics
        shifted_logits = [[v + 9.25 for v in row] for row in spiky_lp]
        hi_shifted = ctc_confidence_metrics(shifted_logits, blank_id=0, temperature=1.0)
        self.assertEqual(hi, hi_shifted)

        # Single weak local token lowers min_span_prob and calibrated_confidence
        mixed_lp = _probs_to_log_probs(
            [
                [0.98, 0.005, 0.005, 0.005, 0.005],
                [0.01, 0.96, 0.01, 0.01, 0.01],
                [0.25, 0.15, 0.35, 0.15, 0.10],  # weak uncertain token 2
                [0.98, 0.005, 0.005, 0.005, 0.005],
            ]
        )
        mid = ctc_confidence_metrics(mixed_lp)
        self.assertAlmostEqual(mid["min_span_prob"], 0.35, places=4)
        self.assertLess(mid["calibrated_confidence"], hi["calibrated_confidence"])

        # Uniform non-blank distribution has normalized entropy near 1.0 and low confidence
        v = 10
        unif_row = [1.0 / v] * v
        unif_row[1] += 1e-4
        unif_row[0] -= 1e-4
        unif = ctc_confidence_metrics(_probs_to_log_probs([unif_row] * 4))
        self.assertGreater(unif["mean_frame_entropy"], 0.99)
        self.assertLess(unif["calibrated_confidence"], 0.10)

    def test_temperature_scaling_and_edge_cases(self) -> None:
        from shobdo_ear.decode import ctc_confidence_metrics

        lp = _probs_to_log_probs(
            [
                [0.95, 0.02, 0.02, 0.01],
                [0.05, 0.85, 0.07, 0.03],
                [0.05, 0.04, 0.82, 0.09],
            ]
        )
        sharp = ctc_confidence_metrics(lp, temperature=0.5)
        base = ctc_confidence_metrics(lp, temperature=1.0)
        soft = ctc_confidence_metrics(lp, temperature=2.0)

        self.assertGreater(sharp["mean_nonblank_prob"], base["mean_nonblank_prob"])
        self.assertGreater(base["mean_nonblank_prob"], soft["mean_nonblank_prob"])
        self.assertLess(sharp["mean_frame_entropy"], base["mean_frame_entropy"])
        self.assertLess(base["mean_frame_entropy"], soft["mean_frame_entropy"])
        self.assertGreater(sharp["calibrated_confidence"], base["calibrated_confidence"])
        self.assertGreater(base["calibrated_confidence"], soft["calibrated_confidence"])

        # Empty input
        empty = ctc_confidence_metrics([])
        self.assertEqual(empty["num_frames"], 0)
        self.assertEqual(empty["num_emitted_spans"], 0)
        self.assertEqual(empty["blank_ratio"], 1.0)
        self.assertEqual(empty["calibrated_confidence"], 0.0)

        # All-blank frames
        all_blank = ctc_confidence_metrics(_probs_to_log_probs([[0.99, 0.005, 0.005]] * 5))
        self.assertEqual(all_blank["blank_ratio"], 1.0)
        self.assertEqual(all_blank["num_emitted_spans"], 0)
        self.assertEqual(all_blank["calibrated_confidence"], 0.0)
        self.assertLess(all_blank["mean_frame_entropy"], 0.10)

        # Array-like .tolist() & -inf masked entries & custom blank_id
        class _FakeArray:
            def tolist(self):
                return [[0.0, -math.inf, -5.0], [-5.0, -math.inf, 0.0]]

        masked = ctc_confidence_metrics(_FakeArray(), blank_id=2)
        self.assertEqual(masked["num_emitted_spans"], 1)
        self.assertAlmostEqual(masked["blank_ratio"], 0.5, places=4)
        self.assertGreater(masked["calibrated_confidence"], 0.95)

        # Invalid args fail loudly
        with self.assertRaises(ValueError):
            ctc_confidence_metrics(lp, temperature=0.0)
        with self.assertRaises(ValueError):
            ctc_confidence_metrics(lp, temperature=-1.0)
        with self.assertRaises(ValueError):
            ctc_confidence_metrics(lp, blank_id=-1)


class TestCalibratedRepairGuard(unittest.TestCase):
    def test_high_confidence_bypass_and_malformed_nfc_override(self) -> None:
        from shobdo.pipeline import CalibratedRepairGuard

        guard = CalibratedRepairGuard.for_ocr(conf_threshold=0.92, max_edit_ratio=0.18)
        calls: list[str] = []

        def _sense(txt: str) -> str:
            calls.append(txt)
            return txt + "।"

        # 1. High-conf valid NFC bypasses Sense at 0 ms overhead
        dec_hi = guard.repair("আমি আজ সকালে বাড়ি যাব", _sense, confidence=0.96)
        self.assertTrue(dec_hi.bypassed)
        self.assertEqual(dec_hi.reason, "high_confidence_bypass")
        self.assertEqual(dec_hi.text, "আমি আজ সকালে বাড়ি যাব")
        self.assertEqual(calls, [])

        # 2. High-conf malformed Bengali NFC (leading vowel-sign kar) STILL invokes Sense
        dec_nfc = guard.repair("\u09bfবাংলাদেশ", lambda _t: "বাংলাদেশ", confidence=0.99)
        self.assertFalse(dec_nfc.bypassed)
        self.assertTrue(dec_nfc.accepted)
        self.assertEqual(dec_nfc.text, "বাংলাদেশ")

    def test_accepts_surgical_bengali_nukta_spelling_fix_and_reduplication(self) -> None:
        from shobdo.pipeline import CalibratedRepairGuard

        guard = CalibratedRepairGuard.for_asr(conf_threshold=0.85, max_edit_ratio=0.22)

        # Nukta + danda fix: "বারি" -> "বাড়ি।" (2 edits / 22 chars = 0.0909 <= 0.22)
        raw = "আমি আজ সকালে বারি যাব"
        fixed = "আমি আজ সকালে বাড়ি যাব।"
        dec = guard.repair(raw, lambda _t: fixed, confidence=0.72)
        self.assertFalse(dec.bypassed)
        self.assertTrue(dec.accepted)
        self.assertEqual(dec.reason, "accepted")
        self.assertEqual(dec.text, fixed)
        self.assertLessEqual(dec.edit_ratio, 0.15)

        # Natural Bengali reduplication ("ধীরে ধীরে") must NOT be rejected as a repetition loop
        raw_red = "ধীরে ধীরে হেঁটে বারি যাব"
        fix_red = "ধীরে ধীরে হেঁটে বাড়ি যাব।"
        dec_red = guard.repair(raw_red, lambda _t: fix_red, confidence=0.70)
        self.assertTrue(dec_red.accepted)
        self.assertEqual(dec_red.text, fix_red)

    def test_rejects_hallucination_loops_excessive_edits_truncation_and_script_switches(self) -> None:
        from shobdo.pipeline import CalibratedRepairGuard

        guard = CalibratedRepairGuard(conf_threshold=0.90, max_edit_ratio=0.20)
        raw = "আমি আজ সকালে বাড়ি যাব"

        # 1. Word unigram 3x loop
        dec_loop1 = guard.repair(raw, lambda _t: "আমি আজ সকালে বাড়ি যাব যাব যাব", confidence=0.65)
        self.assertFalse(dec_loop1.accepted)
        self.assertEqual(dec_loop1.reason, "degenerate_repetition")
        self.assertEqual(dec_loop1.text, raw)

        # 2. Word bigram 3x loop
        dec_loop2 = guard.repair(raw, lambda _t: "আমি আজ বাড়ি যাব বাড়ি যাব বাড়ি যাব", confidence=0.65)
        self.assertFalse(dec_loop2.accepted)
        self.assertEqual(dec_loop2.reason, "degenerate_repetition")
        self.assertEqual(dec_loop2.text, raw)

        # 3. Repeated vowel-sign / subword loop (real Wave C failure mode "সুূূক")
        dec_sub = guard.repair("সম্মানসূচক ডিগ্রি প্রদান", lambda _t: "সম্মানসুূূক ডিগ্রি প্রদান", confidence=0.65)
        self.assertFalse(dec_sub.accepted)
        self.assertEqual(dec_sub.reason, "degenerate_repetition")

        # 4. Excessive Levenshtein edit ratio (same length, completely different sentence)
        dec_ed = guard.repair("বাংলাদেশ সুন্দর দেশ", lambda _t: "কলকাতা শহরের বাজার", confidence=0.65)
        self.assertFalse(dec_ed.accepted)
        self.assertEqual(dec_ed.reason, "edit_ratio_exceeded")
        self.assertEqual(dec_ed.text, "বাংলাদেশ সুন্দর দেশ")

        # 5. Severe truncation (length_ratio < 0.75)
        dec_len = guard.repair("আমি আজ সকালে ঢাকা থেকে চট্টগ্রাম যাব", lambda _t: "আমি আজ ঢাকা যাব", confidence=0.65)
        self.assertFalse(dec_len.accepted)
        self.assertEqual(dec_len.reason, "length_ratio_out_of_bounds")

        # 6. Spurious Latin script switch on pure Bengali raw text
        dec_scr = guard.repair(raw, lambda _t: "আমি আজ সকালে বাড়ি যাব Hello", confidence=0.65)
        self.assertFalse(dec_scr.accepted)
        self.assertEqual(dec_scr.reason, "spurious_script_switch")
        self.assertEqual(dec_scr.text, raw)

        # 7. Leaked mode/region tag
        dec_tag = guard.repair(raw, lambda _t: "[Sylhet] আমি আজ সকালে বাড়ি যাব", confidence=0.65)
        self.assertFalse(dec_tag.accepted)
        self.assertEqual(dec_tag.reason, "spurious_script_switch")

        # 8. Code-mixed input ALLOWS preserving Latin words during surgical fix
        mix_raw = "আমার office-এ আজকে meeting আচে"
        mix_fix = "আমার office-এ আজকে meeting আছে"
        dec_mix = guard.repair(mix_raw, lambda _t: mix_fix, confidence=0.72)
        self.assertTrue(dec_mix.accepted)
        self.assertEqual(dec_mix.text, mix_fix)

        # 9. Code-mixed input REJECTS dropping a short Latin token even inside a long sentence (low edit_ratio)
        long_mix_raw = "আজকে সকালে আমরা সবাই মিলে ঢাকার বড় বড় অফিসে গিয়ে একটি জরুরি PDF ফাইল জমা দিয়ে বাড়ি ফিরে আসব"
        long_mix_drop = "আজকে সকালে আমরা সবাই মিলে ঢাকার বড় বড় অফিসে গিয়ে একটি জরুরি ফাইল জমা দিয়ে বাড়ি ফিরে আসব"
        dec_drop = guard.repair(long_mix_raw, lambda _t: long_mix_drop, confidence=0.50)
        self.assertFalse(dec_drop.accepted)
        self.assertEqual(dec_drop.reason, "latin_token_deleted")
        self.assertEqual(dec_drop.text, long_mix_raw)


class TestShobdoPipelineWithRepairGuard(unittest.TestCase):
    def test_speech_to_speech_and_image_to_speech_guard_integration(self) -> None:
        from shobdo.pipeline import CalibratedRepairGuard, ShobdoPipeline

        class _MockVoice:
            def __init__(self) -> None:
                self.spoken: list[str] = []

            def speak(self, text: str, voice: str = "female", speed: float = 1.0):
                self.spoken.append(text)
                return [0.0, 0.1, -0.1], 24000

        class _MockSense:
            def __init__(self, table: dict[str, str]) -> None:
                self._table = table
                self.calls: list[tuple[str, str]] = []

            def run(self, text: str, mode: str = "<fix>") -> str:
                self.calls.append((text, mode))
                return self._table.get(text, text)

        class _MockEar:
            def __init__(self, text: str, conf: float | None = None) -> None:
                self._text = text
                self.last_confidence = conf

            def transcribe(self, _pcm, sample_rate: int = 16000) -> str:
                return self._text

        class _MockRead:
            def __init__(self, lines: list[dict]) -> None:
                self._lines = lines

            def read_image(self, _img: bytes) -> list[dict]:
                return list(self._lines)

        # 1. Ear->Sense high-confidence bypass (0 Sense calls)
        asr_guard = CalibratedRepairGuard.for_asr(conf_threshold=0.85, max_edit_ratio=0.22)
        s_hi, v_hi = _MockSense({"আমি বাংলায় গান গাই": "হ্যালো ওয়ার্ল্ড"}), _MockVoice()
        res_hi = ShobdoPipeline(
            voice=v_hi, sense=s_hi, ear=_MockEar("আমি বাংলায় গান গাই", conf=0.93), repair_guard=asr_guard
        ).speech_to_speech([0.0] * 320, sense_mode="<fix>")
        self.assertEqual(s_hi.calls, [])
        self.assertEqual(res_hi["sense_text"], "আমি বাংলায় গান গাই")
        self.assertTrue(res_hi["repair_decision"]["bypassed"])

        # 2. Ear->Sense low-confidence surgical fix ACCEPTED
        s_ok, v_ok = _MockSense({"আমি আজ সকালে বারি যাব": "আমি আজ সকালে বাড়ি যাব।"}), _MockVoice()
        res_ok = ShobdoPipeline(
            voice=v_ok, sense=s_ok, ear=_MockEar("আমি আজ সকালে বারি যাব", conf=0.71)
        ).speech_to_speech([0.0] * 320, sense_mode="<fix>", repair_guard=asr_guard)
        self.assertEqual(len(s_ok.calls), 1)
        self.assertEqual(res_ok["sense_text"], "আমি আজ সকালে বাড়ি যাব।")
        self.assertTrue(res_ok["repair_decision"]["accepted"])

        # 3. Ear->Sense low-confidence hallucination loop REJECTED -> raw text spoken
        s_bad, v_bad = _MockSense({"আমি আজ সকালে বারি যাব": "আমি আজ সকালে যাব যাব যাব যাব"}), _MockVoice()
        res_bad = ShobdoPipeline(
            voice=v_bad, sense=s_bad, ear=_MockEar("আমি আজ সকালে বারি যাব")
        ).speech_to_speech([0.0] * 320, sense_mode="<fix>", repair_guard=asr_guard, ear_confidence=0.62)
        self.assertEqual(len(s_bad.calls), 1)
        self.assertEqual(res_bad["sense_text"], "আমি আজ সকালে বারি যাব")
        self.assertEqual(v_bad.spoken, ["আমি আজ সকালে বারি যাব"])
        self.assertEqual(res_bad["repair_decision"]["reason"], "degenerate_repetition")

        # 4. Read->Sense multi-line page: high-conf line bypassed, low-conf surgical fix accepted, bad rewrite rejected
        ocr_guard = CalibratedRepairGuard.for_ocr(conf_threshold=0.92, max_edit_ratio=0.18)
        s_ocr = _MockSense(
            {
                "আত্মজীবনী লেখা": "আত্মজীবনী লেখা",
                "আহ্মজীবনী ও সাহিত্য": "আত্মজীবনী ও সাহিত্য",
                "হজম করা সহজ": "completely hallucinated english",
            }
        )
        v_ocr = _MockVoice()
        read_mock = _MockRead(
            [
                {"text": "আত্মজীবনী লেখা", "conf": 0.98},
                {"text": "আহ্মজীবনী ও সাহিত্য", "conf": 0.80},
                {"text": "হজম করা সহজ", "conf": 0.78},
            ]
        )
        res_ocr = ShobdoPipeline(voice=v_ocr, sense=s_ocr, read=read_mock, repair_guard=ocr_guard).image_to_speech(b"img")
        # Only lines 2 and 3 invoked Sense; line 1 bypassed at 0 ms!
        self.assertEqual([c[0] for c in s_ocr.calls], ["আহ্মজীবনী ও সাহিত্য", "হজম করা সহজ"])
        self.assertEqual(res_ocr["text"], "আত্মজীবনী লেখা আত্মজীবনী ও সাহিত্য হজম করা সহজ")
        self.assertEqual(len(res_ocr["repair_decisions"]), 3)
        self.assertTrue(res_ocr["repair_decisions"][0]["bypassed"])
        self.assertTrue(res_ocr["repair_decisions"][1]["accepted"])
        self.assertFalse(res_ocr["repair_decisions"][2]["accepted"])
        self.assertEqual(res_ocr["repair_decisions"][2]["reason"], "spurious_script_switch")

        # 5. force_sense=True with repair_guard still enforces edit-ratio safety guardrail
        s_fs, v_fs = _MockSense({"বাংলাদেশ সুন্দর দেশ": "কলকাতা শহরের বাজার"}), _MockVoice()
        res_fs = ShobdoPipeline(
            voice=v_fs, sense=s_fs, read=_MockRead([{"text": "বাংলাদেশ সুন্দর দেশ", "conf": 0.99}])
        ).image_to_speech(b"img", force_sense=True, repair_guard=ocr_guard)
        self.assertEqual(len(s_fs.calls), 1)
        self.assertEqual(res_fs["text"], "বাংলাদেশ সুন্দর দেশ")
        self.assertEqual(res_fs["repair_decision"]["reason"], "edit_ratio_exceeded")


class TestChainCalibrationExperimentRunner(unittest.TestCase):
    def test_py_compile_no_emdash_loc_budget_and_provenance(self) -> None:
        from scripts.verify_provenance import verify_registry_and_ast

        owned = (
            REPO_ROOT / "shobdo_ear" / "decode.py",
            REPO_ROOT / "shobdo" / "pipeline.py",
            CAL_SCRIPT,
            Path(__file__).resolve(),
        )
        with tempfile.TemporaryDirectory() as tmp:
            for p in owned:
                self.assertTrue(p.is_file(), f"Missing file {p}")
                src = p.read_text(encoding="utf-8")
                self.assertNotIn("\u2014", src, f"Raw em-dash found in {p}")
                ast.parse(src, filename=str(p))
                py_compile.compile(str(p), cfile=str(Path(tmp) / f"{p.stem}.pyc"), doraise=True)

        # Verify shobdo_ear/decode.py stays compact (<150 LOC)
        decode_loc = len((REPO_ROOT / "shobdo_ear" / "decode.py").read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(decode_loc, 150, f"shobdo_ear/decode.py exceeded compact 150 LOC target: {decode_loc}")

        # Verify zero provenance violations across repo
        prov = verify_registry_and_ast(REPO_ROOT)
        self.assertEqual(prov["violations"], [], f"Provenance violations: {prov['violations']}")

        # Verify all intra-repo imports inside scripts/colab_exp_chain_calibration.py resolve cleanly
        tree = ast.parse(CAL_SCRIPT.read_text(encoding="utf-8"), filename=str(CAL_SCRIPT))
        missing: list[str] = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or not node.module:
                continue
            if node.module.split(".")[0] not in INTRA_REPO_ROOTS:
                continue
            mod_file = _resolve_module_file(node.module)
            if mod_file is None:
                missing.append(f"missing module {node.module}")
                continue
            try:
                mod = importlib.import_module(node.module)
            except ImportError:
                mod = None
            for alias in node.names:
                if alias.name == "*":
                    continue
                if mod is not None and not hasattr(mod, alias.name):
                    missing.append(f"missing symbol {alias.name!r} in {node.module}")
        self.assertEqual(missing, [], f"Broken intra-repo imports: {missing}")

    def test_cli_dry_run_end_to_end_and_strict_json_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "chain_calibration_v1.json"
            res = subprocess.run(
                [
                    sys.executable,
                    str(CAL_SCRIPT),
                    "--dry-run",
                    "--out",
                    str(out_json),
                    "--bootstrap-resamples",
                    "200",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, f"--dry-run failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
            self.assertTrue(out_json.is_file())

            raw_text = out_json.read_text(encoding="utf-8")
            data = json.loads(raw_text)
            # Re-dump with allow_nan=False to verify strict JSON compliance
            json.dumps(data, allow_nan=False)

            self.assertEqual(data["experiment_id"], "EXP-CHAIN-001")
            self.assertTrue(data["dry_run"])
            self.assertEqual(data["grid_spec"]["conf_thresholds"], [0.6, 0.7, 0.8, 0.85, 0.9, 0.92, 0.95])
            self.assertEqual(data["grid_spec"]["max_edit_ratios"], [0.08, 0.12, 0.18, 0.25, 1.0])
            self.assertTrue(data["gates"]["strict_json_finite"])
            self.assertTrue(data["gates"]["grid_complete_35_cells_per_split"])
            self.assertTrue(data["gates"]["optimal_beats_or_matches_unconditional_all_splits"])
            self.assertTrue(data["gates"]["optimal_non_degrading_vs_raw_all_splits"])

            expected_splits = {
                "ear_to_sense": ("subakko_bd_test", "fleurs_bn_test"),
                "read_to_sense": ("printed_multifont", "bengali_ocr_synthetic_test"),
            }
            for mod_key, split_names in expected_splits.items():
                mod = data["modalities"][mod_key]
                self.assertIn("pooled_optimal", mod)
                for sp_name in split_names:
                    sp = mod["splits"][sp_name]
                    self.assertEqual(sp["n"], 40)
                    self.assertEqual(len(sp["grid"]), 35)
                    opt = sp["optimal_guard"]
                    raw = sp["raw"]
                    unc = sp["unconditional_sense_fix"]
                    # Optimal CalibratedRepairGuard strictly improves over both Raw and Unconditional in dry-run
                    self.assertLess(opt["cer_pct"], raw["cer_pct"], f"{mod_key}/{sp_name} opt CER did not beat raw")
                    self.assertLess(opt["cer_pct"], unc["cer_pct"], f"{mod_key}/{sp_name} opt CER did not beat uncond")
                    self.assertGreater(opt["bypass_rate_pct"], 0.0)
                    self.assertGreater(opt["rejection_rate_pct"], 0.0)
                    self.assertLess(opt["amortized_ms_per_item"], unc["amortized_ms_per_item"])
                    # Paired bootstrap 95% CIs populated cleanly
                    for ci_key in (
                        "optimal_vs_raw_cer_pct",
                        "optimal_vs_raw_wer_pct",
                        "optimal_vs_unconditional_cer_pct",
                        "optimal_vs_unconditional_wer_pct",
                    ):
                        ci = sp["paired_bootstrap_ci"][ci_key]
                        self.assertEqual(ci["n"], 40)
                        self.assertLessEqual(ci["ci_low"], ci["ci_high"])
                        self.assertGreaterEqual(ci["p_value"], 0.0)
                        self.assertLessEqual(ci["p_value"], 1.0)


if __name__ == "__main__":
    unittest.main()
