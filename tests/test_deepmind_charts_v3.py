"""Comprehensive pure-stdlib tests for DeepMind / ICLR-Spotlight SVG generators #30 & #31."""
from __future__ import annotations

import ast
import copy
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

from tests._helpers import EM_DASH, REPO_ROOT

SOTA_MODULE_PATH = REPO_ROOT / "scripts" / "reporting" / "charts" / "sota_pareto.py"
CAUSAL_MODULE_PATH = REPO_ROOT / "scripts" / "reporting" / "charts" / "causal_interp.py"
SOTA_EXP_SCRIPT = REPO_ROOT / "scripts" / "colab_exp_sota_baselines.py"
CAUSAL_EXP_SCRIPT = REPO_ROOT / "scripts" / "colab_exp_causal_interp.py"
_BAD_TOKEN_RE = re.compile(r"(?:\bNaN\b|\bundefined\b|\bInfinity\b|\bn/a\b|\bpending\b)", re.IGNORECASE)
_UNESCAPED_AMP_RE = re.compile(r"&(?!(?:amp|lt|gt|quot|apos|#\d+|#x[0-9a-fA-F]+);)")


def _assert_svg_hygiene(tc: unittest.TestCase, svg: str, *, label: str) -> ET.Element:
    tc.assertTrue(EM_DASH not in svg and _UNESCAPED_AMP_RE.search(svg) is None, label)
    root = ET.fromstring(svg)
    tc.assertTrue(root.tag.endswith("svg") and root.attrib.get("viewBox") == "0 0 1280 780", label)
    for elem in root.iter():
        for piece in (elem.text, elem.tail):
            if piece:
                tc.assertIsNone(_BAD_TOKEN_RE.search(piece), label)
        for k, v in elem.attrib.items():
            tc.assertIsNone(re.search(r"\b(?:NaN|undefined|Infinity)\b", v, re.IGNORECASE), label)
            if k in {"width", "height"}:
                try:
                    tc.assertGreaterEqual(float(v), 0.0, label)
                except ValueError:
                    pass
    return root


class TestDeepMindChartsV3(unittest.TestCase):
    _tmpdir: tempfile.TemporaryDirectory[str]
    sota_json_path: Path
    causal_json_path: Path
    sota_payload: dict
    causal_payload: dict

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        tmp = Path(cls._tmpdir.name)
        sota_dir, causal_dir = tmp / "sota", tmp / "causal"
        for script, out in ((SOTA_EXP_SCRIPT, sota_dir), (CAUSAL_EXP_SCRIPT, causal_dir)):
            r = subprocess.run([sys.executable, str(script), "--dry-run", "--out", str(out)], cwd=REPO_ROOT, capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"{script.name} failed:\n{r.stdout}\n{r.stderr}")
        cls.sota_json_path, cls.causal_json_path = sota_dir / "sota_baselines_v1.json", causal_dir / "causal_interp_v2.json"
        cls.sota_payload = json.loads(cls.sota_json_path.read_text(encoding="utf-8"))
        cls.causal_payload = json.loads(cls.causal_json_path.read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_pure_stdlib_imports_and_zero_source_em_dashes(self) -> None:
        stdlib = sys.stdlib_module_names
        for mod_path in (SOTA_MODULE_PATH, CAUSAL_MODULE_PATH):
            src = mod_path.read_text(encoding="utf-8")
            self.assertNotIn(EM_DASH, src)
            for node in ast.walk(ast.parse(src)):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        self.assertIn(a.name.split(".")[0], stdlib)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertIn(node.module.split(".")[0], stdlib)

    def test_sota_pareto_dry_run_and_live_label_hygiene(self) -> None:
        from scripts.reporting.charts.sota_pareto import render_sota_pareto_head_to_head_svg
        svg_dry = render_sota_pareto_head_to_head_svg(self.sota_payload)
        self.assertGreater(len(svg_dry), 20000)
        _assert_svg_hygiene(self, svg_dry, label="sota_pareto_dry_run")
        for expected in ("Shobdo v1.0 vs External SOTA Baselines: Live Head-to-Head Edge Pareto Frontier", "[DRY-RUN PREVIEW]",
                         "Shobdo Ear v1.4", "Whisper-tiny", "Whisper-base", "Whisper-small", "BanglaASR", "Whisper-v3-turbo",
                         "Printed Multi-Font", "Wild Camera", "Handwritten BN-HTRd", "Voice v2 Pro", "Voice v2 Lite", "Meta MMS-TTS", "15.3x"):
            self.assertIn(expected, svg_dry)
        live = copy.deepcopy(self.sota_payload)
        live["dry_run"], live["environment"]["gpu"] = False, "NVIDIA A100-SXM4-40GB"
        svg_live = render_sota_pareto_head_to_head_svg(live)
        _assert_svg_hygiene(self, svg_live, label="sota_pareto_live")
        self.assertTrue("[DRY-RUN PREVIEW]" not in svg_live and "NVIDIA A100-SXM4-40GB" in svg_live)

    def test_causal_interp_dry_run_and_live_label_hygiene(self) -> None:
        from scripts.reporting.charts.causal_interp import render_causal_patching_and_act_svg
        svg_dry = render_causal_patching_and_act_svg(self.causal_payload)
        self.assertGreater(len(svg_dry), 25000)
        _assert_svg_hygiene(self, svg_dry, label="causal_interp_dry_run")
        for expected in ("Mechanistic Interpretability: Causal Loop Patching, Adaptive Compute (ACT) &amp; Systems Roofline", "[DRY-RUN PREVIEW]",
                         "&lt;punct&gt;", "&lt;g2p&gt;", "&lt;fix&gt;", "&lt;dialect&gt;", "&lt;mix&gt;", "&lt;en&gt;", "PEAK L2", "87.5%", "84.0%",
                         "Read v2.1", "Sense v2", "Voice Pro", "Voice Lite", "Ear v1.4", "dsp_vocoder", "Safe Selective-INT8"):
            self.assertIn(expected, svg_dry)
        live = copy.deepcopy(self.causal_payload)
        live["dry_run"] = False
        svg_live = render_causal_patching_and_act_svg(live)
        _assert_svg_hygiene(self, svg_live, label="causal_interp_live")
        self.assertTrue("[DRY-RUN PREVIEW]" not in svg_live and "LIVE SUITE" in svg_live)

    def test_sota_pareto_dynamic_mutation_across_all_four_panels(self) -> None:
        from scripts.reporting.charts.sota_pareto import render_sota_pareto_head_to_head_svg
        mut = copy.deepcopy(self.sota_payload)
        t = mut["tasks"]
        t["asr"]["splits"]["subakko_bd_test"]["models"]["shobdo_ear_v14_beam8"]["cer_pct"] = 4.37
        t["asr"]["splits"]["fleurs_bn_test"]["models"]["shobdo_ear_v14_beam8"]["cer_pct"] = 5.19
        t["snr"]["models"]["shobdo_ear_v14_beam8"]["levels"]["0db"]["cer_pct"] = 14.82
        t["snr"]["models"]["shobdo_ear_v14_beam8"]["cer_degradation_clean_to_0db_pp"] = 12.15
        t["ocr"]["splits"]["printed_multifont"]["models"]["shobdo_read_v21_int8"]["cer_pct"] = 0.77
        t["ocr"]["splits"]["wild_camera_printed"]["models"]["tesseract_5_ben"]["cpu_speedup_vs_shobdo"] = 11.4
        t["tts"]["models"]["shobdo_voice_v2_pro_int8"]["per_pct"] = 1.94
        t["tts"]["models"]["mms_tts_ben"]["disk_mb"], t["tts"]["models"]["mms_tts_ben"]["size_ratio_vs_shobdo"] = 199.0, 20.0
        svg = render_sota_pareto_head_to_head_svg(mut)
        _assert_svg_hygiene(self, svg, label="sota_pareto_mutated")
        for expected in ("4.37%", "5.19%", "14.8%", "+12.15pp", "0.77%", "11.4x", "1.94%", "20.0x"):
            self.assertIn(expected, svg)

    def test_causal_interp_dynamic_mutation_across_all_four_panels(self) -> None:
        from scripts.reporting.charts.causal_interp import render_causal_patching_and_act_svg
        mut = copy.deepcopy(self.causal_payload)
        ex = mut["experiments"]
        ex["act"]["per_mode"]["<dialect>"]["loop_4"]["cer_pct"] = 15.7
        ex["act"]["pareto_summary"]["mean_encoder_flops_saved_pct"] = 33.4
        ex["patching"]["causal_patching"]["per_loop"]["loop_2"]["causal_region_flip_rate_pct"] = 91.3
        ex["patching"]["causal_patching"]["per_loop"]["loop_2"]["causal_logit_mediation_mean"] = 0.792
        ex["roofline"]["engines"]["ear_v14_320ms"]["per_thread"]["1"]["p50_ms"] = 6.4
        ex["roofline"]["engines"]["ear_v14_320ms"]["tail_amplification_p99_to_p50"] = 1.13
        ex["ptq"]["suite_module_anatomy"]["dsp_vocoder"]["weight_sqnr_db"] = 41.8
        ex["ptq"]["suite_module_anatomy"]["dsp_vocoder"]["dynamic_range_db"] = 96.4
        svg = render_causal_patching_and_act_svg(mut)
        _assert_svg_hygiene(self, svg, label="causal_interp_mutated")
        for expected in ("15.7%", "33.4%", "91.3%", "79.2%", "6.4ms", "1.13x", "41.8dB", "96.4 dB"):
            self.assertIn(expected, svg)

    def test_sota_pareto_graceful_skipped_easyocr_and_partial_tasks(self) -> None:
        from scripts.reporting.charts.sota_pareto import render_sota_pareto_head_to_head_svg
        skip_easy = copy.deepcopy(self.sota_payload)
        for sp in skip_easy["tasks"]["ocr"]["splits"].values():
            sp["models"]["easyocr_bn"] = {"model_id": "easyocr_bn", "status": "skipped", "skip_reason": "easyocr unavailable"}
        svg_skip = render_sota_pareto_head_to_head_svg(skip_easy)
        _assert_svg_hygiene(self, svg_skip, label="sota_easyocr_skipped")
        self.assertTrue("EasyOCR bn: skipped" in svg_skip and "Tesseract 5 ben" in svg_skip)
        absent_easy = copy.deepcopy(self.sota_payload)
        for sp in absent_easy["tasks"]["ocr"]["splits"].values():
            sp["models"].pop("easyocr_bn", None)
        svg_abs = render_sota_pareto_head_to_head_svg(absent_easy)
        _assert_svg_hygiene(self, svg_abs, label="sota_easyocr_absent")
        self.assertIn("EasyOCR bn: skipped", svg_abs)
        partial = copy.deepcopy(self.sota_payload)
        partial["tasks"], partial["tasks_requested"] = {"asr": partial["tasks"]["asr"]}, ["asr"]
        svg_part = render_sota_pareto_head_to_head_svg(partial)
        _assert_svg_hygiene(self, svg_part, label="sota_partial_tasks")
        self.assertIn("omitted in this payload", svg_part)
        _assert_svg_hygiene(self, render_sota_pareto_head_to_head_svg({}), label="sota_empty_payload")

    def test_causal_interp_graceful_partial_experiments_and_empty_payload(self) -> None:
        from scripts.reporting.charts.causal_interp import render_causal_patching_and_act_svg
        partial = copy.deepcopy(self.causal_payload)
        partial["experiments"] = {
            "act": partial["experiments"]["act"],
            "roofline": {"status": "ok", "threads_requested": [1, 2, 4, 8], "repeats": 10,
                         "engines": {"ear_v14_320ms": partial["experiments"]["roofline"]["engines"]["ear_v14_320ms"], "read_v21_page": {"status": "missing_model"}}},
        }
        svg_part = render_causal_patching_and_act_svg(partial)
        _assert_svg_hygiene(self, svg_part, label="causal_partial_experiments")
        self.assertTrue("Ear v1.4" in svg_part and "omitted in this payload" in svg_part)
        _assert_svg_hygiene(self, render_causal_patching_and_act_svg({}), label="causal_empty_payload")

    def test_determinism_write_helpers_and_cli_check(self) -> None:
        from scripts.reporting.charts.causal_interp import render_causal_patching_and_act_svg, write_causal_interp_svg
        from scripts.reporting.charts.sota_pareto import render_sota_pareto_head_to_head_svg, write_sota_pareto_svg
        self.assertEqual(render_sota_pareto_head_to_head_svg(self.sota_payload), render_sota_pareto_head_to_head_svg(self.sota_payload))
        self.assertEqual(render_causal_patching_and_act_svg(self.causal_payload), render_causal_patching_and_act_svg(self.causal_payload))
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            sota_out, causal_out = write_sota_pareto_svg(self.sota_json_path, tdir / "sota.svg"), write_causal_interp_svg(self.causal_json_path, tdir / "causal.svg")
            self.assertTrue(sota_out.is_file() and causal_out.is_file())
            for mod, jp, op in ((SOTA_MODULE_PATH, self.sota_json_path, sota_out), (CAUSAL_MODULE_PATH, self.causal_json_path, causal_out)):
                self.assertEqual(subprocess.run([sys.executable, str(mod), "--json", str(jp), "--out", str(op), "--check"], cwd=REPO_ROOT, capture_output=True, text=True).returncode, 0)
                op.write_text("<svg/>", encoding="utf-8")
                self.assertNotEqual(subprocess.run([sys.executable, str(mod), "--json", str(jp), "--out", str(op), "--check"], cwd=REPO_ROOT, capture_output=True, text=True).returncode, 0)
                self.assertEqual(subprocess.run([sys.executable, str(mod), "--json", str(jp), "--out", str(op)], cwd=REPO_ROOT, capture_output=True, text=True).returncode, 0)
                self.assertEqual(subprocess.run([sys.executable, str(mod), "--json", str(jp), "--out", str(op), "--check"], cwd=REPO_ROOT, capture_output=True, text=True).returncode, 0)


if __name__ == "__main__":
    unittest.main()
