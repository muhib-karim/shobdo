"""Comprehensive pure-stdlib tests for DeepMind / ICLR-Spotlight SVG generators #30 & #31.

Validates:
  - ``scripts/reporting/charts/sota_pareto.py`` (``sota_baselines_v1.json`` schema)
  - ``scripts/reporting/charts/causal_interp.py`` (``causal_interp_v2.json`` schema)

Checks pure-stdlib imports, XML well-formedness, viewBox 1280x780, zero NaN /
undefined / Infinity / n/a / pending / em-dash (U+2014) / unescaped ampersands,
dynamic mutation propagation across all 4 panels of each chart, graceful handling
of skipped EasyOCR / partial tasks / empty payloads, dry-run vs live labeling,
write helpers, CLI ``--check`` drift detection, and byte-for-byte determinism.
"""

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

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SOTA_MODULE_PATH = REPO_ROOT / "scripts" / "reporting" / "charts" / "sota_pareto.py"
CAUSAL_MODULE_PATH = REPO_ROOT / "scripts" / "reporting" / "charts" / "causal_interp.py"
SOTA_EXP_SCRIPT = REPO_ROOT / "scripts" / "colab_exp_sota_baselines.py"
CAUSAL_EXP_SCRIPT = REPO_ROOT / "scripts" / "colab_exp_causal_interp.py"

_BAD_TOKEN_RE = re.compile(
    r"(?:\bNaN\b|\bundefined\b|\bInfinity\b|\bn/a\b|\bpending\b)",
    re.IGNORECASE,
)
_UNESCAPED_AMP_RE = re.compile(r"&(?!(?:amp|lt|gt|quot|apos|#\d+|#x[0-9a-fA-F]+);)")


def _assert_svg_hygiene(tc: unittest.TestCase, svg: str, *, label: str) -> ET.Element:
    tc.assertNotIn("\u2014", svg, f"Found Unicode em-dash in {label}")
    tc.assertIsNone(_UNESCAPED_AMP_RE.search(svg), f"Found unescaped ampersand in {label}")

    root = ET.fromstring(svg)
    tc.assertTrue(root.tag.endswith("svg"), f"Root tag {root.tag!r} is not <svg> in {label}")
    tc.assertEqual(root.attrib.get("viewBox"), "0 0 1280 780", f"Unexpected viewBox in {label}")

    for elem in root.iter():
        for piece in (elem.text, elem.tail):
            if piece:
                tc.assertIsNone(
                    _BAD_TOKEN_RE.search(piece),
                    f"Forbidden token in {label} text: {piece.strip()!r}",
                )
        for attr_name, attr_val in elem.attrib.items():
            tc.assertIsNone(
                re.search(r"\b(?:NaN|undefined|Infinity)\b", attr_val, re.IGNORECASE),
                f"Invalid numeric token in {label} {attr_name}={attr_val!r}",
            )
            if attr_name in {"width", "height"}:
                try:
                    tc.assertGreaterEqual(
                        float(attr_val),
                        0.0,
                        f"Negative {attr_name}={attr_val!r} in {label}",
                    )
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
        sota_dir = tmp / "sota"
        causal_dir = tmp / "causal"

        r1 = subprocess.run(
            [sys.executable, str(SOTA_EXP_SCRIPT), "--dry-run", "--out", str(sota_dir)],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if r1.returncode != 0:
            raise RuntimeError(f"colab_exp_sota_baselines --dry-run failed:\n{r1.stdout}\n{r1.stderr}")

        r2 = subprocess.run(
            [sys.executable, str(CAUSAL_EXP_SCRIPT), "--dry-run", "--out", str(causal_dir)],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if r2.returncode != 0:
            raise RuntimeError(f"colab_exp_causal_interp --dry-run failed:\n{r2.stdout}\n{r2.stderr}")

        cls.sota_json_path = sota_dir / "sota_baselines_v1.json"
        cls.causal_json_path = causal_dir / "causal_interp_v2.json"
        cls.sota_payload = json.loads(cls.sota_json_path.read_text(encoding="utf-8"))
        cls.causal_payload = json.loads(cls.causal_json_path.read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_pure_stdlib_imports_and_zero_source_em_dashes(self) -> None:
        stdlib = sys.stdlib_module_names
        for mod_path in (SOTA_MODULE_PATH, CAUSAL_MODULE_PATH):
            src = mod_path.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", src, f"Found Unicode em-dash in source {mod_path.name}")
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertIn(top, stdlib, f"Non-stdlib import {top!r} in {mod_path.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    self.assertIn(top, stdlib, f"Non-stdlib from-import {top!r} in {mod_path.name}")

    def test_sota_pareto_dry_run_and_live_label_hygiene(self) -> None:
        from scripts.reporting.charts.sota_pareto import render_sota_pareto_head_to_head_svg

        svg_dry = render_sota_pareto_head_to_head_svg(self.sota_payload)
        self.assertGreater(len(svg_dry), 20000)
        _assert_svg_hygiene(self, svg_dry, label="sota_pareto_dry_run")

        # Exact required title and dry-run preview indicator
        self.assertIn("Shobdo v1.0 vs External SOTA Baselines: Live Head-to-Head Edge Pareto Frontier", svg_dry)
        self.assertIn("[DRY-RUN PREVIEW]", svg_dry)

        # All 4 panels bound to dry-run values
        for expected in (
            "Shobdo Ear v1.4",
            "Whisper-tiny",
            "Whisper-base",
            "Whisper-small",
            "BanglaASR",
            "Whisper-v3-turbo",
            "Printed Multi-Font",
            "Wild Camera",
            "Handwritten BN-HTRd",
            "Voice v2 Pro",
            "Voice v2 Lite",
            "Meta MMS-TTS",
            "14.6x",
        ):
            self.assertIn(expected, svg_dry, f"Expected {expected!r} in SOTA Pareto SVG")

        # Flipping dry_run=False removes [DRY-RUN PREVIEW] and prints live GPU label
        live_payload = copy.deepcopy(self.sota_payload)
        live_payload["dry_run"] = False
        live_payload["environment"]["gpu"] = "NVIDIA A100-SXM4-40GB"
        svg_live = render_sota_pareto_head_to_head_svg(live_payload)
        _assert_svg_hygiene(self, svg_live, label="sota_pareto_live")
        self.assertNotIn("[DRY-RUN PREVIEW]", svg_live)
        self.assertIn("NVIDIA A100-SXM4-40GB", svg_live)

    def test_causal_interp_dry_run_and_live_label_hygiene(self) -> None:
        from scripts.reporting.charts.causal_interp import render_causal_patching_and_act_svg

        svg_dry = render_causal_patching_and_act_svg(self.causal_payload)
        self.assertGreater(len(svg_dry), 25000)
        _assert_svg_hygiene(self, svg_dry, label="causal_interp_dry_run")

        self.assertIn(
            "Mechanistic Interpretability: Causal Loop Patching, Adaptive Compute (ACT) &amp; Systems Roofline",
            svg_dry,
        )
        self.assertIn("[DRY-RUN PREVIEW]", svg_dry)

        # Escaped 10 Sense modes, patching loop peak, 5 engines, and #1 dsp_vocoder PTQ sensitivity
        for expected in (
            "&lt;punct&gt;",
            "&lt;g2p&gt;",
            "&lt;fix&gt;",
            "&lt;dialect&gt;",
            "&lt;mix&gt;",
            "&lt;en&gt;",
            "PEAK L2",
            "87.5%",
            "84.0%",
            "Read v2.1",
            "Sense v2",
            "Voice Pro",
            "Voice Lite",
            "Ear v1.4",
            "dsp_vocoder",
            "Safe Selective-INT8",
        ):
            self.assertIn(expected, svg_dry, f"Expected {expected!r} in Causal Interp SVG")

        live_payload = copy.deepcopy(self.causal_payload)
        live_payload["dry_run"] = False
        svg_live = render_causal_patching_and_act_svg(live_payload)
        _assert_svg_hygiene(self, svg_live, label="causal_interp_live")
        self.assertNotIn("[DRY-RUN PREVIEW]", svg_live)
        self.assertIn("LIVE SUITE", svg_live)

    def test_sota_pareto_dynamic_mutation_across_all_four_panels(self) -> None:
        from scripts.reporting.charts.sota_pareto import render_sota_pareto_head_to_head_svg

        mut = copy.deepcopy(self.sota_payload)
        mut["tasks"]["asr"]["splits"]["subakko_bd_test"]["models"]["shobdo_ear_v14_beam8"]["cer_pct"] = 4.37
        mut["tasks"]["asr"]["splits"]["fleurs_bn_test"]["models"]["shobdo_ear_v14_beam8"]["cer_pct"] = 5.19
        mut["tasks"]["snr"]["models"]["shobdo_ear_v14_beam8"]["levels"]["0db"]["cer_pct"] = 14.82
        mut["tasks"]["snr"]["models"]["shobdo_ear_v14_beam8"]["cer_degradation_clean_to_0db_pp"] = 12.15
        mut["tasks"]["ocr"]["splits"]["printed_multifont"]["models"]["shobdo_read_v21_int8"]["cer_pct"] = 0.77
        mut["tasks"]["ocr"]["splits"]["wild_camera_printed"]["models"]["tesseract_5_ben"]["cpu_speedup_vs_shobdo"] = 11.4
        mut["tasks"]["tts"]["models"]["shobdo_voice_v2_pro_int8"]["per_pct"] = 1.94
        mut["tasks"]["tts"]["models"]["mms_tts_ben"]["disk_mb"] = 199.0
        mut["tasks"]["tts"]["models"]["mms_tts_ben"]["size_ratio_vs_shobdo"] = 20.0

        svg = render_sota_pareto_head_to_head_svg(mut)
        _assert_svg_hygiene(self, svg, label="sota_pareto_mutated")

        for expected in ("4.37%", "5.19%", "14.8%", "+12.15pp", "0.77%", "11.4x", "1.94%", "20.0x"):
            self.assertIn(expected, svg, f"Mutated SOTA metric {expected!r} missing from SVG")

    def test_causal_interp_dynamic_mutation_across_all_four_panels(self) -> None:
        from scripts.reporting.charts.causal_interp import render_causal_patching_and_act_svg

        mut = copy.deepcopy(self.causal_payload)
        mut["experiments"]["act"]["per_mode"]["<dialect>"]["loop_4"]["cer_pct"] = 15.7
        mut["experiments"]["act"]["pareto_summary"]["mean_encoder_flops_saved_pct"] = 33.4
        mut["experiments"]["patching"]["causal_patching"]["per_loop"]["loop_2"]["causal_region_flip_rate_pct"] = 91.3
        mut["experiments"]["patching"]["causal_patching"]["per_loop"]["loop_2"]["causal_logit_mediation_mean"] = 0.792
        mut["experiments"]["roofline"]["engines"]["ear_v14_320ms"]["per_thread"]["1"]["p50_ms"] = 6.4
        mut["experiments"]["roofline"]["engines"]["ear_v14_320ms"]["tail_amplification_p99_to_p50"] = 1.13
        mut["experiments"]["ptq"]["suite_module_anatomy"]["dsp_vocoder"]["weight_sqnr_db"] = 41.8
        mut["experiments"]["ptq"]["suite_module_anatomy"]["dsp_vocoder"]["dynamic_range_db"] = 96.4

        svg = render_causal_patching_and_act_svg(mut)
        _assert_svg_hygiene(self, svg, label="causal_interp_mutated")

        for expected in ("15.7%", "33.4%", "91.3%", "79.2%", "6.4ms", "1.13x", "41.8dB", "96.4 dB"):
            self.assertIn(expected, svg, f"Mutated causal metric {expected!r} missing from SVG")

    def test_sota_pareto_graceful_skipped_easyocr_and_partial_tasks(self) -> None:
        from scripts.reporting.charts.sota_pareto import render_sota_pareto_head_to_head_svg

        # Case 1: EasyOCR explicitly marked skipped across all OCR splits
        skip_easy = copy.deepcopy(self.sota_payload)
        for sp in skip_easy["tasks"]["ocr"]["splits"].values():
            sp["models"]["easyocr_bn"] = {
                "model_id": "easyocr_bn",
                "status": "skipped",
                "skip_reason": "easyocr unavailable",
            }
        svg_skip = render_sota_pareto_head_to_head_svg(skip_easy)
        _assert_svg_hygiene(self, svg_skip, label="sota_easyocr_skipped")
        self.assertIn("EasyOCR bn: skipped", svg_skip)
        self.assertIn("Tesseract 5 ben", svg_skip)

        # Case 2: EasyOCR key completely absent
        absent_easy = copy.deepcopy(self.sota_payload)
        for sp in absent_easy["tasks"]["ocr"]["splits"].values():
            sp["models"].pop("easyocr_bn", None)
        svg_absent = render_sota_pareto_head_to_head_svg(absent_easy)
        _assert_svg_hygiene(self, svg_absent, label="sota_easyocr_absent")
        self.assertIn("EasyOCR bn: skipped", svg_absent)

        # Case 3: Partial tasks (only ASR present; SNR, OCR, TTS omitted)
        partial = copy.deepcopy(self.sota_payload)
        partial["tasks"] = {"asr": partial["tasks"]["asr"]}
        partial["tasks_requested"] = ["asr"]
        svg_partial = render_sota_pareto_head_to_head_svg(partial)
        _assert_svg_hygiene(self, svg_partial, label="sota_partial_tasks")
        self.assertIn("omitted in this payload", svg_partial)

        # Case 4: Empty payload resilience
        svg_empty = render_sota_pareto_head_to_head_svg({})
        _assert_svg_hygiene(self, svg_empty, label="sota_empty_payload")

    def test_causal_interp_graceful_partial_experiments_and_empty_payload(self) -> None:
        from scripts.reporting.charts.causal_interp import render_causal_patching_and_act_svg

        # Case 1: Only ACT present + one missing engine in roofline
        partial = copy.deepcopy(self.causal_payload)
        partial["experiments"] = {
            "act": partial["experiments"]["act"],
            "roofline": {
                "status": "ok",
                "threads_requested": [1, 2, 4, 8],
                "repeats": 10,
                "engines": {
                    "ear_v14_320ms": partial["experiments"]["roofline"]["engines"]["ear_v14_320ms"],
                    "read_v21_page": {"status": "missing_model"},
                },
            },
        }
        svg_partial = render_causal_patching_and_act_svg(partial)
        _assert_svg_hygiene(self, svg_partial, label="causal_partial_experiments")
        self.assertIn("Ear v1.4", svg_partial)
        self.assertIn("omitted in this payload", svg_partial)

        # Case 2: Empty payload resilience
        svg_empty = render_causal_patching_and_act_svg({})
        _assert_svg_hygiene(self, svg_empty, label="causal_empty_payload")

    def test_determinism_write_helpers_and_cli_check(self) -> None:
        from scripts.reporting.charts.causal_interp import (
            render_causal_patching_and_act_svg,
            write_causal_interp_svg,
        )
        from scripts.reporting.charts.sota_pareto import (
            render_sota_pareto_head_to_head_svg,
            write_sota_pareto_svg,
        )

        # Pure in-memory byte-for-byte determinism
        self.assertEqual(
            render_sota_pareto_head_to_head_svg(self.sota_payload),
            render_sota_pareto_head_to_head_svg(self.sota_payload),
        )
        self.assertEqual(
            render_causal_patching_and_act_svg(self.causal_payload),
            render_causal_patching_and_act_svg(self.causal_payload),
        )

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            sota_out = write_sota_pareto_svg(self.sota_json_path, tdir / "sota.svg")
            causal_out = write_causal_interp_svg(self.causal_json_path, tdir / "causal.svg")
            self.assertTrue(sota_out.is_file())
            self.assertTrue(causal_out.is_file())

            # CLI --check passes against written SVGs
            for mod, jpath, opath in (
                (SOTA_MODULE_PATH, self.sota_json_path, sota_out),
                (CAUSAL_MODULE_PATH, self.causal_json_path, causal_out),
            ):
                ok = subprocess.run(
                    [sys.executable, str(mod), "--json", str(jpath), "--out", str(opath), "--check"],
                    cwd=REPO_ROOT,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(ok.returncode, 0, f"{mod.name} --check failed:\n{ok.stdout}\n{ok.stderr}")

                # CLI --check detects drift
                opath.write_text("<svg/>", encoding="utf-8")
                drift = subprocess.run(
                    [sys.executable, str(mod), "--json", str(jpath), "--out", str(opath), "--check"],
                    cwd=REPO_ROOT,
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(drift.returncode, 0, f"{mod.name} --check must fail on drift")

                # CLI regenerate restores exact bytes
                regen = subprocess.run(
                    [sys.executable, str(mod), "--json", str(jpath), "--out", str(opath)],
                    cwd=REPO_ROOT,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(regen.returncode, 0, f"{mod.name} CLI write failed:\n{regen.stdout}\n{regen.stderr}")
                recheck = subprocess.run(
                    [sys.executable, str(mod), "--json", str(jpath), "--out", str(opath), "--check"],
                    cwd=REPO_ROOT,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(recheck.returncode, 0)


if __name__ == "__main__":
    unittest.main()
