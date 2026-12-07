"""Tests for artistic data-driven SVG charts in scripts/reporting/charts/artistic.py."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parents[1]
CHARTS_DIR = REPO_ROOT / "docs" / "charts"
RESULTS_TSV = REPO_ROOT / "autoresearch" / "results.tsv"

EXPECTED_ARTISTIC_SVGS = (
    ("shobdo_hero_banner.svg", "0 0 1200 380"),
    ("v2_pareto_frontier.svg", "0 0 1100 520"),
    ("v2_autoresearch_trajectory.svg", "0 0 1100 560"),
    ("v2_multimodal_pipeline.svg", "0 0 1100 500"),
    ("v2_dialect_map_and_modes.svg", "0 0 1100 480"),
    ("v2_mechanistic_xray.svg", "0 0 1100 520"),
)

_BAD_TOKEN_RE = re.compile(r"(?:\bNaN\b|\bundefined\b|\bInfinity\b|\bn/a\b|\bpending\b)", re.IGNORECASE)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class TestArtisticCharts(unittest.TestCase):
    def test_all_six_svgs_exist_parse_cleanly_and_match_viewbox(self) -> None:
        for filename, expected_vb in EXPECTED_ARTISTIC_SVGS:
            svg_path = CHARTS_DIR / filename
            self.assertTrue(svg_path.is_file(), f"Missing generated artistic SVG: {svg_path}")
            raw = svg_path.read_text(encoding="utf-8")
            self.assertGreater(len(raw), 4000, f"SVG appears unexpectedly small: {filename}")

            root = ET.fromstring(raw)
            self.assertTrue(root.tag.endswith("svg"), f"{filename}: root tag {root.tag!r} is not <svg>")
            self.assertEqual(root.attrib.get("viewBox"), expected_vb, f"{filename}: unexpected viewBox")

            for elem in root.iter():
                for piece in (elem.text, elem.tail):
                    if piece:
                        self.assertIsNone(
                            _BAD_TOKEN_RE.search(piece),
                            f"{filename}: forbidden token found in text {piece.strip()!r}",
                        )
                for attr_name, attr_val in elem.attrib.items():
                    self.assertIsNone(
                        re.search(r"\b(?:NaN|undefined|Infinity)\b", attr_val, re.IGNORECASE),
                        f"{filename}: invalid numeric token in {attr_name}={attr_val!r}",
                    )
                    if attr_name in {"width", "height"}:
                        try:
                            self.assertGreaterEqual(
                                float(attr_val),
                                0.0,
                                f"{filename}: negative {attr_name}={attr_val!r}",
                            )
                        except ValueError:
                            pass

    def test_svgs_reflect_live_committed_telemetry(self) -> None:
        tdir = REPO_ROOT / "results" / "telemetry"
        v2 = _read_json(tdir / "voice_v2.json")
        v2_reeval = _read_json(tdir / "voice_v2_reeval.json")
        s2 = _read_json(tdir / "sense_v2.json")
        e1 = _read_json(tdir / "ear_v1.json")
        r1 = _read_json(tdir / "read_v1.json")
        wc = _read_json(tdir / "wave_c_release_eval.json")
        iv2 = _read_json(REPO_ROOT / "web" / "assets" / "inside_data.v2.json")

        v_lite_mb = f"{v2['lite_v2']['eval']['onnx_safe_int8_mb']:.2f} MB"
        v_pro_mb = f"{v2['pro_a_sf_plus']['eval']['onnx_safe_int8_mb']:.2f} MB"
        v_pro_per = f"{v2_reeval['bangla_asr_untruncated']['pro_a_safe_int8']['overall']['per_pct']:.2f}%"
        v_lite_per = f"{v2_reeval['bangla_asr_untruncated']['lite_v2_safe_int8']['overall']['per_pct']:.2f}%"
        v_human_per = f"{v2_reeval['bangla_asr_untruncated']['human_studio_ref']['overall']['per_pct']:.2f}%"

        s_total_mb = f"{s2['onnx_export']['total_mb']:.2f} MB"
        s_reg_acc = f"{s2['benchmarks']['vashantor_dialect_bn']['region_acc_pct']:.2f}%"
        s_l2_acc = f"{s2['loop2_region_id_acc_pct']:.2f}%"
        s_toks = f"{s2['onnx_export']['cpu_1t_tokens_per_sec']:.1f} tok/s"
        s_punct_cer = f"{s2['new_modes_v2_benchmarks']['<punct>']['cer_pct']:.2f}%"

        e_mb = f"{e1['onnx_export']['size_mb']:.2f} MB"
        e_chunk_ms = f"{e1['cpu_1t_chunk_320ms_latency_ms']:.2f} ms/320ms"
        e_cache_mb = f"{e1['cache_ram_mb']:.2f} MB"
        e_in_cer = f"{e1['benchmarks_streaming_int8_beam8']['indictts_in_test']['cer_pct']:.2f}%"
        e_bd_cer = f"{e1['benchmarks_streaming_int8_beam8']['subakko_bd_test']['cer_pct']:.2f}%"
        e_blank_pct = f"{e1['interpretability']['blank_ratio'] * 100.0:.2f}%"
        e_parity = f"{e1['streaming_parity_max_err']:.2e}"

        r_mb = f"{r1['onnx_export']['total_mb']:.2f} MB"
        r_print_cer = f"{r1['benchmarks_int8']['printed_multifont']['cer_pct']:.2f}%"
        r_ui_cer = f"{r1['benchmarks_int8']['ui_screenshots']['cer_pct']:.2f}%"
        r_hand_cer = f"{r1['benchmarks_int8']['bn_htrd_handwritten']['cer_pct']:.2f}%"
        r_tess_hand = f"{r1['tesseract_ben_baseline']['bn_htrd_handwritten']['cer_pct']:.2f}%"
        r_bypass = f"{wc['cross_modal_read_to_sense']['printed_multifont']['bypass_rate_pct']:.0f}%"

        # 1. Hero banner
        hero = (CHARTS_DIR / "shobdo_hero_banner.svg").read_text(encoding="utf-8")
        for token in ("শব্দ", "SHOBDO", v_lite_mb, v_pro_per, s_total_mb, s_reg_acc, e_mb, e_in_cer, r_mb, r_print_cer):
            self.assertIn(token, hero, f"Hero banner missing live metric {token!r}")

        # 2. Pareto frontier
        pareto = (CHARTS_DIR / "v2_pareto_frontier.svg").read_text(encoding="utf-8")
        for token in (v_lite_mb, v_pro_mb, e_mb, r_mb, s_total_mb, "Tesseract 5 ben", "BanglaT5", "Whisper"):
            self.assertIn(token, pareto, f"Pareto frontier missing expected series/metric {token!r}")

        # 3. AutoResearch chronicle
        with RESULTS_TSV.open("r", encoding="utf-8", newline="") as fh:
            ar_rows = list(csv.DictReader(fh, delimiter="\t"))
        ar_svg = (CHARTS_DIR / "v2_autoresearch_trajectory.svg").read_text(encoding="utf-8")
        self.assertIn(f"{len(ar_rows)} experiments", ar_svg)
        for token in (v_pro_per, v_human_per, e_bd_cer, r_print_cer, r_hand_cer, r_tess_hand, s_reg_acc):
            self.assertIn(token, ar_svg, f"AutoResearch trajectory missing live metric {token!r}")

        # 4. Multimodal pipeline
        pipe = (CHARTS_DIR / "v2_multimodal_pipeline.svg").read_text(encoding="utf-8")
        for token in (e_mb, e_chunk_ms, e_cache_mb, s_toks, v_lite_mb, r_print_cer, r_hand_cer, r_bypass, "0 ConvInteger"):
            self.assertIn(token, pipe, f"Multimodal pipeline missing live metric {token!r}")

        # 5. Dialect map & 10-mode matrix
        dial = (CHARTS_DIR / "v2_dialect_map_and_modes.svg").read_text(encoding="utf-8")
        for region in ("Barishal", "Chittagong", "Mymensingh", "Noakhali", "Sylhet"):
            self.assertIn(region, dial)
            cer_str = f"{s2['benchmarks']['vashantor_dialect_bn']['by_region'][region]['cer_pct']:.2f}%"
            self.assertIn(cer_str, dial, f"Dialect chart missing live CER {cer_str} for {region}")
        for mode in ("&lt;bn&gt;", "&lt;mix&gt;", "&lt;dialect&gt;", "&lt;fix&gt;", "&lt;roman&gt;", "&lt;norm&gt;", "&lt;g2p&gt;", "&lt;en&gt;", "&lt;register&gt;", "&lt;punct&gt;"):
            self.assertIn(mode, dial, f"Dialect/modes chart missing mode tag {mode}")
        self.assertIn(s_reg_acc, dial)
        self.assertIn(s_l2_acc, dial)
        self.assertIn(s_punct_cer, dial)

        # 6. Mechanistic X-Ray
        xray = (CHARTS_DIR / "v2_mechanistic_xray.svg").read_text(encoding="utf-8")
        cka_vals = [f"{step['linear_cka']:.4f}" for step in iv2["sense_v2_interp"]["loop_cka_steps"]]
        for token in (*cka_vals, e_blank_pct, e_parity, "+1.28 pp", "+9.23 pp", "-35.30 pp", "71.8%", "93.3%"):
            self.assertIn(token, xray, f"Mechanistic X-Ray missing live metric {token!r}")

    def test_cli_check_and_byte_for_byte_determinism(self) -> None:
        from scripts.reporting.charts.artistic import ARTISTIC_CHART_NAMES, render_all_artistic_charts
        from scripts.reporting.ingest import load_unified_telemetry

        telemetry = load_unified_telemetry(REPO_ROOT)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            written = render_all_artistic_charts(telemetry, tmp_dir, repo_root=REPO_ROOT)
            self.assertEqual(len(written), 6)
            for name in ARTISTIC_CHART_NAMES:
                expected = (CHARTS_DIR / name).read_bytes()
                actual = (tmp_dir / name).read_bytes()
                self.assertEqual(actual, expected, f"Non-deterministic output detected for {name}")

        # Verify CLI --target charts --check and --target all --check pass cleanly
        for target in ("charts", "all"):
            res = subprocess.run(
                ["python3", "-m", "scripts.reporting.cli", "--target", target, "--check"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, f"--target {target} --check failed:\n{res.stdout}\n{res.stderr}")


if __name__ == "__main__":
    unittest.main()
