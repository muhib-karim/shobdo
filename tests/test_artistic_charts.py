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

from tests._helpers import REPO_ROOT

CHARTS_DIR, RESULTS_TSV = REPO_ROOT / "docs" / "charts", REPO_ROOT / "autoresearch" / "results.tsv"
EXPECTED_ARTISTIC_SVGS = (
    ("shobdo_hero_banner.svg", "0 0 1200 380"), ("v2_pareto_frontier.svg", "0 0 1100 520"),
    ("v2_autoresearch_trajectory.svg", "0 0 1100 560"), ("v2_multimodal_pipeline.svg", "0 0 1100 500"),
    ("v2_dialect_map_and_modes.svg", "0 0 1100 480"), ("v2_mechanistic_xray.svg", "0 0 1100 520"),
)
_BAD_TOKEN_RE = re.compile(r"(?:\bNaN\b|\bundefined\b|\bInfinity\b|\bn/a\b|\bpending\b)", re.IGNORECASE)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class TestArtisticCharts(unittest.TestCase):
    def test_all_six_svgs_exist_parse_cleanly_and_match_viewbox(self) -> None:
        for fn, vb in EXPECTED_ARTISTIC_SVGS:
            sp = CHARTS_DIR / fn
            self.assertTrue(sp.is_file())
            raw = sp.read_text(encoding="utf-8")
            self.assertGreater(len(raw), 4000)
            root = ET.fromstring(raw)
            self.assertTrue(root.tag.endswith("svg") and root.attrib.get("viewBox") == vb)
            for elem in root.iter():
                for piece in (elem.text, elem.tail):
                    if piece:
                        self.assertIsNone(_BAD_TOKEN_RE.search(piece))
                for k, v in elem.attrib.items():
                    self.assertIsNone(re.search(r"\b(?:NaN|undefined|Infinity)\b", v, re.IGNORECASE))
                    if k in {"width", "height"}:
                        try:
                            self.assertGreaterEqual(float(v), 0.0)
                        except ValueError:
                            pass

    def test_svgs_reflect_live_committed_telemetry(self) -> None:
        tdir = REPO_ROOT / "results" / "telemetry"
        v2, v2r, s2, e1, r1, wc = (_read_json(tdir / f) for f in ("voice_v2.json", "voice_v2_reeval.json", "sense_v2.json", "ear_v1.json", "read_v1.json", "wave_c_release_eval.json"))
        iv2 = _read_json(REPO_ROOT / "web" / "assets" / "inside_data.v2.json")
        vl_mb, vp_mb = f"{v2['lite_v2']['eval']['onnx_safe_int8_mb']:.2f} MB", f"{v2['pro_a_sf_plus']['eval']['onnx_safe_int8_mb']:.2f} MB"
        vp_per, vl_per, vh_per = (f"{v2r['bangla_asr_untruncated'][k]['overall']['per_pct']:.2f}%" for k in ("pro_a_safe_int8", "lite_v2_safe_int8", "human_studio_ref"))
        s_mb, s_reg, s_l2 = f"{s2['onnx_export']['total_mb']:.2f} MB", f"{s2['benchmarks']['vashantor_dialect_bn']['region_acc_pct']:.2f}%", f"{s2['loop2_region_id_acc_pct']:.2f}%"
        s_toks, s_punct = f"{s2['onnx_export']['cpu_1t_tokens_per_sec']:.1f} tok/s", f"{s2['new_modes_v2_benchmarks']['<punct>']['cer_pct']:.2f}%"
        e_mb, e_cms, e_cmb = f"{e1['onnx_export']['size_mb']:.2f} MB", f"{e1['cpu_1t_chunk_320ms_latency_ms']:.2f} ms/320ms", f"{e1['cache_ram_mb']:.2f} MB"
        e_in, e_bd = f"{e1['benchmarks_streaming_int8_beam8']['indictts_in_test']['cer_pct']:.2f}%", f"{e1['benchmarks_streaming_int8_beam8']['subakko_bd_test']['cer_pct']:.2f}%"
        e_blk, e_par = f"{e1['interpretability']['blank_ratio'] * 100.0:.2f}%", f"{e1['streaming_parity_max_err']:.2e}"
        r_mb, r_pr, r_ui, r_hd, r_th = (f"{r1['onnx_export']['total_mb']:.2f} MB", f"{r1['benchmarks_int8']['printed_multifont']['cer_pct']:.2f}%",
                                        f"{r1['benchmarks_int8']['ui_screenshots']['cer_pct']:.2f}%", f"{r1['benchmarks_int8']['bn_htrd_handwritten']['cer_pct']:.2f}%",
                                        f"{r1['tesseract_ben_baseline']['bn_htrd_handwritten']['cer_pct']:.2f}%")
        r_byp = f"{wc['cross_modal_read_to_sense']['printed_multifont']['bypass_rate_pct']:.0f}%"
        with RESULTS_TSV.open("r", encoding="utf-8", newline="") as fh:
            ar_rows = list(csv.DictReader(fh, delimiter="\t"))
        for fname, toks in (
            ("shobdo_hero_banner.svg", ("শব্দ", "SHOBDO", vl_mb, vp_per, s_mb, s_reg, e_mb, e_in, r_mb, r_pr)),
            ("v2_pareto_frontier.svg", (vl_mb, vp_mb, e_mb, r_mb, s_mb, "Tesseract 5 ben", "BanglaT5", "Whisper")),
            ("v2_autoresearch_trajectory.svg", (f"{len(ar_rows)} experiments", vp_per, vh_per, e_bd, r_pr, r_hd, r_th, s_reg)),
            ("v2_multimodal_pipeline.svg", (e_mb, e_cms, e_cmb, s_toks, vl_mb, r_pr, r_hd, r_byp, "0 ConvInteger")),
        ):
            svg = (CHARTS_DIR / fname).read_text(encoding="utf-8")
            for t in toks:
                self.assertIn(t, svg)
        dial, xray = (CHARTS_DIR / "v2_dialect_map_and_modes.svg").read_text(encoding="utf-8"), (CHARTS_DIR / "v2_mechanistic_xray.svg").read_text(encoding="utf-8")
        for reg in ("Barishal", "Chittagong", "Mymensingh", "Noakhali", "Sylhet"):
            self.assertTrue(reg in dial and f"{s2['benchmarks']['vashantor_dialect_bn']['by_region'][reg]['cer_pct']:.2f}%" in dial)
        for t in ("&lt;bn&gt;", "&lt;mix&gt;", "&lt;dialect&gt;", "&lt;fix&gt;", "&lt;roman&gt;", "&lt;norm&gt;", "&lt;g2p&gt;", "&lt;en&gt;", "&lt;register&gt;", "&lt;punct&gt;", s_reg, s_l2, s_punct):
            self.assertIn(t, dial)
        for t in (*[f"{st['linear_cka']:.4f}" for st in iv2["sense_v2_interp"]["loop_cka_steps"]], e_blk, e_par, "+1.28 pp", "+9.23 pp", "-29.41 pp", "73.0%", "93.4%"):
            self.assertIn(t, xray)

    def test_cli_check_and_byte_for_byte_determinism(self) -> None:
        from scripts.reporting.charts.artistic import ARTISTIC_CHART_NAMES, render_all_artistic_charts
        from scripts.reporting.ingest import load_unified_telemetry
        telemetry = load_unified_telemetry(REPO_ROOT)
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            self.assertEqual(len(render_all_artistic_charts(telemetry, td, repo_root=REPO_ROOT)), len(ARTISTIC_CHART_NAMES))
            self.assertEqual(len(ARTISTIC_CHART_NAMES), 8)
            for name in ARTISTIC_CHART_NAMES:
                self.assertEqual((td / name).read_bytes(), (CHARTS_DIR / name).read_bytes(), name)
        for target in ("charts", "all"):
            res = subprocess.run(["python3", "-m", "scripts.reporting.cli", "--target", target, "--check"], cwd=REPO_ROOT, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)


if __name__ == "__main__":
    unittest.main()
