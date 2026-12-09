"""Tests for pure-Python binary ONNX protobuf analyzer and 29th flagship roofline SVG."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parents[1]
AUDIT_PATH = REPO_ROOT / "results" / "telemetry" / "onnx_graph_audit_v1.json"
SVG_PATH = REPO_ROOT / "docs" / "charts" / "v2_onnx_graph_roofline.svg"


class TestOnnxGraphRoofline(unittest.TestCase):
    def test_binary_onnx_graph_audit_matches_committed_json_and_invariants(self) -> None:
        from shobdo_interp.onnx_graph_analyzer import run_suite_onnx_graph_audit

        self.assertTrue(AUDIT_PATH.is_file(), f"Missing {AUDIT_PATH}")
        committed = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
        live = run_suite_onnx_graph_audit(REPO_ROOT / "web" / "models")
        self.assertEqual(committed, live)

        s = live["summary"]
        self.assertEqual(live["shards_count"], 7)
        self.assertTrue(s["all_under_30mb"])
        self.assertTrue(s["all_ep_universal"])
        self.assertEqual(s["total_conv_integer"], 0)
        self.assertEqual(s["total_matmul_nbits"], 0)
        self.assertEqual(s["total_sgm"], 0)
        self.assertGreater(s["suite_compression_ratio_x"], 3.0)
        self.assertGreater(s["suite_quant_param_coverage_pct"], 95.0)
        self.assertLess(s["max_shard_mb"], 30.0)

    def test_svg_valid_xml_determinism_and_live_binding(self) -> None:
        from scripts.reporting.charts.graph_roofline import check_graph_roofline_charts

        self.assertTrue(SVG_PATH.is_file(), f"Missing {SVG_PATH}")
        raw = SVG_PATH.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", raw)
        root = ET.fromstring(raw)
        self.assertEqual(root.attrib.get("viewBox"), "0 0 1200 680")

        audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
        self.assertIn(f"{audit['summary']['suite_compression_ratio_x']:.2f}x COMPRESSION", raw)
        self.assertIn(f"{audit['summary']['suite_quant_param_coverage_pct']:.1f}% INT8 PARAMS", raw)
        for sh in audit["shards"]:
            self.assertIn(sh["label"], raw)
            self.assertIn(f"{sh['file_mb']:.2f} MB", raw)

        self.assertEqual(check_graph_roofline_charts(None, REPO_ROOT / "docs" / "charts", repo_root=REPO_ROOT), [])

        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "run_onnx_graph_audit.py"), "--check"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == "__main__":
    unittest.main()
