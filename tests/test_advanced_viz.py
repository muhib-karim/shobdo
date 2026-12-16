"""Tests for publication-grade v2 advanced SVG visualizations in scripts/reporting/charts/advanced_viz.py."""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

from tests._helpers import EM_DASH, REPO_ROOT

CHARTS_DIR, TELEMETRY_DIR = REPO_ROOT / "docs" / "charts", REPO_ROOT / "results" / "telemetry"
ADVANCED_VIZ_PY = REPO_ROOT / "scripts" / "reporting" / "charts" / "advanced_viz.py"
EXPECTED_ADVANCED_SVGS = (("v2_calibration_heatmap.svg", "0 0 1160 540"), ("v2_cka_and_scaling.svg", "0 0 1160 560"), ("v2_live_outputs_gallery.svg", "0 0 1160 640"))
_BAD_TOKEN_RE = re.compile(r"(?:\bNaN\b|\bundefined\b|\bInfinity\b|\bn/a\b|\bpending\b)", re.IGNORECASE)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class TestAdvancedViz(unittest.TestCase):
    def test_all_three_svgs_exist_parse_cleanly_and_have_zero_em_dashes(self) -> None:
        self.assertNotIn(EM_DASH, ADVANCED_VIZ_PY.read_text(encoding="utf-8"))
        for filename, expected_vb in EXPECTED_ADVANCED_SVGS:
            svg_path = CHARTS_DIR / filename
            self.assertTrue(svg_path.is_file())
            raw = svg_path.read_text(encoding="utf-8")
            self.assertTrue(len(raw) > 15000 and EM_DASH not in raw)
            root = ET.fromstring(raw)
            self.assertTrue(root.tag.endswith("svg") and root.attrib.get("viewBox") == expected_vb)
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

    def test_calibration_heatmap_reflects_all_live_grid_cells(self) -> None:
        cc = _read_json(TELEMETRY_DIR / "chain_calibration_v1.json")
        svg = (CHARTS_DIR / "v2_calibration_heatmap.svg").read_text(encoding="utf-8")
        subakko, printed = cc["modalities"]["ear_to_sense"]["splits"]["subakko_bd_test"], cc["modalities"]["read_to_sense"]["splits"]["printed_multifont"]
        fleurs, syntest = cc["modalities"]["ear_to_sense"]["splits"]["fleurs_bn_test"], cc["modalities"]["read_to_sense"]["splits"]["bengali_ocr_synthetic_test"]
        self.assertTrue(len(subakko["grid"]) == 35 and len(printed["grid"]) == 35)
        for sp in (subakko, printed):
            for cell in sp["grid"]:
                self.assertIn(f"{cell['cer_pct']:.2f}%", svg)
        for sp in (subakko, printed, fleurs, syntest):
            og = sp["optimal_guard"]
            bp = og["bypass_rate_pct"]
            self.assertIn(f"{og['delta_cer_vs_unconditional_pct']:+.2f} pp", svg)
            self.assertIn("100%" if bp >= 99.95 else f"{bp:.1f}%", svg)
        for tok in ("tau = 0.60", "rho = 0.08", "140 LIVE GRID POINTS"):
            self.assertIn(tok, svg)

    def test_cka_and_scaling_reflects_live_interp_deep_telemetry(self) -> None:
        id1 = _read_json(TELEMETRY_DIR / "interp_deep_v1.json")
        svg = (CHARTS_DIR / "v2_cka_and_scaling.svg").read_text(encoding="utf-8")
        sd = id1["modality_probes"]["sense_decoder"]
        k_cka, v_cka = sd["cross_attention_key_cka"], sd["cross_attention_value_cka"]
        k_tr, v_tr = k_cka["min_adjacent_transition"], v_cka["min_adjacent_transition"]
        k_pr, v_pr = k_cka["participation_ratios"], v_cka["participation_ratios"]
        for tok in (f"L{k_tr['from_layer']}-&gt;L{k_tr['to_layer']}", f"{k_tr['linear_cka']:.3f}", f"L{v_tr['from_layer']}-&gt;L{v_tr['to_layer']}",
                    f"{v_tr['linear_cka']:.3f}", f"{k_pr[0]:.2f}", f"{k_pr[-1]:.2f}", f"{v_pr[0]:.2f}", f"{v_pr[-1]:.2f}", f"{v_pr[-1] / v_pr[0]:.2f}x", "48.16 dB", "2.85x"):
            self.assertIn(tok, svg)
        models = id1["onnx_graph_and_weight_audit"]["models"]
        self.assertEqual(len(models), 7)
        for mv in models.values():
            wp = mv["weight_profile_summary"]
            self.assertIn(f"{wp['max_dynamic_range_db']:.1f} dB", svg)
            self.assertIn(f"{wp['mean_effective_rank_pct']:.1f}%", svg)

    def test_live_outputs_gallery_reflects_real_bangla_examples_and_metrics(self) -> None:
        v2, vr, s2, e1, r1 = (_read_json(TELEMETRY_DIR / f) for f in ("voice_v2.json", "voice_v2_reeval.json", "sense_v2.json", "ear_v1.json", "read_v1.json"))
        svg = (CHARTS_DIR / "v2_live_outputs_gallery.svg").read_text(encoding="utf-8")
        for tok in (
            f"{v2['lite_v2']['eval']['onnx_safe_int8_mb']:.2f}/{v2['pro_a_sf_plus']['eval']['onnx_safe_int8_mb']:.2f} MB",
            f"{vr['bangla_asr_untruncated']['pro_a_safe_int8']['overall']['per_pct']:.2f}% Pro PER",
            f"{vr['bangla_asr_untruncated']['human_studio_ref']['overall']['per_pct']:.2f}% Human",
            f"{v2['lite_v2']['eval']['cpu_1t_rtf']:.1f}x 1T RT", f"{s2['onnx_export']['total_mb']:.2f} MB",
            f"{s2['benchmarks']['vashantor_dialect_bn']['region_acc_pct']:.2f}% Region ID", f"{e1['onnx_export']['size_mb']:.2f} MB",
            f"{e1['cpu_1t_chunk_320ms_latency_ms']:.2f} ms/chunk", f"{e1['benchmarks_streaming_int8_beam8']['subakko_bd_test']['cer_pct']:.2f}%",
            f"{e1['benchmarks_streaming_int8_beam8']['indictts_in_test']['cer_pct']:.2f}%", f"{r1['onnx_export']['total_mb']:.2f} MB",
            f"{r1['benchmarks_int8']['printed_multifont']['cer_pct']:.2f}% Printed", f"{r1['benchmarks_int8']['wild_camera_printed']['cer_pct']:.2f}% Wild",
            f"{r1['tesseract_ben_baseline']['wild_camera_printed']['cer_pct']:.2f}%", f"{r1['benchmarks_int8']['bn_htrd_handwritten']['cer_pct']:.2f}%",
        ):
            self.assertIn(tok, svg)
        live_sc = TELEMETRY_DIR / "live_showcase_v1.json"
        tokens = ("live_showcase_v1.json", "Wild Cam", "Adv Scan", "শব্দ সম্পূর্ণ অফলাইনে") if (live_sc.is_file() and not _read_json(live_sc).get("dry_run")) else (
            "আমি বাংলায় গান গাই", "আমি আজ সকালে বাড়ি যাব।", "[Barishal]", "আপনার টা কত ?", "টেস্ট করে দেখবো")
        for tok in tokens:
            self.assertIn(tok, svg)

    def test_gallery_automatically_prefers_live_showcase_v1_when_present(self) -> None:
        from scripts.reporting.charts.advanced_viz import build_advanced_charts
        from scripts.reporting.ingest import load_unified_telemetry
        telemetry = load_unified_telemetry(REPO_ROOT)
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "results" / "telemetry"
            tdir.mkdir(parents=True, exist_ok=True)
            mock = {
                "schema_version": 1, "dry_run": False,
                "voice": {"samples": [{"voice": "bd_female", "locale": "bn-BD", "text": "নমুনা কণ্ঠ পরীক্ষা এক"}, {"voice": "in_male", "locale": "bn-IN", "text": "নমুনা কণ্ঠ পরীক্ষা দুই"}]},
                "sense": {"probes": [{"mode": "<dialect>", "region": "Sylhet", "src": "কিতা খবর ভাই", "output": "[Sylhet] কী খবর ভাই | What news", "latency_ms": 95.0},
                                     {"mode": "<bn>", "src": "shobdo test", "output": "শব্দ টেস্ট", "latency_ms": 70.0},
                                     {"mode": "<punct>", "src": "তুমি কেমন আছ", "output": "তুমি কেমন আছ?", "latency_ms": 82.0},
                                     {"mode": "<fix>", "src": "শব্দ ভুল", "output": "শব্দ ঠিক", "latency_ms": 80.0}]},
                "ear": {"voice_to_ear_roundtrip": [{"voice": "bd_female", "locale": "bn-BD", "ref": "নমুনা কণ্ঠ পরীক্ষা এক", "beam8_lm_rescore": "নমুনা কণ্ঠ পরীক্ষা এক", "beam8_lm_cer_pct": 0.0},
                                                   {"voice": "in_male", "locale": "bn-IN", "ref": "নমুনা কণ্ঠ পরীক্ষা দুই", "beam8_lm_rescore": "নমুনা কণ্ঠ পরীক্ষা দুই", "beam8_lm_cer_pct": 0.0}]},
                "read": {"samples": [{"id": "crisp_ui", "ground_truth": "ইউআই পরীক্ষা", "pred_final": "ইউআই পরীক্ষা", "conf": 0.99, "cer_pct": 0.0},
                                     {"id": "printed_multifont", "ground_truth": "প্রিন্ট পরীক্ষা", "pred_final": "প্রিন্ট পরীক্ষা", "conf": 0.98, "cer_pct": 0.0},
                                     {"id": "wild_camera", "ground_truth": "ক্যামেরা পরীক্ষা", "pred_final": "ক্যামেরা পরীক্ষা", "conf": 0.97, "cer_pct": 0.0},
                                     {"id": "adversarial_scan", "ground_truth": "স্ক্যান পরীক্ষা", "pred_final": "স্ক্যান পরীক্ষা", "conf": 0.95, "cer_pct": 0.0}]},
            }
            (tdir / "live_showcase_v1.json").write_text(json.dumps(mock, ensure_ascii=False), encoding="utf-8")
            gal = build_advanced_charts(telemetry, repo_root=Path(tmp))["v2_live_outputs_gallery.svg"]
            for tok in ("নমুনা কণ্ঠ পরীক্ষা এক", "[Sylhet] কী খবর ভাই", "ইউআই পরীক্ষা", "live_showcase_v1.json"):
                self.assertIn(tok, gal)
            mock["dry_run"] = True
            (tdir / "live_showcase_v1.json").write_text(json.dumps(mock, ensure_ascii=False), encoding="utf-8")
            gal_dry = build_advanced_charts(telemetry, repo_root=Path(tmp))["v2_live_outputs_gallery.svg"]
            self.assertTrue("নমুনা কণ্ঠ পরীক্ষা এক" not in gal_dry and "আমি বাংলায় গান গাই" in gal_dry)

    def test_determinism_drift_detection_and_cli_check(self) -> None:
        from scripts.reporting.charts.advanced_viz import ADVANCED_CHART_NAMES, check_advanced_charts, render_all_advanced_charts
        from scripts.reporting.ingest import load_unified_telemetry
        telemetry = load_unified_telemetry(REPO_ROOT)
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            self.assertTrue(len(render_all_advanced_charts(telemetry, td, repo_root=REPO_ROOT)) == 3 and check_advanced_charts(telemetry, td, repo_root=REPO_ROOT) == [])
            for n in ADVANCED_CHART_NAMES:
                self.assertEqual((td / n).read_bytes(), (CHARTS_DIR / n).read_bytes())
            mutated = td / ADVANCED_CHART_NAMES[0]
            mutated.write_text(mutated.read_text(encoding="utf-8") + " ", encoding="utf-8")
            drifts = check_advanced_charts(telemetry, td, repo_root=REPO_ROOT)
            self.assertTrue(len(drifts) == 1 and ADVANCED_CHART_NAMES[0] in drifts[0])
        for target in ("charts", "all"):
            res = subprocess.run([sys.executable, "-m", "scripts.reporting.cli", "--target", target, "--check"], cwd=REPO_ROOT, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)


if __name__ == "__main__":
    unittest.main()
