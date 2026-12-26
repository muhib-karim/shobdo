"""Unit & integration tests for Shobdo-Bench v5.0 (Axes 17-18), 12-Modality Frontier v5 Charts (#43-#44), and Asset Caps."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

from tests._helpers import EM_DASH, REPO_ROOT

_BAD_TOKEN_RE = re.compile(r"(?:\bNaN\b|\bundefined\b|\bInfinity\b|\bn/a\b|\bpending\b)", re.IGNORECASE)
_UNESCAPED_AMP_RE = re.compile(r"&(?!(?:amp|lt|gt|quot|apos|#\d+|#x[0-9a-fA-F]+);)")


def _assert_svg_valid_dark_obsidian(tc: unittest.TestCase, svg_text: str, label: str) -> None:
    tc.assertNotIn(EM_DASH, svg_text, f"Forbidden em-dash in {label}")
    tc.assertIsNone(_UNESCAPED_AMP_RE.search(svg_text), f"Unescaped ampersand in {label}")
    root = ET.fromstring(svg_text)
    tc.assertTrue(
        root.tag.endswith("svg")
        and root.attrib.get("viewBox") == "0 0 1280 740"
        and root.attrib.get("width") == "1280"
        and root.attrib.get("height") == "740",
        label,
    )
    tc.assertIn("#070B19", svg_text, f"Missing Dark-Obsidian bg0 in {label}")
    tc.assertTrue(any(c.tag.endswith("metadata") and (c.text or "").strip() for c in root), label)
    for elem in root.iter():
        for piece in (elem.text, elem.tail):
            if piece:
                tc.assertIsNone(_BAD_TOKEN_RE.search(piece), f"Bad token in {label}: {piece!r}")
        for ak, av in elem.attrib.items():
            tc.assertIsNone(re.search(r"\b(?:NaN|undefined|Infinity)\b", av, re.IGNORECASE))
            if ak in {"width", "height"}:
                try:
                    tc.assertGreaterEqual(float(av), 0.0)
                except ValueError:
                    pass


class TestBenchV5TwelveModalities(unittest.TestCase):
    def test_pure_stdlib_sources_and_zero_em_dashes(self) -> None:
        stdlib = sys.stdlib_module_names
        paths = (
            REPO_ROOT / "bench" / "axis_17_vibe_affect.py",
            REPO_ROOT / "bench" / "axis_18_rank_two_stage_rag.py",
            REPO_ROOT / "scripts" / "reporting" / "charts" / "frontier_v5_charts.py",
            Path(__file__).resolve(),
        )
        for p in paths:
            src = p.read_text(encoding="utf-8")
            self.assertNotIn(EM_DASH, src, f"Forbidden em-dash in {p.name}")
            tree = ast.parse(src)
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertTrue(top in stdlib or top in {"shobdo_vibe", "shobdo_rank", "tests"}, f"Unexpected import {alias.name} in {p.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    self.assertTrue(
                        node.level > 0 or top in stdlib or top in {"shobdo_vibe", "shobdo_rank", "tests"},
                        f"Unexpected import {node.module} in {p.name}",
                    )

    def test_axes_17_and_18_smoke_and_synthetic_live_telemetry(self) -> None:
        from bench import axis_17_vibe_affect, axis_18_rank_two_stage_rag

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            v_miss = axis_17_vibe_affect.run(vibe_path=td / "missing_vibe.json")
            self.assertEqual(v_miss["axis"], 17)
            self.assertEqual(v_miss["status"], "pending_colab_telemetry")
            self.assertTrue(v_miss["gates"]["unit_probes_ok"])
            self.assertNotIn(EM_DASH, json.dumps(v_miss, ensure_ascii=False, allow_nan=False))

            r_miss = axis_18_rank_two_stage_rag.run(rank_path=td / "missing_rank.json")
            self.assertEqual(r_miss["axis"], 18)
            self.assertEqual(r_miss["status"], "pending_colab_telemetry")
            self.assertTrue(r_miss["gates"]["unit_probes_ok"])
            self.assertNotIn(EM_DASH, json.dumps(r_miss, ensure_ascii=False, allow_nan=False))

            vp = td / "vibe_v1.json"
            vp.write_text(
                json.dumps({
                    "dry_run": False,
                    "experiment_id": "EXP-VIBE-001",
                    "parity_max_err": 1.2e-5,
                    "onnx_export": {"size_mb": 2.91, "parity_max_err": 1.2e-5},
                    "metrics": {
                        "sentiment_macro_f1": 0.812,
                        "emotion_macro_f1": 0.768,
                        "register_accuracy": 0.892,
                        "urgency_auroc": 0.905,
                        "cpu_1t_ms": 1.75,
                        "paired_bootstrap": {"diff_mean": 0.16, "ci_low": 0.09, "ci_high": 0.23, "p_value": 0.001},
                    },
                    "bnsentmix_heldout_metrics": {"sentiment_macro_f1": 0.794},
                    "vibe_v1_gates": {"all_passed": True},
                }),
                encoding="utf-8",
            )
            v_ok = axis_17_vibe_affect.run(vibe_path=vp)
            self.assertEqual(v_ok["status"], "ok")
            self.assertTrue(v_ok["metrics"]["vibe_live"])
            self.assertAlmostEqual(v_ok["metrics"]["bnsentmix_sentiment_f1"], 0.794, places=3)
            json.dumps(v_ok, ensure_ascii=False, allow_nan=False)

            rp = td / "rank_v1.json"
            rp.write_text(
                json.dumps({
                    "dry_run": False,
                    "experiment_id": "EXP-RANK-001",
                    "parity_max_err": 1.4e-5,
                    "onnx_export": {"size_mb": 5.08, "parity_max_err": 1.4e-5},
                    "heldout_overall": {
                        "stage1_embed_mrr10": 0.7971,
                        "stage2_rank_mrr10": 0.8740,
                        "mrr10_lift": 0.0769,
                        "stage1_r1": 0.7111,
                        "stage2_r1": 0.8111,
                        "r1_lift": 0.1000,
                        "ms_per_pair_1t": 2.35,
                    },
                    "heldout_tracks": {"cross_dialect": {}, "banglish_to_bangla": {}, "cross_lingual_bn_en": {}},
                    "paired_bootstrap_stage2_vs_stage1": {"p_value": 0.002},
                    "rank_v1_gates": {"all_passed": True},
                }),
                encoding="utf-8",
            )
            r_ok = axis_18_rank_two_stage_rag.run(rank_path=rp)
            self.assertEqual(r_ok["status"], "ok")
            self.assertTrue(r_ok["metrics"]["rank_live"])
            self.assertAlmostEqual(r_ok["metrics"]["mrr10_lift"], 0.0769, places=4)
            json.dumps(r_ok, ensure_ascii=False, allow_nan=False)

    def test_bench_runner_v5_and_backward_compat(self) -> None:
        from bench.runner import AXES, AXES_V2, AXES_V3, AXES_V4, AXES_V5, list_axes, run_suite

        self.assertEqual((len(AXES), len(AXES_V2), len(AXES_V3), len(AXES_V4), len(AXES_V5)), (8, 10, 12, 16, 18))
        for tag, n in (("v1", 8), ("v2", 10), ("v3", 12), ("v4", 16), ("v5", 18)):
            self.assertEqual(len(list_axes(tag)), n)
        self.assertEqual([a["id"] for a in list_axes("v5")], list(range(1, 19)))

        s5 = run_suite("17,18", suite="v5")
        self.assertEqual((s5["schema_version"], s5["suite"], [a["axis"] for a in s5["axes"]]), (5, "v5", [17, 18]))
        for ax in s5["axes"]:
            self.assertTrue(ax["gates"]["unit_probes_ok"])
            self.assertTrue(ax["gates"]["strict_json_finite"])

        ver = subprocess.run([sys.executable, "-m", "bench.runner", "verify"], cwd=REPO_ROOT, capture_output=True, text=True)
        self.assertEqual(ver.returncode, 0, ver.stderr + ver.stdout)
        self.assertTrue(json.loads(ver.stdout)["ok"])

        cli = subprocess.run([sys.executable, "-m", "bench.runner", "run", "--axis", "17,18", "--suite", "v5"], cwd=REPO_ROOT, capture_output=True, text=True)
        self.assertEqual(cli.returncode, 0, cli.stderr + cli.stdout)
        cli_json = json.loads(cli.stdout)
        self.assertEqual((cli_json["schema_version"], cli_json["suite"], [a["axis"] for a in cli_json["axes"]]), (5, "v5", [17, 18]))

    def test_v7_frontier_charts_and_committed_44_svgs_and_asset_caps(self) -> None:
        from scripts.reporting.charts.frontier_v5_charts import (
            SVG_RANK_NAME,
            SVG_VIBE_NAME,
            V7_CHART_NAMES,
            check_v7_frontier_charts,
            render_all_v7_frontier_charts,
        )

        self.assertEqual(len(V7_CHART_NAMES), 2)
        with tempfile.TemporaryDirectory() as tmp:
            charts_dir, empty_root = Path(tmp) / "charts", Path(tmp) / "empty_repo"
            empty_root.mkdir()
            pre = render_all_v7_frontier_charts({}, charts_dir, repo_root=empty_root)
            self.assertEqual([p.name for p in pre], [SVG_VIBE_NAME, SVG_RANK_NAME])
            self.assertEqual(check_v7_frontier_charts({}, charts_dir, repo_root=empty_root), [])
            for p in pre:
                svg = p.read_text(encoding="utf-8")
                _assert_svg_valid_dark_obsidian(self, svg, f"preview_{p.name}")
                self.assertIn("[DRY-RUN PREVIEW]", svg)

            live_tel = {
                "vibe_v1": {
                    "dry_run": False,
                    "experiment_id": "EXP-VIBE-001",
                    "gpu": "Tesla T4",
                    "parity_max_err": 1.1e-5,
                    "onnx_export": {"size_mb": 2.89},
                    "metrics": {
                        "sentiment_macro_f1": 0.815,
                        "emotion_macro_f1": 0.772,
                        "register_accuracy": 0.895,
                        "urgency_auroc": 0.912,
                        "cpu_1t_ms": 1.62,
                        "paired_bootstrap": {"diff_mean": 0.165, "ci_low": 0.095, "ci_high": 0.235, "p_value": 0.001},
                    },
                    "bnsentmix_heldout_metrics": {"sentiment_macro_f1": 0.798},
                },
                "rank_v1": {
                    "dry_run": False,
                    "experiment_id": "EXP-RANK-001",
                    "gpu": "Tesla T4",
                    "parity_max_err": 1.3e-5,
                    "onnx_export": {"size_mb": 5.05},
                    "heldout_overall": {
                        "stage1_embed_mrr10": 0.7971,
                        "stage2_rank_mrr10": 0.8755,
                        "mrr10_lift": 0.0784,
                        "stage1_r1": 0.7111,
                        "stage2_r1": 0.8167,
                        "r1_lift": 0.1056,
                        "ms_per_pair_1t": 2.28,
                    },
                    "heldout_tracks": {
                        "cross_dialect": {"stage1_embed_mrr10": 0.81, "stage2_rank_mrr10": 0.89},
                        "banglish_to_bangla": {"stage1_embed_mrr10": 0.84, "stage2_rank_mrr10": 0.91},
                        "cross_lingual_bn_en": {"stage1_embed_mrr10": 0.74, "stage2_rank_mrr10": 0.82},
                    },
                    "paired_bootstrap_stage2_vs_stage1": {"p_value": 0.002},
                },
            }
            live_paths = render_all_v7_frontier_charts(live_tel, charts_dir, repo_root=empty_root)
            self.assertEqual(check_v7_frontier_charts(live_tel, charts_dir, repo_root=empty_root), [])
            for p in live_paths:
                svg = p.read_text(encoding="utf-8")
                _assert_svg_valid_dark_obsidian(self, svg, f"live_{p.name}")
                self.assertNotIn("[DRY-RUN PREVIEW]", svg)

        committed_svgs = sorted((REPO_ROOT / "docs" / "charts").glob("*.svg"))
        self.assertEqual(len(committed_svgs), 46)
        for name in (SVG_VIBE_NAME, SVG_RANK_NAME):
            p = REPO_ROOT / "docs" / "charts" / name
            self.assertTrue(p.is_file(), f"Missing {p}")
            _assert_svg_valid_dark_obsidian(self, p.read_text(encoding="utf-8"), name)

        metrics_p = REPO_ROOT / "web" / "assets" / "metrics.json"
        inside_v2_p = REPO_ROOT / "web" / "assets" / "inside_data.v2.json"
        self.assertTrue(metrics_p.is_file() and metrics_p.stat().st_size < 450_000)
        self.assertTrue(inside_v2_p.is_file() and inside_v2_p.stat().st_size < 250_000)


if __name__ == "__main__":
    unittest.main()
