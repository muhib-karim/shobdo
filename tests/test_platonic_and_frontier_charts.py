# SPDX-License-Identifier: Apache-2.0
"""Tests for EXP-INTERP-004 Platonic Alignment & v5 Frontier Dark-Obsidian Charts (#34-#36).

Verifies:
  - Pure Python stdlib AST imports for ``scripts/reporting/charts/frontier_v3_charts.py``
  - Top-level stdlib imports for ``scripts/colab_exp_platonic_alignment.py``
  - Zero Unicode em-dashes (U+2014) across all owned source files, JSON outputs, and SVGs
  - Fail-closed provenance validation against ``data/provenance_registry.json``
  - Fast (<3s) ``--dry-run`` execution of ``colab_exp_platonic_alignment.py`` and strict finite JSON
  - XML well-formedness, viewBox 1280x740, <metadata>, zero negative dims, and zero NaN/Inf/pending
    across all 3 generated SVGs in missing/preview, dry-run, and live payload modes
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

PLATONIC_SCRIPT = REPO_ROOT / "scripts" / "colab_exp_platonic_alignment.py"
FRONTIER_CHARTS_PATH = REPO_ROOT / "scripts" / "reporting" / "charts" / "frontier_v3_charts.py"
TEST_FILE_PATH = Path(__file__).resolve()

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
    tc.assertEqual(root.attrib.get("viewBox"), "0 0 1280 740", f"Unexpected viewBox in {label}")
    tc.assertEqual(root.attrib.get("width"), "1280", f"Unexpected width in {label}")
    tc.assertEqual(root.attrib.get("height"), "740", f"Unexpected height in {label}")

    has_metadata = any(child.tag.endswith("metadata") and (child.text or "").strip() for child in root)
    tc.assertTrue(has_metadata, f"Missing non-empty <metadata> element in {label}")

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


class TestPlatonicAndFrontierCharts(unittest.TestCase):
    _tmpdir: tempfile.TemporaryDirectory[str]
    dry_json_path: Path
    dry_payload: dict

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        out_dir = Path(cls._tmpdir.name) / "dry_telemetry"
        proc = subprocess.run(
            [sys.executable, str(PLATONIC_SCRIPT), "--dry-run", "--out-dir", str(out_dir)],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"colab_exp_platonic_alignment --dry-run failed:\n{proc.stdout}\n{proc.stderr}")
        cls.dry_json_path = out_dir / "platonic_alignment_v1.json"
        cls.dry_payload = json.loads(cls.dry_json_path.read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_pure_stdlib_imports_and_zero_em_dashes_in_sources(self) -> None:
        stdlib = sys.stdlib_module_names

        for path in (PLATONIC_SCRIPT, FRONTIER_CHARTS_PATH, TEST_FILE_PATH):
            src = path.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", src, f"Forbidden Unicode em-dash found in {path.name}")

        # 1. frontier_v3_charts.py must use ONLY pure Python stdlib imports everywhere
        chart_tree = ast.parse(FRONTIER_CHARTS_PATH.read_text(encoding="utf-8"))
        for node in ast.walk(chart_tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    self.assertIn(top, stdlib, f"Non-stdlib import {top!r} in frontier_v3_charts.py")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                self.assertIn(top, stdlib, f"Non-stdlib from-import {top!r} in frontier_v3_charts.py")

        # 2. colab_exp_platonic_alignment.py top-level imports must be strictly stdlib
        exp_tree = ast.parse(PLATONIC_SCRIPT.read_text(encoding="utf-8"))
        for stmt in exp_tree.body:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    top = alias.name.split(".")[0]
                    self.assertIn(top, stdlib, f"Non-stdlib top-level import {top!r} in colab_exp_platonic_alignment.py")
            elif isinstance(stmt, ast.ImportFrom) and stmt.module:
                top = stmt.module.split(".")[0]
                self.assertIn(top, stdlib, f"Non-stdlib top-level from-import {top!r} in colab_exp_platonic_alignment.py")

    def test_platonic_dry_run_schema_finiteness_and_invariants(self) -> None:
        p = self.dry_payload
        self.assertEqual(p["experiment_id"], "EXP-INTERP-004")
        self.assertEqual(p["schema_version"], 1)
        self.assertEqual(p["license"], "Apache-2.0")
        self.assertTrue(p["dry_run"])
        self.assertLess(float(p["elapsed_s"]), 3.0, "Dry-run exceeded 3s budget")

        # Strict finite JSON check (allow_nan=False) & zero em-dash check
        raw_dump = json.dumps(p, ensure_ascii=False, allow_nan=False)
        self.assertNotIn("\u2014", raw_dump)

        self.assertTrue(p["provenance"]["verified"])
        mods = p["modalities"]
        self.assertGreaterEqual(len(mods), 7)
        for req in ("Ear", "Voice", "Sense_Loop0", "Sense_Loop2", "Sense_Loop4", "Read", "Pulse"):
            self.assertIn(req, mods)

        # CKA and mKNN matrix invariants
        cka = p["cka_matrix"]
        mknn = p["mknn_matrix"]
        p_perm = p["mknn_p_perm_matrix"]
        r2 = p["procrustes_r2_matrix"]
        for ma in mods:
            self.assertEqual(cka[ma][ma], 1.0)
            self.assertEqual(mknn[ma][ma], 1.0)
            self.assertEqual(r2[ma][ma], 1.0)
            for mb in mods:
                self.assertAlmostEqual(cka[ma][mb], cka[mb][ma], places=5)
                self.assertGreaterEqual(cka[ma][mb], 0.0)
                self.assertLessEqual(cka[ma][mb], 1.0)
                self.assertGreater(p_perm[ma][mb], 0.0)
                self.assertLessEqual(p_perm[ma][mb], 1.0)

        self.assertEqual(p["mknn_k"], 10)
        n_c = p["dataset"]["n_concepts"]
        self.assertAlmostEqual(p["mknn_random_baseline"], 10.0 / (n_c - 1), places=5)

        lc = p["loop_convergence"]
        self.assertEqual(len(lc["loops"]), 5)
        self.assertGreater(lc["loop4_mean_cka"], lc["loop0_mean_cka"])
        self.assertTrue(p["gates"]["all_passed"])

    def test_provenance_gate_fail_closed_for_blocked_or_unregistered_source(self) -> None:
        from scripts.antileak_global import assert_registered_source
        from scripts.colab_exp_platonic_alignment import verify_provenance

        prov = verify_provenance(REPO_ROOT)
        self.assertTrue(prov["verified"])
        with self.assertRaises(ValueError):
            assert_registered_source("csebuetnlp/banglat5", registry_path=REPO_ROOT / "data" / "provenance_registry.json")
        with self.assertRaises(ValueError):
            assert_registered_source("unknown/unregistered-dataset", registry_path=REPO_ROOT / "data" / "provenance_registry.json")

    def test_v5_frontier_charts_preview_mode_missing_telemetry(self) -> None:
        from scripts.reporting.charts.frontier_v3_charts import (
            SVG_EMBED_NAME,
            SVG_GUARD_NAME,
            SVG_PLATONIC_NAME,
            check_v5_frontier_charts,
            render_all_v5_frontier_charts,
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            empty_repo = tmp_path / "empty_repo"
            empty_repo.mkdir()
            charts_dir = tmp_path / "charts"

            paths = render_all_v5_frontier_charts({}, charts_dir, repo_root=empty_repo)
            self.assertEqual(len(paths), 3)
            self.assertEqual(
                [p.name for p in paths],
                [SVG_EMBED_NAME, SVG_GUARD_NAME, SVG_PLATONIC_NAME],
            )
            self.assertEqual(check_v5_frontier_charts({}, charts_dir, repo_root=empty_repo), [])

            for p in paths:
                self.assertTrue(p.is_file())
                svg = p.read_text(encoding="utf-8")
                self.assertGreater(len(svg), 15_000, f"{p.name} unexpectedly small")
                _assert_svg_hygiene(self, svg, label=f"preview_{p.name}")
                self.assertIn("[AWAITING LIVE GPU TELEMETRY / PREVIEW]", svg)

    def test_v5_frontier_charts_dry_run_and_live_payload_propagation(self) -> None:
        from scripts.reporting.charts.frontier_v3_charts import (
            render_all_v5_frontier_charts,
            render_embed_matryoshka_svg,
            render_guard_safety_pii_svg,
            render_platonic_alignment_svg,
        )

        embed_live = {
            "experiment_id": "EXP-EMBED-001",
            "dry_run": False,
            "environment": {"gpu": "Tesla T4"},
            "size_mb": 16.8,
            "latency_1t_ms": 3.9,
            "matryoshka": {
                "cross_dialect": {"384": 0.871, "256": 0.861, "128": 0.842, "64": 0.808, "1bit": 0.779},
                "banglish": {"384": 0.844, "256": 0.832, "128": 0.811, "64": 0.776, "1bit": 0.749},
                "bn_en": {"384": 0.882, "256": 0.871, "128": 0.851, "64": 0.816, "1bit": 0.788},
            },
            "pareto": [
                {"name": "Shobdo Embed v1 (INT8)", "size_mb": 16.8, "latency_1t_ms": 3.9, "mrr10": 0.866, "is_shobdo": True},
                {"name": "Shobdo Embed (64-d)", "size_mb": 16.8, "latency_1t_ms": 3.5, "mrr10": 0.800, "is_shobdo": True},
                {"name": "Multilingual E5-small", "size_mb": 118.0, "latency_1t_ms": 18.5, "mrr10": 0.792, "is_shobdo": False},
                {"name": "MiniLM-L12-v2", "size_mb": 124.0, "latency_1t_ms": 21.0, "mrr10": 0.714, "is_shobdo": False},
            ],
        }
        guard_live = {
            "experiment_id": "EXP-GUARD-001",
            "dry_run": False,
            "environment": {"gpu": "NVIDIA L4"},
            "size_mb": 5.92,
            "cpu_1t_p50_ms": 4.7,
            "cpu_1t_p95_ms": 7.1,
            "safety": {
                "per_class": {
                    "Safe / Benign": {"auroc": 0.981, "f1": 0.955},
                    "BN/Banglish Prompt-Inj": {"auroc": 0.974, "f1": 0.946},
                    "Jailbreak": {"auroc": 0.962, "f1": 0.931},
                    "Hate / Toxic": {"auroc": 0.953, "f1": 0.918},
                    "bKash Scam": {"auroc": 0.969, "f1": 0.939},
                    "Self-Harm": {"auroc": 0.972, "f1": 0.941},
                }
            },
            "pii": {
                "per_entity": {
                    "NID": {"f1": 0.973, "precision": 0.979, "recall": 0.967},
                    "Phone": {"f1": 0.981, "precision": 0.984, "recall": 0.978},
                    "bKash": {"f1": 0.968, "precision": 0.971, "recall": 0.965},
                    "Bank": {"f1": 0.956, "precision": 0.961, "recall": 0.951},
                    "Email": {"f1": 0.989, "precision": 0.991, "recall": 0.987},
                    "DOB": {"f1": 0.948, "precision": 0.953, "recall": 0.943},
                    "Address": {"f1": 0.929, "precision": 0.935, "recall": 0.923},
                }
            },
        }

        plat_dry = copy.deepcopy(self.dry_payload)
        plat_live = copy.deepcopy(self.dry_payload)
        plat_live["dry_run"] = False
        # Also verify optional 9x9 matrix rendering when Embed & Guard are included
        plat_live["modalities"] = list(plat_live["modalities"]) + ["Embed", "Guard"]
        for m_new in ("Embed", "Guard"):
            plat_live["cka_matrix"][m_new] = {m: 0.65 for m in plat_live["modalities"]}
            plat_live["cka_matrix"][m_new][m_new] = 1.0
            plat_live["mknn_matrix"][m_new] = {m: 0.42 for m in plat_live["modalities"]}
            plat_live["mknn_matrix"][m_new][m_new] = 1.0
            plat_live["mknn_p_perm_matrix"][m_new] = {m: 0.005 for m in plat_live["modalities"]}
        for m_new in ("Embed", "Guard"):
            for m_old in plat_live["modalities"]:
                plat_live["cka_matrix"][m_old][m_new] = plat_live["cka_matrix"][m_new][m_old]
                plat_live["mknn_matrix"][m_old][m_new] = plat_live["mknn_matrix"][m_new][m_old]
                plat_live["mknn_p_perm_matrix"][m_old][m_new] = plat_live["mknn_p_perm_matrix"][m_new][m_old]

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "live"
            p_emb = render_embed_matryoshka_svg(embed_live, out_dir)
            p_grd = render_guard_safety_pii_svg(guard_live, out_dir)
            p_plt_dry = render_platonic_alignment_svg(plat_dry, Path(tmp) / "dry")
            p_plt_live = render_platonic_alignment_svg(plat_live, out_dir)

            emb_svg = Path(p_emb).read_text(encoding="utf-8")
            grd_svg = Path(p_grd).read_text(encoding="utf-8")
            plt_dry_svg = Path(p_plt_dry).read_text(encoding="utf-8")
            plt_live_svg = Path(p_plt_live).read_text(encoding="utf-8")

            _assert_svg_hygiene(self, emb_svg, label="embed_live")
            _assert_svg_hygiene(self, grd_svg, label="guard_live")
            _assert_svg_hygiene(self, plt_dry_svg, label="platonic_dry")
            _assert_svg_hygiene(self, plt_live_svg, label="platonic_live")

            self.assertIn("0.871", emb_svg)
            self.assertIn("Tesla T4", emb_svg)
            self.assertIn("Multilingual E5-small", emb_svg)
            self.assertIn("MiniLM-L12-v2", emb_svg)

            self.assertIn("5.92 MB", grd_svg)
            self.assertIn("NVIDIA L4", grd_svg)
            self.assertIn("bKash", grd_svg)
            self.assertIn("0.989", grd_svg)

            self.assertIn("[DRY-RUN]", plt_dry_svg)
            self.assertNotIn("[DRY-RUN]", plt_live_svg)
            self.assertNotIn("[AWAITING LIVE GPU TELEMETRY / PREVIEW]", plt_live_svg)
            self.assertIn("Embed", plt_live_svg)
            self.assertIn("Guard", plt_live_svg)

            # Verify render_all_v5_frontier_charts determinism
            all_dir_1 = Path(tmp) / "all_1"
            all_dir_2 = Path(tmp) / "all_2"
            tel = {"embed_v1": embed_live, "guard_v1": guard_live, "platonic_alignment_v1": plat_live}
            res1 = render_all_v5_frontier_charts(tel, all_dir_1, repo_root=REPO_ROOT)
            res2 = render_all_v5_frontier_charts(tel, all_dir_2, repo_root=REPO_ROOT)
            for pa, pb in zip(res1, res2):
                self.assertEqual(pa.read_text(encoding="utf-8"), pb.read_text(encoding="utf-8"))

    def test_embed_and_guard_autoresearch_schema_rendering(self) -> None:
        from scripts.reporting.charts.frontier_v3_charts import (
            render_embed_matryoshka_svg,
            render_guard_safety_pii_svg,
        )

        embed_schema = {
            "family": "embed_v1",
            "experiment_id": "EXP-EMBED-001",
            "dry_run": False,
            "onnx_export": {"size_mb": 11.7513},
            "eval_encode_ms": 238.723,
            "heldout_tracks": {
                "cross_dialect": {
                    "64d": {"mrr_at_10": 0.9111},
                    "128d": {"mrr_at_10": 0.95},
                    "256d": {"mrr_at_10": 0.9667},
                    "384d": {"mrr_at_10": 0.9667},
                    "binary_384b": {"mrr_at_10": 0.9333},
                },
                "banglish_to_bangla": {
                    "64d": {"mrr_at_10": 0.88},
                    "128d": {"mrr_at_10": 0.91},
                    "256d": {"mrr_at_10": 0.94},
                    "384d": {"mrr_at_10": 0.95},
                    "binary_384b": {"mrr_at_10": 0.89},
                },
                "cross_lingual_bn_en": {
                    "64d": {"mrr_at_10": 0.5862},
                    "128d": {"mrr_at_10": 0.6074},
                    "256d": {"mrr_at_10": 0.7389},
                    "384d": {"mrr_at_10": 0.7389},
                    "binary_384b": {"mrr_at_10": 0.4185},
                },
            },
            "heldout_overall": {
                "64d": {"n_queries": 45, "mrr_at_10": 0.8324},
                "384d": {"n_queries": 45, "mrr_at_10": 0.9019},
                "binary_384b": {"n_queries": 45, "mrr_at_10": 0.8062},
            },
            "baselines": {
                "intfloat/multilingual-e5-small": {"status": "evaluated", "overall": {"mrr_at_10": 0.785}},
                "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": {"status": "evaluated", "overall": {"mrr_at_10": 0.702}},
            },
        }
        guard_schema = {
            "family": "guard_v1",
            "experiment_id": "EXP-GUARD-001",
            "dry_run": False,
            "onnx_export": {"size_mb": 1.9991},
            "config": {
                "safety_labels": ["safe", "prompt_injection", "pii_leak", "hate_harassment", "fraud_scam", "self_harm_or_violence"],
                "pii_bio_labels": ["O", "B-BD_NID", "I-BD_NID", "B-BD_PHONE", "B-IN_PHONE", "B-MOBILE_WALLET", "B-BANK_ACCOUNT_IBAN", "B-EMAIL", "B-DATE"],
            },
            "metrics": {
                "safety_macro_f1": 0.9412,
                "prompt_injection_auroc": 0.9735,
                "pii_span_f1": 0.9524,
                "pii_span_precision": 0.961,
                "pii_span_recall": 0.944,
                "cpu_1t_ms_per_sample": 0.312,
            },
        }

        with tempfile.TemporaryDirectory() as tmp:
            p_emb = render_embed_matryoshka_svg(embed_schema, tmp)
            p_grd = render_guard_safety_pii_svg(guard_schema, tmp)
            emb_svg = Path(p_emb).read_text(encoding="utf-8")
            grd_svg = Path(p_grd).read_text(encoding="utf-8")
            _assert_svg_hygiene(self, emb_svg, label="embed_autoresearch_schema")
            _assert_svg_hygiene(self, grd_svg, label="guard_autoresearch_schema")
            self.assertIn("11.8 MB", emb_svg)
            self.assertIn("0.785", emb_svg)
            self.assertIn("2.00 MB", grd_svg)
            self.assertIn("0.9735"[0:5], grd_svg)
            self.assertIn("bKash/Wallet", grd_svg)


if __name__ == "__main__":
    unittest.main()
