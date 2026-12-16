# SPDX-License-Identifier: Apache-2.0
"""Tests for EXP-INTERP-005 10-Modality Platonic Alignment & Telemetry."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PLATONIC_SCRIPT = REPO_ROOT / "scripts" / "colab_exp_platonic_alignment.py"
PLATONIC_JSON = REPO_ROOT / "results" / "telemetry" / "platonic_alignment_v1.json"
TEST_FILE_PATH = Path(__file__).resolve()
EM_DASH = "\u2014"

EXPECTED_10_MODALITY_REPS: tuple[str, ...] = (
    "Ear",
    "Voice",
    "Sense_Loop0",
    "Sense_Loop2",
    "Sense_Loop4",
    "Read",
    "Pulse",
    "Embed",
    "Guard",
    "Clear",
    "Echo",
    "Bridge_Audio",
    "Bridge_Vision",
    "Bridge_Text",
)


def _assert_all_finite(obj: object, path: str = "root") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise AssertionError(f"Non-finite float at {path}: {obj!r}")
    elif isinstance(obj, str):
        if EM_DASH in obj:
            raise AssertionError(f"Em-dash found at {path}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and EM_DASH in k:
                raise AssertionError(f"Em-dash in key at {path}.{k}")
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{idx}]")


class TestPlatonicAlignment(unittest.TestCase):
    def test_pure_stdlib_top_level_imports_and_zero_em_dashes(self) -> None:
        stdlib = sys.stdlib_module_names
        for path in (PLATONIC_SCRIPT, TEST_FILE_PATH):
            src = path.read_text(encoding="utf-8")
            self.assertNotIn(EM_DASH, src, f"Forbidden em-dash in {path.name}")
            tree = ast.parse(src)
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertIn(alias.name.split(".")[0], stdlib, f"Non-stdlib import {alias.name} in {path.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertIn(node.module.split(".")[0], stdlib, f"Non-stdlib import {node.module} in {path.name}")

    def test_cli_dry_run_with_out_and_exp_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "nested" / "platonic_dry.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(PLATONIC_SCRIPT),
                    "--dry-run",
                    "--out",
                    str(out_path),
                    "--exp-id",
                    "EXP-INTERP-005",
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"--dry-run failed:\n{proc.stdout}\n{proc.stderr}")
            self.assertTrue(out_path.is_file(), "Expected --out file to be created")
            raw = out_path.read_text(encoding="utf-8")
            self.assertNotIn(EM_DASH, raw)
            payload = json.loads(raw, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-finite: {c}")))
            _assert_all_finite(payload)
            self.assertEqual(payload["experiment_id"], "EXP-INTERP-005")
            self.assertTrue(payload["dry_run"])
            self.assertEqual(payload["leakage_violations"], 0)
            self.assertTrue(payload["provenance"]["verified"])
            self.assertTrue(payload["gates"]["zero_leakage_verified"])
            self.assertTrue(payload["gates"]["all_passed"])

    def test_committed_live_10_modality_platonic_telemetry(self) -> None:
        self.assertTrue(PLATONIC_JSON.is_file(), f"Missing {PLATONIC_JSON}")
        raw = PLATONIC_JSON.read_text(encoding="utf-8")
        self.assertNotIn(EM_DASH, raw)
        payload = json.loads(raw, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-finite: {c}")))
        _assert_all_finite(payload)

        self.assertEqual(payload["experiment_id"], "EXP-INTERP-005")
        self.assertFalse(payload["dry_run"])
        self.assertEqual(payload["leakage_violations"], 0)
        self.assertTrue(payload["provenance"]["verified"])
        self.assertTrue(payload["gates"]["zero_leakage_verified"])
        self.assertTrue(payload["gates"]["all_passed"])

        mods = payload["modalities"]
        for rep_name in EXPECTED_10_MODALITY_REPS:
            self.assertIn(rep_name, mods)
            self.assertGreater(int(payload["modality_dims"][rep_name]), 0)

        cka = payload["cka_matrix"]
        mknn = payload["mknn_matrix"]
        p_perm = payload["mknn_p_perm_matrix"]
        r2 = payload["procrustes_r2_matrix"]
        for ma in mods:
            self.assertEqual(cka[ma][ma], 1.0)
            self.assertEqual(mknn[ma][ma], 1.0)
            self.assertEqual(r2[ma][ma], 1.0)
            for mb in mods:
                self.assertAlmostEqual(cka[ma][mb], cka[mb][ma], places=5)
                self.assertTrue(0.0 <= cka[ma][mb] <= 1.0)
                self.assertTrue(0.0 < p_perm[ma][mb] <= 1.0)
                self.assertTrue(math.isfinite(r2[ma][mb]))

        hl = payload["headline"]
        self.assertGreaterEqual(len(mods), 14)
        self.assertEqual(hl["n_modalities"], len(mods))
        self.assertGreaterEqual(hl["mean_off_diag_cka"], 0.25)
        self.assertGreater(hl["mean_mknn_lift_ratio"], 1.25)
        self.assertGreater(hl["total_off_diag_pairs"], 0)
        self.assertEqual(hl["significant_pairs_p05"], hl["total_off_diag_pairs"])

        lc = payload["loop_convergence"]
        self.assertGreater(lc["loop4_mean_cka"], lc["loop0_mean_cka"])


if __name__ == "__main__":
    unittest.main()
