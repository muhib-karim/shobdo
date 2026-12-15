"""Unit & integration tests for Shobdo-Bench v3.0 Axes 11 & 12 and backward compatibility."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class TestShobdoBenchAxes11And12(unittest.TestCase):
    def test_axis_11_runs_cleanly_on_committed_fallback_and_synthetic_live_stress(self) -> None:
        from bench import axis_11_robustness

        # 1. Committed fallback telemetry (even when multimodal_robustness_v1.json is absent)
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            res = axis_11_robustness.run(robustness_path=tdir / "missing_stress.json")
            self.assertEqual(res["axis"], 11)
            self.assertEqual(res["name"], "multimodal_degradation_robustness")
            self.assertEqual(res["status"], "ok")
            self.assertTrue(res["gates"]["strict_json_finite"])
            self.assertTrue(res["gates"]["robustness_unit_probes_ok"])
            self.assertTrue(res["gates"]["ear_kn3_lm_monotonic_all_3_splits"])
            self.assertTrue(res["gates"]["ocr_wild_camera_beats_tesseract"])
            json.dumps(res, ensure_ascii=False, allow_nan=False)

        # 2. Dry-run multimodal stress fixture -> degrades cleanly on multimodal_stress_not_dry_run
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "stress_dry"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "colab_exp_multimodal_stress.py"),
                    "--dry-run",
                    "--out-dir",
                    str(out_dir),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            dry_json = out_dir / "multimodal_robustness_v1.json"
            self.assertTrue(dry_json.is_file())
            dry_payload = json.loads(dry_json.read_text(encoding="utf-8"))
            self.assertTrue(dry_payload["dry_run"])

            res_dry = axis_11_robustness.run(robustness_path=dry_json)
            self.assertFalse(res_dry["gates"]["multimodal_stress_not_dry_run"])

            # Simulate live stress completion by flipping dry_run=False
            live_payload = dict(dry_payload)
            live_payload["dry_run"] = False
            live_json = Path(tmp) / "stress_live.json"
            live_json.write_text(json.dumps(live_payload), encoding="utf-8")
            res_live = axis_11_robustness.run(robustness_path=live_json)
            self.assertTrue(res_live["metrics"]["multimodal_stress_live"])
            self.assertTrue(res_live["gates"]["strict_json_finite"])

    def test_axis_12_runs_cleanly_on_causal_interp_and_sae_fixture(self) -> None:
        from bench import axis_12_mechanistic_steering

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # Without sae_interp_v1.json -> still passes Axis 12 via EXP-INTERP-002
            res = axis_12_mechanistic_steering.run(sae_interp_path=tdir / "missing_sae.json")
            self.assertEqual(res["axis"], 12)
            self.assertEqual(res["name"], "mechanistic_circuit_and_steering")
            self.assertEqual(res["status"], "ok")
            self.assertTrue(res["gates"]["fisher_crystallize_then_canonicalize"])
            self.assertTrue(res["gates"]["causal_mediation_monotonic_loops_1_to_4"])
            self.assertTrue(res["gates"]["loop4_valid_flip_rate_100pct"])
            self.assertTrue(res["gates"]["act_positive_flop_savings_bounded_cer"])
            self.assertTrue(res["gates"]["mechanistic_math_invariants_ok"])
            self.assertTrue(res["gates"]["strict_json_finite"])

            # Missing causal_interp_v2.json -> pending_colab_telemetry
            res_missing = axis_12_mechanistic_steering.run(
                causal_interp_path=tdir / "missing_causal.json",
                sae_interp_path=tdir / "missing_sae.json",
            )
            self.assertEqual(res_missing["status"], "pending_colab_telemetry")

    def test_bench_runner_v3_registry_and_strict_v1_v2_backward_compat(self) -> None:
        from bench.runner import AXES, AXES_V2, AXES_V3, list_axes, run_axis, run_suite

        self.assertEqual(len(AXES), 8)
        self.assertEqual(len(AXES_V2), 10)
        self.assertEqual(len(AXES_V3), 12)

        self.assertEqual(len(list_axes("v1")), 8)
        self.assertEqual(len(list_axes("v2")), 10)
        axes_v3 = list_axes("v3")
        self.assertEqual(len(axes_v3), 12)
        self.assertEqual([a["id"] for a in axes_v3], list(range(1, 13)))
        self.assertEqual(axes_v3[10]["slug"], "11_robustness")
        self.assertEqual(axes_v3[11]["slug"], "12_mechanistic_steering")

        r11 = run_axis(11)
        r12 = run_axis(12)
        self.assertEqual(r11["axis"], 11)
        self.assertEqual(r11["status"], "ok")
        self.assertEqual(r12["axis"], 12)
        self.assertEqual(r12["status"], "ok")

        s1 = run_suite("all", suite="v1")
        s2 = run_suite("all", suite="v2")
        s3 = run_suite("all", suite="v3")
        self.assertEqual(s1["schema_version"], 1)
        self.assertEqual(len(s1["axes"]), 8)
        self.assertEqual(s2["schema_version"], 2)
        self.assertEqual(s2["suite"], "v2")
        self.assertEqual(len(s2["axes"]), 10)
        self.assertEqual(s3["schema_version"], 3)
        self.assertEqual(s3["suite"], "v3")
        self.assertEqual(len(s3["axes"]), 12)
        json.dumps(s3, ensure_ascii=False, allow_nan=False)

        proc = subprocess.run(
            [sys.executable, "-m", "bench.runner", "run", "--axis", "11,12"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        cli_out = json.loads(proc.stdout)
        self.assertEqual(cli_out["schema_version"], 3)
        self.assertEqual(cli_out["suite"], "v3")
        self.assertEqual([a["axis"] for a in cli_out["axes"]], [11, 12])


if __name__ == "__main__":
    unittest.main()
