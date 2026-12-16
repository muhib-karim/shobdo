"""Unit & integration tests for Shobdo-Bench v3.0 Axes 11 & 12 and backward compatibility."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tests._helpers import REPO_ROOT


class TestShobdoBenchAxes11And12(unittest.TestCase):
    def test_axis_11_runs_cleanly_on_committed_fallback_and_synthetic_live_stress(self) -> None:
        from bench import axis_11_robustness
        with tempfile.TemporaryDirectory() as tmp:
            res = axis_11_robustness.run(robustness_path=Path(tmp) / "missing_stress.json")
            self.assertTrue(res["axis"] == 11 and res["name"] == "multimodal_degradation_robustness" and res["status"] == "ok")
            for k in ("strict_json_finite", "robustness_unit_probes_ok", "ear_kn3_lm_monotonic_all_3_splits", "ocr_wild_camera_beats_tesseract"):
                self.assertTrue(res["gates"][k])
            json.dumps(res, ensure_ascii=False, allow_nan=False)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "stress_dry"
            proc = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "colab_exp_multimodal_stress.py"), "--dry-run", "--out-dir", str(out_dir)], cwd=REPO_ROOT, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            dry_json = out_dir / "multimodal_robustness_v1.json"
            dry_p = json.loads(dry_json.read_text(encoding="utf-8"))
            self.assertTrue(dry_p["dry_run"] and not axis_11_robustness.run(robustness_path=dry_json)["gates"]["multimodal_stress_not_dry_run"])
            live_j = Path(tmp) / "stress_live.json"
            live_j.write_text(json.dumps({**dry_p, "dry_run": False}), encoding="utf-8")
            rl = axis_11_robustness.run(robustness_path=live_j)
            self.assertTrue(rl["metrics"]["multimodal_stress_live"] and rl["gates"]["strict_json_finite"])

    def test_axis_12_runs_cleanly_on_causal_interp_and_sae_fixture(self) -> None:
        from bench import axis_12_mechanistic_steering
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            res = axis_12_mechanistic_steering.run(sae_interp_path=td / "missing_sae.json")
            self.assertTrue(res["axis"] == 12 and res["name"] == "mechanistic_circuit_and_steering" and res["status"] == "ok")
            for k in ("fisher_crystallize_then_canonicalize", "causal_mediation_monotonic_loops_1_to_4", "loop4_valid_flip_rate_100pct",
                      "act_positive_flop_savings_bounded_cer", "mechanistic_math_invariants_ok", "strict_json_finite"):
                self.assertTrue(res["gates"][k])
            self.assertEqual(axis_12_mechanistic_steering.run(causal_interp_path=td / "missing_causal.json", sae_interp_path=td / "missing_sae.json")["status"], "pending_colab_telemetry")

    def test_bench_runner_v3_registry_and_strict_v1_v2_backward_compat(self) -> None:
        from bench.runner import AXES, AXES_V2, AXES_V3, list_axes, run_axis, run_suite
        self.assertEqual((len(AXES), len(AXES_V2), len(AXES_V3), len(list_axes("v1")), len(list_axes("v2"))), (8, 10, 12, 8, 10))
        ax3 = list_axes("v3")
        self.assertEqual((len(ax3), [a["id"] for a in ax3], ax3[10]["slug"], ax3[11]["slug"]), (12, list(range(1, 13)), "11_robustness", "12_mechanistic_steering"))
        self.assertEqual((run_axis(11)["axis"], run_axis(11)["status"], run_axis(12)["axis"], run_axis(12)["status"]), (11, "ok", 12, "ok"))
        s1, s2, s3 = run_suite("all", suite="v1"), run_suite("all", suite="v2"), run_suite("all", suite="v3")
        self.assertEqual((s1["schema_version"], len(s1["axes"]), s2["schema_version"], s2["suite"], len(s2["axes"]), s3["schema_version"], s3["suite"], len(s3["axes"])), (1, 8, 2, "v2", 10, 3, "v3", 12))
        json.dumps(s3, ensure_ascii=False, allow_nan=False)
        proc = subprocess.run([sys.executable, "-m", "bench.runner", "run", "--axis", "11,12"], cwd=REPO_ROOT, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        co = json.loads(proc.stdout)
        self.assertEqual((co["schema_version"], co["suite"], [a["axis"] for a in co["axes"]]), (3, "v3", [11, 12]))


if __name__ == "__main__":
    unittest.main()
