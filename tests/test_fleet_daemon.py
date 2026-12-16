"""Unit tests for Shobdo 24h Colab fleet orchestrator (isolation, kill-switch, packaging, dual-account)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class TestShobdoFleetDaemon(unittest.TestCase):
    def test_default_queue_contracts_include_shobdo_pulse_and_out_dirs(self) -> None:
        from ops.colab_templates.shobdo_fleet_daemon import (
            JobSpec,
            LEAN_TAR_BASE_ROOTS,
            default_frontier_queue,
            package_job_tarball,
        )

        self.assertIn("shobdo_pulse", LEAN_TAR_BASE_ROOTS)
        jobs = {j.job_id: j for j in default_frontier_queue()}
        self.assertIn("EXP-VAD-001", jobs)
        self.assertIn("--out-dir /content/shobdo/out", jobs["EXP-VAD-001"].script_args)
        self.assertIn("--out-dir /content/shobdo/out", jobs["EXP-INTERP-003"].script_args)
        self.assertIn("--out-dir /content/shobdo/out", jobs["EXP-STRESS-001"].script_args)
        self.assertIn("--out-dir /content/shobdo/out", jobs["EXP-SOTA-002"].script_args)
        self.assertNotIn("T4", jobs["EXP-EAR-010"].tiers)

        with tempfile.TemporaryDirectory() as tmp:
            tar_path = package_job_tarball(REPO_ROOT, jobs["EXP-VAD-001"], Path(tmp))
            with tarfile.open(tar_path, "r:gz") as tf:
                names = set(tf.getnames())
            self.assertIn("shobdo_pulse/__init__.py", names)
            self.assertIn("shobdo_pulse/model.py", names)

    def test_foreign_session_isolation_cu_kill_switch_and_account_propagation(self) -> None:
        from ops.colab_templates.shobdo_fleet_daemon import (
            JobSpec,
            ShobdoFleetDaemon,
            build_wave_env,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            slot_dir = root / "slots"
            slot_dir.mkdir()
            (slot_dir / "slot9.json").write_text(
                json.dumps({"foreign-ext": {"name": "foreign-ext", "endpoint": "gpu-t4-foreign"}}),
                encoding="utf-8",
            )
            calls: list[list[str]] = []

            def _mock_colab(args, timeout_sec=45.0):
                calls.append(list(args))
                if args == ["sessions"]:
                    return (
                        0,
                        "[rambler-opt] m-hm-foreign-1 | Hardware: CPU | Shape: High-RAM | Variant: DEFAULT\n"
                        "[?] gpu-t4-ext-2 | Hardware: T4 | Shape: Standard | Variant: GPU\n",
                        "",
                    )
                if args == ["usage"]:
                    return 0, "Current balance: 180.00 compute units\nUsage rate: 2.00/hr\nActive assignments: 2\n", ""
                return 0, "", ""

            job = JobSpec(
                job_id="EXP-TEST-1",
                session_name="shobdo-ar-test-1",
                script="scripts/autoresearch_pulse_vad.py",
                tiers=("T4",),
                out_dir="results/telemetry/ar_pulse_001",
                downloads=("pulse_v1.json",),
            )
            daemon = ShobdoFleetDaemon(
                [job],
                repo_root=REPO_ROOT,
                slot_dir=slot_dir,
                state_file=root / "state.json",
                tar_dir=root / "tars",
                max_account_slots=5,
                min_cu_reserve=250.0,
                colab_account="karim",
                colab_runner=_mock_colab,
                process_scanner=lambda _d, _p: [],
                pid_alive_fn=lambda _p: False,
            )

            # Assert foreign-session stop is strictly forbidden
            with self.assertRaises(PermissionError):
                daemon.stop_owned_session("foreign-ext", slot_dir / "slot9.json")
            self.assertFalse(any("stop" in c for c in calls))

            # Assert CU reserve kill-switch blocks launches when balance < 250 CU
            state = daemon.sweep()
            self.assertTrue(state["cu_kill_switch_triggered"])
            self.assertEqual(state["config"]["colab_account"], "karim")
            self.assertEqual(state["inventory"]["foreign_active_count"], 2)
            self.assertEqual(state["last_sweep"]["launched"], [])

            env = build_wave_env(job, colab_account="karim")
            self.assertEqual(env["COLAB_ACCOUNT"], "karim")


if __name__ == "__main__":
    unittest.main()
