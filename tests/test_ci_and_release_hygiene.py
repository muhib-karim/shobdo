"""CI release gate, Makefile parity, console script import, and CHANGELOG live-telemetry hygiene tests."""

from __future__ import annotations

import csv
import importlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tomllib
import unittest

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CI_PATH = REPO_ROOT / ".github" / "workflows" / "ci.yml"
MAKEFILE_PATH = REPO_ROOT / "Makefile"
CHANGELOG_PATH = REPO_ROOT / "CHANGELOG.md"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
SW_PATH = REPO_ROOT / "web" / "sw.js"

_EM_DASH = "\u2014"

EXPECTED_CONSOLE_SCRIPTS: dict[str, str] = {
    "shobdo": "shobdo.cli:main",
    "shobdo-phonology": "shobdo.cli:main_phonology",
    "shobdo-voice": "shobdo.cli:main_voice",
    "shobdo-sense": "shobdo.cli:main_sense",
    "shobdo-ear": "shobdo.cli:main_ear",
    "shobdo-read": "shobdo.cli:main_read",
    "shobdo-bench": "bench.runner:main",
    "shobdo-mcp": "shobdo.mcp_server:main",
}


class TestCIAndReleaseHygiene(unittest.TestCase):
    def test_zero_em_dashes_across_release_gate_files(self) -> None:
        for path in (CI_PATH, MAKEFILE_PATH, CHANGELOG_PATH, SW_PATH, Path(__file__)):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn(_EM_DASH, text, f"Forbidden em-dash found in {path.relative_to(REPO_ROOT)}")

    def test_ci_workflow_enforces_all_production_ml_release_gates(self) -> None:
        self.assertTrue(CI_PATH.is_file(), f"Missing {CI_PATH}")
        raw = CI_PATH.read_text(encoding="utf-8")

        if yaml is not None:
            doc = yaml.safe_load(raw)
            self.assertIsInstance(doc, dict)
            on_block = doc.get("on", doc.get(True))
            self.assertIsInstance(on_block, dict)
            self.assertIn("push", on_block)
            self.assertIn("pull_request", on_block)
            self.assertTrue(doc.get("concurrency", {}).get("cancel-in-progress"))
            steps = doc["jobs"]["verify"]["steps"]
            self.assertFalse(
                any(step.get("continue-on-error") for step in steps),
                "CI steps must all be fail-closed (no continue-on-error)",
            )
            run_blob = "\n".join(str(step.get("run", "")) for step in steps)
        else:
            run_blob = raw

        required_tokens = (
            "python3 -m unittest discover -s tests -v",
            'Path("tests").glob("test_*.py")',
            "python3 scripts/verify_provenance.py",
            "python3 scripts/verify_js_parity.py",
            "python3 -m scripts.reporting.cli --target all --check",
            "python3 scripts/build_report.py --check",
            "python3 scripts/autoresearch_ledger.py --check",
            "python3 -m bench.runner verify",
            "python3 -m shobdo.openapi_spec --check",
            "python3 scripts/export_hf_release_pack.py --check",
            "run_pure_python_redteam_audit",
            "eval/bangla_linguistic_stress_suite.py",
            "advisories_count",
            "python3 examples/openai_sdk_quickstart.py --dry-run",
            "python3 examples/production_multimodal_pipeline.py --dry-run",
            "npm test --workspaces --if-present",
            '"node", "--check"',
        )
        for token in required_tokens:
            self.assertIn(token, run_blob, f".github/workflows/ci.yml missing required gate token: {token!r}")

        # Verify both red-team and linguistic stress steps explicitly gate on advisories_count == 0
        self.assertGreaterEqual(
            run_blob.count('report["advisories_count"] == 0'),
            2,
            "Both red-team and Bengali linguistic stress CI steps must fail closed on advisories_count != 0",
        )

    def test_makefile_mirrors_new_release_gates_and_dry_runs_cleanly(self) -> None:
        self.assertTrue(MAKEFILE_PATH.is_file(), f"Missing {MAKEFILE_PATH}")
        makefile = MAKEFILE_PATH.read_text(encoding="utf-8")

        phony_match = re.search(r"^\.PHONY:\s*(.+)$", makefile, flags=re.MULTILINE)
        self.assertIsNotNone(phony_match, "Makefile missing .PHONY declaration")
        phony_targets = set(phony_match.group(1).split())

        required_targets = (
            "help",
            "install",
            "doctor",
            "test",
            "test-ts",
            "parity",
            "provenance",
            "bench",
            "redteam",
            "stress",
            "openapi-check",
            "hf-check",
            "charts",
            "report",
            "ci",
            "serve",
            "profile",
        )
        for target in required_targets:
            self.assertIn(target, phony_targets, f"Makefile .PHONY missing target {target!r}")

        help_proc = subprocess.run(["make", "help"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10)
        self.assertEqual(help_proc.returncode, 0, help_proc.stderr)
        for target in ("openapi-check", "hf-check", "stress", "redteam", "ci"):
            self.assertRegex(help_proc.stdout, rf"(?m)^\s+{re.escape(target)}\s+", f"`make help` missing {target!r}")

        dry_run_expectations: dict[str, tuple[str, ...]] = {
            "openapi-check": ("shobdo.openapi_spec --check",),
            "hf-check": ("scripts/export_hf_release_pack.py --check",),
            "redteam": ("run_pure_python_redteam_audit", 'advisories_count"] == 0'),
            "stress": ("eval/bangla_linguistic_stress_suite.py", "--json", 'advisories_count"] == 0'),
            "ci": (
                "shobdo.openapi_spec --check",
                "scripts/export_hf_release_pack.py --check",
                "run_pure_python_redteam_audit",
                "eval/bangla_linguistic_stress_suite.py",
                "examples/openai_sdk_quickstart.py --dry-run",
                "examples/production_multimodal_pipeline.py --dry-run",
                "npm test --workspaces --if-present",
            ),
        }
        for target, snippets in dry_run_expectations.items():
            proc = subprocess.run(["make", "-n", target], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10)
            self.assertEqual(proc.returncode, 0, f"`make -n {target}` failed: {proc.stderr}")
            for snippet in snippets:
                self.assertIn(snippet, proc.stdout, f"`make -n {target}` missing {snippet!r}")

    def test_pyproject_console_scripts_exact_targets_and_clean_imports(self) -> None:
        pyproj = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
        scripts = pyproj.get("project", {}).get("scripts", {})
        self.assertEqual(
            set(scripts.keys()),
            set(EXPECTED_CONSOLE_SCRIPTS.keys()),
            f"Unexpected console script keys: {sorted(scripts.keys())}",
        )

        for cmd, expected_target in EXPECTED_CONSOLE_SCRIPTS.items():
            self.assertEqual(scripts[cmd], expected_target, f"Console script {cmd!r} target drifted")
            mod_name, attr_name = expected_target.split(":", 1)
            mod = importlib.import_module(mod_name)
            fn = getattr(mod, attr_name, None)
            self.assertTrue(callable(fn), f"Console script {cmd} ({expected_target}) is not callable")

    def test_changelog_v1_0_0_matches_live_committed_telemetry(self) -> None:
        changelog = CHANGELOG_PATH.read_text(encoding="utf-8")
        self.assertIn("## [Unreleased]", changelog)
        self.assertIn("## [1.0.0] - 2026-12-06", changelog)
        v1_section = changelog.split("## [1.0.0] - 2026-12-06", 1)[1].split("## [0.3.0]", 1)[0]

        # Live telemetry values directly from committed artifacts (zero hardcoded guesses)
        ear = json.loads((REPO_ROOT / "results" / "telemetry" / "ear_v1.json").read_text(encoding="utf-8"))
        read = json.loads((REPO_ROOT / "results" / "telemetry" / "read_v1.json").read_text(encoding="utf-8"))
        voice = json.loads((REPO_ROOT / "results" / "telemetry" / "voice_v2_reeval.json").read_text(encoding="utf-8"))
        redteam = json.loads((REPO_ROOT / "results" / "telemetry" / "redteam_audit_v1.json").read_text(encoding="utf-8"))
        with (REPO_ROOT / "autoresearch" / "results.tsv").open(encoding="utf-8", newline="") as fh:
            ar_rows = list(csv.DictReader(fh, delimiter="\t"))
        svg_count = len(list((REPO_ROOT / "docs" / "charts").glob("*.svg")))

        ear_subak = f"{ear['benchmarks_streaming_int8_beam8']['subakko_bd_test']['cer_pct']:.2f}%"
        ear_indictts = f"{ear['benchmarks_streaming_int8_beam8']['indictts_in_test']['cer_pct']:.2f}%"
        ear_fleurs = f"{ear['benchmarks_streaming_int8_beam8']['fleurs_bn_test']['cer_pct']:.2f}%"
        read_printed = f"{read['benchmarks_int8']['printed_multifont']['cer_pct']:.2f}%"
        read_wild = f"{read['benchmarks_int8']['wild_camera_printed']['cer_pct']:.2f}%"
        voice_pro = f"{voice['bangla_asr_untruncated']['pro_a_safe_int8']['overall']['per_pct']:.2f}%"
        voice_lite = f"{voice['bangla_asr_untruncated']['lite_v2_safe_int8']['overall']['per_pct']:.2f}%"
        rt_ratio = f"{redteam['cases_passed']}/{redteam['cases_total']}"

        required_v1_metrics = (
            f"Ear {ear['revision']}",
            ear["experiment_id"],
            ear_subak,
            ear_indictts,
            ear_fleurs,
            "Read v2.1",
            read["experiment_id"],
            read_printed,
            read_wild,
            voice_pro,
            voice_lite,
            f"`{len(ar_rows)}` experiments",
            "EXP-SENSE-006",
            "9 new mode records",
            rt_ratio,
            "142/142",
            f"`{svg_count}` telemetry-driven dark-obsidian SVG charts",
            "OpenAPI 3.1.0",
            "/v1/audio/transcriptions",
            "HF_MODEL_HUB_CARD.md",
            "/v1/metrics",
            "shobdo profile",
            "Dockerfile",
            "docker-compose.yml",
            "Studio Pro v2.2",
            "Linguistic X-Ray Lab",
            "17-Figure Interactive Research Explorer",
            "v2_causal_patching_and_act_frontier.svg",
            "v2_sota_pareto_head_to_head.svg",
            "EXP-SOTA-001",
            "BanglaNormalizer",
            "CalibratedRepairGuard",
            "Chrome MV3",
        )
        for token in required_v1_metrics:
            self.assertIn(token, v1_section, f"CHANGELOG.md [1.0.0] missing live metric/capability {token!r}")

        # Ensure stale superseded v1.2 / v2.0 model headlines were refreshed
        for stale in ("Shobdo Ear v1.2", "Shobdo Read v2.0", "`13` experiments", "`238/238`"):
            self.assertNotIn(stale, v1_section, f"CHANGELOG.md [1.0.0] still contains stale token {stale!r}")

    def test_sw_precache_includes_v22_json_assets_and_flagship_svg_exists(self) -> None:
        sw = SW_PATH.read_text(encoding="utf-8")
        for required_asset in (
            "./assets/docs_index.json",
            "./assets/bangla_error_anatomy_v1.json",
            "./assets/causal_interp_v2.json",
            "./assets/sota_baselines_v1.json",
            "./assets/autoresearch_ledger.json",
            "./models/manifest.v2.json",
        ):
            self.assertIn(required_asset, sw, f"web/sw.js missing precache entry {required_asset!r}")
        self.assertTrue(
            (REPO_ROOT / "docs" / "charts" / "v2_pareto_and_multimodal_frontier.svg").is_file(),
            "Missing 28th flagship SVG docs/charts/v2_pareto_and_multimodal_frontier.svg",
        )
        self.assertTrue(
            (REPO_ROOT / "docs" / "charts" / "v2_causal_patching_and_act_frontier.svg").is_file(),
            "Missing 30th flagship SVG docs/charts/v2_causal_patching_and_act_frontier.svg",
        )
        self.assertTrue(
            (REPO_ROOT / "docs" / "charts" / "v2_sota_pareto_head_to_head.svg").is_file(),
            "Missing 31st flagship SVG docs/charts/v2_sota_pareto_head_to_head.svg",
        )


if __name__ == "__main__":
    unittest.main()
