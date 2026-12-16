"""CI release gate, Makefile parity, console script import, and CHANGELOG live-telemetry hygiene tests."""
from __future__ import annotations

import csv
import importlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tomllib
import unittest

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore[assignment]

from tests._helpers import EM_DASH, REPO_ROOT

CI_PATH, MAKEFILE_PATH, CHANGELOG_PATH, PYPROJECT_PATH, SW_PATH = (
    REPO_ROOT / ".github" / "workflows" / "ci.yml", REPO_ROOT / "Makefile", REPO_ROOT / "CHANGELOG.md", REPO_ROOT / "pyproject.toml", REPO_ROOT / "web" / "sw.js",
)
EXPECTED_CONSOLE_SCRIPTS = {
    "shobdo": "shobdo.cli:main", "shobdo-phonology": "shobdo.cli:main_phonology", "shobdo-voice": "shobdo.cli:main_voice",
    "shobdo-sense": "shobdo.cli:main_sense", "shobdo-ear": "shobdo.cli:main_ear", "shobdo-read": "shobdo.cli:main_read",
    "shobdo-bench": "bench.runner:main", "shobdo-mcp": "shobdo.mcp_server:main",
    "shobdo-clear": "shobdo.cli:main_clear", "shobdo-echo": "shobdo.cli:main_echo", "shobdo-bridge": "shobdo.cli:main_bridge",
    "shobdo-vibe": "shobdo.cli:main_vibe", "shobdo-rank": "shobdo.cli:main_rank",
}


class TestCIAndReleaseHygiene(unittest.TestCase):
    def test_zero_em_dashes_across_release_gate_files(self) -> None:
        for path in (CI_PATH, MAKEFILE_PATH, CHANGELOG_PATH, SW_PATH, Path(__file__)):
            self.assertNotIn(EM_DASH, path.read_text(encoding="utf-8"), path.name)

    def test_ci_workflow_enforces_all_production_ml_release_gates(self) -> None:
        self.assertTrue(CI_PATH.is_file())
        raw = CI_PATH.read_text(encoding="utf-8")
        if yaml is not None:
            doc = yaml.safe_load(raw)
            on_block = doc.get("on", doc.get(True))
            self.assertTrue(isinstance(doc, dict) and isinstance(on_block, dict) and "push" in on_block and "pull_request" in on_block)
            self.assertTrue(doc.get("concurrency", {}).get("cancel-in-progress"))
            steps = doc["jobs"]["verify"]["steps"]
            self.assertFalse(any(step.get("continue-on-error") for step in steps))
            run_blob = "\n".join(str(step.get("run", "")) for step in steps)
        else:
            run_blob = raw
        for tok in (
            "python3 -m unittest discover -s tests -v", 'Path("tests").glob("test_*.py")', "python3 scripts/verify_provenance.py",
            "python3 scripts/verify_js_parity.py", "python3 -m scripts.reporting.cli --target all --check", "python3 scripts/build_report.py --check",
            "python3 scripts/autoresearch_ledger.py --check", "python3 -m bench.runner verify", "python3 -m shobdo.openapi_spec --check",
            "python3 scripts/export_hf_release_pack.py --check", "run_pure_python_redteam_audit", "eval/bangla_linguistic_stress_suite.py",
            "advisories_count", "python3 examples/openai_sdk_quickstart.py --dry-run", "python3 examples/production_multimodal_pipeline.py --dry-run",
            "npm test --workspaces --if-present", '"node", "--check"',
        ):
            self.assertIn(tok, run_blob)
        self.assertGreaterEqual(run_blob.count('report["advisories_count"] == 0'), 2)

    def test_makefile_mirrors_new_release_gates_and_dry_runs_cleanly(self) -> None:
        self.assertTrue(MAKEFILE_PATH.is_file())
        m = re.search(r"^\.PHONY:\s*(.+)$", MAKEFILE_PATH.read_text(encoding="utf-8"), flags=re.MULTILINE)
        self.assertIsNotNone(m)
        phony = set(m.group(1).split())
        for t in ("help", "install", "doctor", "test", "test-ts", "parity", "provenance", "bench", "redteam", "stress", "openapi-check", "hf-check", "charts", "report", "ci", "serve", "profile"):
            self.assertIn(t, phony)
        expected = {
            "openapi-check": ("shobdo.openapi_spec --check",), "hf-check": ("scripts/export_hf_release_pack.py --check",),
            "redteam": ("run_pure_python_redteam_audit", 'advisories_count"] == 0'),
            "stress": ("eval/bangla_linguistic_stress_suite.py", "--json", 'advisories_count"] == 0'),
            "ci": ("shobdo.openapi_spec --check", "scripts/export_hf_release_pack.py --check", "run_pure_python_redteam_audit",
                   "eval/bangla_linguistic_stress_suite.py", "examples/openai_sdk_quickstart.py --dry-run", "examples/production_multimodal_pipeline.py --dry-run", "npm test --workspaces --if-present"),
        }
        if shutil.which("make") is None:
            mk_exp = MAKEFILE_PATH.read_text(encoding="utf-8")
            for k, v in (("$(PYTHON)", "python3"), ("$(NODE)", "node"), ("$(NPM)", "npm")):
                mk_exp = mk_exp.replace(k, v)
            for target, snippets in expected.items():
                self.assertIn(f"{target}:", mk_exp)
                for sn in snippets:
                    self.assertIn(sn, mk_exp)
            return
        help_p = subprocess.run(["make", "help"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10)
        self.assertEqual(help_p.returncode, 0, help_p.stderr)
        for t in ("openapi-check", "hf-check", "stress", "redteam", "ci"):
            self.assertRegex(help_p.stdout, rf"(?m)^\s+{re.escape(t)}\s+")
        for target, snippets in expected.items():
            p = subprocess.run(["make", "-n", target], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10)
            self.assertEqual(p.returncode, 0, p.stderr)
            for sn in snippets:
                self.assertIn(sn, p.stdout)

    def test_pyproject_console_scripts_exact_targets_and_clean_imports(self) -> None:
        scripts = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8")).get("project", {}).get("scripts", {})
        self.assertEqual(set(scripts.keys()), set(EXPECTED_CONSOLE_SCRIPTS.keys()))
        for cmd, expected_target in EXPECTED_CONSOLE_SCRIPTS.items():
            self.assertEqual(scripts[cmd], expected_target)
            mod_name, attr_name = expected_target.split(":", 1)
            self.assertTrue(callable(getattr(importlib.import_module(mod_name), attr_name, None)))

    def test_changelog_v1_0_0_matches_live_committed_telemetry(self) -> None:
        changelog = CHANGELOG_PATH.read_text(encoding="utf-8")
        self.assertTrue("## [Unreleased]" in changelog and "## [2.0.0] - 2026-12-16" in changelog and "## [1.0.0] - 2026-12-06" in changelog)
        v2_and_v1 = changelog.split("## [2.0.0] - 2026-12-16", 1)[1].split("## [0.3.0]", 1)[0]
        v1 = changelog.split("## [1.0.0] - 2026-12-06", 1)[1].split("## [0.3.0]", 1)[0]
        ear, read, voice, redteam = (json.loads((REPO_ROOT / "results" / "telemetry" / f).read_text(encoding="utf-8"))
                                     for f in ("ear_v1.json", "read_v1.json", "voice_v2_reeval.json", "redteam_audit_v1.json"))
        with (REPO_ROOT / "autoresearch" / "results.tsv").open(encoding="utf-8", newline="") as fh:
            ar_rows = list(csv.DictReader(fh, delimiter="\t"))
        svg_count = len(list((REPO_ROOT / "docs" / "charts").glob("*.svg")))
        for tok in (
            f"Ear {ear['revision']}", ear["experiment_id"], f"{ear['benchmarks_streaming_int8_beam8']['subakko_bd_test']['cer_pct']:.2f}%",
            f"{ear['benchmarks_streaming_int8_beam8']['indictts_in_test']['cer_pct']:.2f}%", f"{ear['benchmarks_streaming_int8_beam8']['fleurs_bn_test']['cer_pct']:.2f}%",
            "Read v2.1", read["experiment_id"], f"{read['benchmarks_int8']['printed_multifont']['cer_pct']:.2f}%", f"{read['benchmarks_int8']['wild_camera_printed']['cer_pct']:.2f}%",
            f"{voice['bangla_asr_untruncated']['pro_a_safe_int8']['overall']['per_pct']:.2f}%", f"{voice['bangla_asr_untruncated']['lite_v2_safe_int8']['overall']['per_pct']:.2f}%",
            "EXP-SENSE-006", "9 new mode records", "142/142",
            "OpenAPI 3.1.0", "/v1/audio/transcriptions", "HF_MODEL_HUB_CARD.md", "/v1/metrics",
            "shobdo profile", "Dockerfile", "docker-compose.yml", "Studio Pro v2.2", "Linguistic X-Ray Lab", "17-Figure Interactive Research Explorer",
            "v2_causal_patching_and_act_frontier.svg", "v2_sota_pareto_head_to_head.svg", "EXP-SOTA-001", "BanglaNormalizer", "CalibratedRepairGuard", "Chrome MV3",
        ):
            self.assertIn(tok, v1)
        for live_tok in (f"`{len(ar_rows)}` experiments", f"{redteam['cases_passed']}/{redteam['cases_total']}", f"`{svg_count}` telemetry-driven dark-obsidian SVG charts"):
            self.assertIn(live_tok, v2_and_v1)
        for stale in ("Shobdo Ear v1.2", "Shobdo Read v2.0", "`13` experiments", "`238/238`"):
            self.assertNotIn(stale, v1)

    def test_sw_precache_includes_v22_json_assets_and_flagship_svg_exists(self) -> None:
        sw = SW_PATH.read_text(encoding="utf-8")
        for req in ("./assets/docs_index.json", "./assets/bangla_error_anatomy_v1.json", "./assets/causal_interp_v2.json", "./assets/sota_baselines_v1.json", "./assets/autoresearch_ledger.json", "./models/manifest.v2.json"):
            self.assertIn(req, sw)
        for name in ("v2_pareto_and_multimodal_frontier.svg", "v2_causal_patching_and_act_frontier.svg", "v2_sota_pareto_head_to_head.svg"):
            self.assertTrue((REPO_ROOT / "docs" / "charts" / name).is_file())


if __name__ == "__main__":
    unittest.main()
