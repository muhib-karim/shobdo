"""Release readiness contract tests for Shobdo v1.0.0 packaging, CI/Pages/Release workflows, CLI, and CHANGELOG."""
from __future__ import annotations

import contextlib
import importlib
import io
import json
from pathlib import Path
import re
import tomllib
import unittest

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore[assignment]

from tests._helpers import EM_DASH, REPO_ROOT

WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"


def _load_yaml(path: Path) -> dict | None:
    if yaml is None:
        return None
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _workflow_on_block(doc: dict) -> dict:
    on_block = doc.get("on", doc.get(True))
    assert isinstance(on_block, dict)
    return on_block


class TestReleaseReadiness(unittest.TestCase):
    def test_pyproject_metadata_version_license_and_zero_core_deps(self) -> None:
        pyproj = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        project = pyproj["project"]
        self.assertEqual(project["name"], "shobdo")
        self.assertIn("version", project.get("dynamic", []))
        self.assertEqual(pyproj["tool"]["setuptools"]["dynamic"]["version"]["attr"], "shobdo._version.__version__")
        from shobdo._version import __version__
        self.assertEqual(__version__, "2.0.0")
        lic = project["license"]
        self.assertEqual(lic.get("text") if isinstance(lic, dict) else lic, "Apache-2.0")
        self.assertEqual(project.get("dependencies"), [])
        for key in ("onnx", "ocr", "serve", "all", "train"):
            self.assertIn(key, project.get("optional-dependencies", {}))
        m = re.search(r'^version:\s*"([^"]+)"', (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8"), flags=re.MULTILINE)
        self.assertIsNotNone(m)
        self.assertEqual(m.group(1), "2.0.0")

    def test_pyproject_packages_and_package_data_exist_on_disk(self) -> None:
        pyproj = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        includes = pyproj["tool"]["setuptools"]["packages"]["find"]["include"]
        for pkg in ("shobdo", "shobdo_norm", "shobdo_voice", "shobdo_sense", "shobdo_ear", "shobdo_read", "shobdo_interp", "bench"):
            self.assertTrue(any(pat in (pkg, f"{pkg}*") for pat in includes))
            self.assertTrue((REPO_ROOT / pkg / "__init__.py").is_file())
        pkg_data = pyproj["tool"]["setuptools"].get("package-data", {})
        for pkg, key in (("shobdo", "registry.v2.json"), ("shobdo", "rules/*.json"), ("shobdo_norm", "en_bn_lexicon.json"), ("bench", "lockfile.json")):
            self.assertIn(key, pkg_data.get(pkg, []))
        for rel in ("shobdo/registry.v2.json", "shobdo/rules/phonology_v2.json", "shobdo_norm/en_bn_lexicon.json", "bench/lockfile.json"):
            p = REPO_ROOT / rel
            self.assertTrue(p.is_file())
            json.loads(p.read_text(encoding="utf-8"))

    def test_all_cli_console_scripts_resolve_to_real_callables(self) -> None:
        scripts = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"].get("scripts", {})
        for cmd in ("shobdo", "shobdo-phonology", "shobdo-voice", "shobdo-sense", "shobdo-bench"):
            self.assertIn(cmd, scripts)
        for target in scripts.values():
            self.assertIn(":", target)
            mod_name, attr_name = target.split(":", 1)
            self.assertTrue(callable(getattr(importlib.import_module(mod_name), attr_name, None)))
        from shobdo.cli import main, main_phonology
        help_buf = io.StringIO()
        with contextlib.redirect_stdout(help_buf), self.assertRaises(SystemExit) as ctx:
            main(["--help"])
        self.assertEqual(ctx.exception.code, 0)
        for subcmd in ("phonology", "speak", "sense", "ear", "read", "serve", "models"):
            self.assertIn(subcmd, help_buf.getvalue())
        out_buf = io.StringIO()
        with contextlib.redirect_stdout(out_buf):
            main_phonology(["--json", "বাংলা"])
        self.assertGreater(len(json.loads(out_buf.getvalue())["symbols"]), 0)

    def test_ci_workflow_valid_yaml_and_required_gates(self) -> None:
        ci_path = WORKFLOWS_DIR / "ci.yml"
        self.assertTrue(ci_path.is_file())
        raw, doc = ci_path.read_text(encoding="utf-8"), _load_yaml(ci_path)
        if doc is not None:
            on_block = _workflow_on_block(doc)
            self.assertTrue("push" in on_block and "pull_request" in on_block and "verify" in doc.get("jobs", {}))
            steps = doc["jobs"]["verify"]["steps"]
            self.assertFalse(any(s.get("continue-on-error") for s in steps))
            run_blob = "\n".join(str(s.get("run", "")) for s in steps)
        else:
            run_blob = raw
        for token in ("unittest discover -s tests -v", "tests/test_*.py" if "tests/test_*.py" in run_blob else 'Path("tests").glob("test_*.py")',
                      "scripts/verify_provenance.py", "scripts/verify_js_parity.py", "scripts.reporting.cli --target all --check",
                      "scripts/build_report.py --check", "scripts/autoresearch_ledger.py --check", "bench.runner verify", "node", "--check"):
            self.assertIn(token, run_blob)

    def test_pages_workflow_enforces_400mb_and_30mb_fail_closed_gates(self) -> None:
        pages_path = WORKFLOWS_DIR / "pages.yml"
        self.assertTrue(pages_path.is_file())
        raw, doc = pages_path.read_text(encoding="utf-8"), _load_yaml(pages_path)
        if doc is not None:
            self.assertEqual((doc.get("permissions", {}).get("pages"), doc.get("permissions", {}).get("id-token")), ("write", "write"))
            self.assertFalse(any(s.get("continue-on-error") for s in doc["jobs"]["deploy"]["steps"]))
        for tok in ("400_000_000", "30_000_000", "raise SystemExit", "upload-pages-artifact", "deploy-pages"):
            self.assertIn(tok, raw)
        files = [p for p in (REPO_ROOT / "web").rglob("*") if p.is_file()]
        self.assertTrue(len(files) > 0 and sum(p.stat().st_size for p in files) < 400_000_000)
        for p in files:
            self.assertLess(p.stat().st_size, 30_000_000)

    def test_release_workflow_tag_trigger_build_size_gate_sha256_and_publish(self) -> None:
        rel_path = WORKFLOWS_DIR / "release.yml"
        self.assertTrue(rel_path.is_file())
        raw, doc = rel_path.read_text(encoding="utf-8"), _load_yaml(rel_path)
        if doc is not None:
            self.assertIn("v*", _workflow_on_block(doc).get("push", {}).get("tags", []))
            jobs = doc.get("jobs", {})
            for job_name in ("verify-gates", "build-and-stage", "github-release", "publish-pypi", "publish-npm"):
                self.assertIn(job_name, jobs)
            for job in jobs.values():
                self.assertFalse(any(step.get("continue-on-error") for step in job.get("steps", [])))
        for req in ("python3 -m build", "30_000_000", "SHA256SUMS.txt", "sha256sum -c SHA256SUMS.txt", "gh release create",
                    "export_rambler_bundle.py", "pypa/gh-action-pypi-publish", "--provenance", "id-token: write", "contents: write"):
            self.assertIn(req, raw)

    def test_changelog_v1_0_0_entry_comprehensive_and_linked(self) -> None:
        changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        self.assertNotIn(EM_DASH, changelog)
        for tok in ("## [Unreleased]", "## [2.0.0] - 2026-12-16", "## [1.0.0] - 2026-12-06", "[Unreleased]: https://github.com/muhib-karim/shobdo/compare/v2.0.0...HEAD",
                    "[2.0.0]: https://github.com/muhib-karim/shobdo/compare/v1.0.0...v2.0.0",
                    "[1.0.0]: https://github.com/muhib-karim/shobdo/compare/v0.3.0...v1.0.0"):
            self.assertIn(tok, changelog)
        v1_section = changelog.split("## [1.0.0] - 2026-12-06", 1)[1].split("## [0.3.0]", 1)[0]
        for topic in ("Voice v2.0", "Sense v2.0", "ShobdoEar-FC22", "DBNet-Lite", "SVTR-LCNet", "shobdo_norm", "Phonology v2.0",
                      "autoresearch/", "Studio Pro v2", "5 turnkey offline Bangla web apps", "Python SDK", "@shobdo/phonology",
                      "Android/Kotlin", "Shobdo-Bench v1.0", "paper/shobdo_paper.tex"):
            self.assertIn(topic, v1_section)


if __name__ == "__main__":
    unittest.main()
