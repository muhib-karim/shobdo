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

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"


def _load_yaml(path: Path) -> dict | None:
    if yaml is None:
        return None
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise AssertionError(f"Expected YAML mapping in {path}, got {type(data).__name__}")
    return data


def _workflow_on_block(doc: dict) -> dict:
    # PyYAML (YAML 1.1) parses unquoted `on:` as boolean True.
    on_block = doc.get("on")
    if on_block is None:
        on_block = doc.get(True)
    if not isinstance(on_block, dict):
        raise AssertionError(f"Workflow missing 'on' mapping: keys={list(doc.keys())}")
    return on_block


class TestReleaseReadiness(unittest.TestCase):
    def test_pyproject_metadata_version_license_and_zero_core_deps(self) -> None:
        pyproj = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        project = pyproj["project"]
        self.assertEqual(project["name"], "shobdo")
        self.assertIn("version", project.get("dynamic", []))
        self.assertEqual(
            pyproj["tool"]["setuptools"]["dynamic"]["version"]["attr"],
            "shobdo._version.__version__",
        )

        from shobdo._version import __version__

        self.assertEqual(__version__, "1.0.0")

        lic = project["license"]
        lic_val = lic.get("text") if isinstance(lic, dict) else lic
        self.assertEqual(lic_val, "Apache-2.0")
        self.assertEqual(project.get("dependencies"), [])

        extras = project.get("optional-dependencies", {})
        for key in ("onnx", "ocr", "serve", "all", "train"):
            self.assertIn(key, extras, f"Missing optional dependency extra: {key}")

        cff = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
        m = re.search(r'^version:\s*"([^"]+)"', cff, flags=re.MULTILINE)
        self.assertIsNotNone(m)
        self.assertEqual(m.group(1), "1.0.0")

    def test_pyproject_packages_and_package_data_exist_on_disk(self) -> None:
        pyproj = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        includes = pyproj["tool"]["setuptools"]["packages"]["find"]["include"]
        required_pkgs = (
            "shobdo",
            "shobdo_norm",
            "shobdo_voice",
            "shobdo_sense",
            "shobdo_ear",
            "shobdo_read",
            "shobdo_interp",
            "bench",
        )
        for pkg in required_pkgs:
            self.assertTrue(
                any(pat == pkg or pat == f"{pkg}*" for pat in includes),
                f"Package {pkg!r} not matched in [tool.setuptools.packages.find].include: {includes}",
            )
            self.assertTrue((REPO_ROOT / pkg / "__init__.py").is_file(), f"Missing {pkg}/__init__.py")

        pkg_data = pyproj["tool"]["setuptools"].get("package-data", {})
        self.assertIn("registry.v2.json", pkg_data.get("shobdo", []))
        self.assertIn("rules/*.json", pkg_data.get("shobdo", []))
        self.assertIn("en_bn_lexicon.json", pkg_data.get("shobdo_norm", []))
        self.assertIn("lockfile.json", pkg_data.get("bench", []))

        for rel in (
            "shobdo/registry.v2.json",
            "shobdo/rules/phonology_v2.json",
            "shobdo_norm/en_bn_lexicon.json",
            "bench/lockfile.json",
        ):
            p = REPO_ROOT / rel
            self.assertTrue(p.is_file(), f"Missing package-data asset on disk: {rel}")
            json.loads(p.read_text(encoding="utf-8"))

    def test_all_cli_console_scripts_resolve_to_real_callables(self) -> None:
        pyproj = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        scripts = pyproj["project"].get("scripts", {})
        for expected_cmd in ("shobdo", "shobdo-phonology", "shobdo-voice", "shobdo-sense", "shobdo-bench"):
            self.assertIn(expected_cmd, scripts, f"Missing console script {expected_cmd!r}")

        for cmd, target in scripts.items():
            self.assertIn(":", target, f"Malformed console script target for {cmd}: {target!r}")
            mod_name, attr_name = target.split(":", 1)
            mod = importlib.import_module(mod_name)
            fn = getattr(mod, attr_name, None)
            self.assertTrue(callable(fn), f"Console script {cmd} -> {target} did not resolve to a callable")

        # Verify unified `shobdo` CLI exposes all 4 modalities + serve/models/phonology
        from shobdo.cli import main, main_phonology

        help_buf = io.StringIO()
        with contextlib.redirect_stdout(help_buf):
            with self.assertRaises(SystemExit) as ctx:
                main(["--help"])
        self.assertEqual(ctx.exception.code, 0)
        help_txt = help_buf.getvalue()
        for subcmd in ("phonology", "speak", "sense", "ear", "read", "serve", "models"):
            self.assertIn(subcmd, help_txt, f"Unified `shobdo` CLI missing subcommand {subcmd!r}")

        # Smoke-test zero-dependency phonology entrypoint end-to-end
        out_buf = io.StringIO()
        with contextlib.redirect_stdout(out_buf):
            main_phonology(["--json", "বাংলা"])
        trace = json.loads(out_buf.getvalue())
        self.assertIn("symbols", trace)
        self.assertGreater(len(trace["symbols"]), 0)

    def test_ci_workflow_valid_yaml_and_required_gates(self) -> None:
        ci_path = WORKFLOWS_DIR / "ci.yml"
        self.assertTrue(ci_path.is_file())
        raw = ci_path.read_text(encoding="utf-8")
        doc = _load_yaml(ci_path)
        if doc is not None:
            on_block = _workflow_on_block(doc)
            self.assertIn("push", on_block)
            self.assertIn("pull_request", on_block)
            self.assertIn("verify", doc.get("jobs", {}))
            steps = doc["jobs"]["verify"]["steps"]
            self.assertFalse(any(s.get("continue-on-error") for s in steps))
            run_blob = "\n".join(str(s.get("run", "")) for s in steps)
        else:
            run_blob = raw

        required_checks = (
            "unittest discover -s tests -v",
            "tests/test_*.py" if "tests/test_*.py" in run_blob else 'Path("tests").glob("test_*.py")',
            "scripts/verify_provenance.py",
            "scripts/verify_js_parity.py",
            "scripts.reporting.cli --target all --check",
            "scripts/build_report.py --check",
            "scripts/autoresearch_ledger.py --check",
            "bench.runner verify",
            "node",
            "--check",
        )
        for token in required_checks:
            self.assertIn(token, run_blob, f"ci.yml missing required CI gate token: {token!r}")

    def test_pages_workflow_enforces_400mb_and_30mb_fail_closed_gates(self) -> None:
        pages_path = WORKFLOWS_DIR / "pages.yml"
        self.assertTrue(pages_path.is_file())
        raw = pages_path.read_text(encoding="utf-8")
        doc = _load_yaml(pages_path)
        if doc is not None:
            perms = doc.get("permissions", {})
            self.assertEqual(perms.get("pages"), "write")
            self.assertEqual(perms.get("id-token"), "write")
            steps = doc["jobs"]["deploy"]["steps"]
            self.assertFalse(any(s.get("continue-on-error") for s in steps))

        self.assertIn("400_000_000", raw)
        self.assertIn("30_000_000", raw)
        self.assertIn("raise SystemExit", raw)
        self.assertIn("upload-pages-artifact", raw)
        self.assertIn("deploy-pages", raw)

        # Verify current staged web/ directory respects both live caps
        web = REPO_ROOT / "web"
        files = [p for p in web.rglob("*") if p.is_file()]
        self.assertGreater(len(files), 0)
        total = sum(p.stat().st_size for p in files)
        self.assertLess(total, 400_000_000, f"web/ size {total:,} exceeds 400 MB cap")
        for p in files:
            sz = p.stat().st_size
            self.assertLess(sz, 30_000_000, f"{p.relative_to(REPO_ROOT)} ({sz:,} B) exceeds 30 MB cap")

    def test_release_workflow_tag_trigger_build_size_gate_sha256_and_publish(self) -> None:
        rel_path = WORKFLOWS_DIR / "release.yml"
        self.assertTrue(rel_path.is_file())
        raw = rel_path.read_text(encoding="utf-8")
        doc = _load_yaml(rel_path)
        if doc is not None:
            on_block = _workflow_on_block(doc)
            tags = on_block.get("push", {}).get("tags", [])
            self.assertIn("v*", tags, f"release.yml must trigger on v* tags, got {tags!r}")
            jobs = doc.get("jobs", {})
            for job_name in ("verify-gates", "build-and-stage", "github-release", "publish-pypi", "publish-npm"):
                self.assertIn(job_name, jobs, f"release.yml missing job {job_name!r}")
            for job in jobs.values():
                for step in job.get("steps", []):
                    self.assertFalse(step.get("continue-on-error"), f"Non-fail-closed step in release.yml: {step}")

        for required in (
            "python3 -m build",
            "30_000_000",
            "SHA256SUMS.txt",
            "sha256sum -c SHA256SUMS.txt",
            "gh release create",
            "export_rambler_bundle.py",
            "pypa/gh-action-pypi-publish",
            "--provenance",
            "id-token: write",
            "contents: write",
        ):
            self.assertIn(required, raw, f"release.yml missing required token: {required!r}")

    def test_changelog_v1_0_0_entry_comprehensive_and_linked(self) -> None:
        changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        self.assertNotIn("\u2014", changelog, "CHANGELOG.md must not contain em-dashes")
        self.assertIn("## [Unreleased]", changelog)
        self.assertIn("## [1.0.0] - 2026-12-06", changelog)
        self.assertIn("[Unreleased]: https://github.com/muhib-karim/shobdo/compare/v1.0.0...HEAD", changelog)
        self.assertIn("[1.0.0]: https://github.com/muhib-karim/shobdo/compare/v0.3.0...v1.0.0", changelog)

        v1_section = changelog.split("## [1.0.0] - 2026-12-06", 1)[1].split("## [0.3.0]", 1)[0]
        for topic in (
            "Voice v2.0",
            "Sense v2.0",
            "ShobdoEar-FC22",
            "DBNet-Lite",
            "SVTR-LCNet",
            "shobdo_norm",
            "Phonology v2.0",
            "autoresearch/",
            "Studio Pro v2",
            "5 turnkey offline Bangla web apps",
            "Python SDK",
            "@shobdo/phonology",
            "Android/Kotlin",
            "Shobdo-Bench v1.0",
            "paper/shobdo_paper.tex",
        ):
            self.assertIn(topic, v1_section, f"CHANGELOG.md v1.0.0 section missing {topic!r}")


if __name__ == "__main__":
    unittest.main()
