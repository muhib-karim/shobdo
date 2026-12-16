"""Pure-Python packaging, version synchronization, package-data, and CLI entrypoint verifier."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tomllib
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def verify_packaging(repo_root: Path = REPO_ROOT, *, run_help_smoke: bool = True) -> dict[str, Any]:
    """Verify pyproject.toml metadata, cross-file version sync, package-data files, and CLI entrypoints."""
    errors: list[str] = []
    pyproject_path = repo_root / "pyproject.toml"
    pyproject = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))

    from shobdo._version import __model_schema_version__, __version__

    # 1. Cross-file version synchronization
    citation_txt = (repo_root / "CITATION.cff").read_text(encoding="utf-8")
    m_cit = re.search(r'^version:\s*["\']?([^"\'\s]+)["\']?', citation_txt, flags=re.MULTILINE)
    cit_ver = m_cit.group(1) if m_cit else None
    if cit_ver != __version__:
        errors.append(f"CITATION.cff version {cit_ver!r} != shobdo.__version__ {__version__!r}")

    root_pkg = json.loads((repo_root / "package.json").read_text(encoding="utf-8"))
    if root_pkg.get("version") != __version__:
        errors.append(f"package.json version {root_pkg.get('version')!r} != {__version__!r}")

    ws_versions: dict[str, str] = {}
    for pkg_json in sorted((repo_root / "packages").glob("*/package.json")):
        pdata = json.loads(pkg_json.read_text(encoding="utf-8"))
        ws_versions[pdata.get("name", pkg_json.parent.name)] = str(pdata.get("version", ""))
        if pdata.get("version") != __version__:
            errors.append(f"{pkg_json.relative_to(repo_root)} version {pdata.get('version')!r} != {__version__!r}")

    manifest = json.loads((repo_root / "web" / "models" / "manifest.v2.json").read_text(encoding="utf-8"))
    if str(manifest.get("release_tag", "")).lstrip("v") != __version__:
        errors.append(f"manifest.v2.json release_tag {manifest.get('release_tag')!r} != v{__version__}")

    registry = json.loads((repo_root / "shobdo" / "registry.v2.json").read_text(encoding="utf-8"))
    if str(registry.get("release_tag", "")).lstrip("v") != __version__:
        errors.append(f"shobdo/registry.v2.json release_tag {registry.get('release_tag')!r} != v{__version__}")

    # 2. Declared packages & package-data files exist on disk
    find_cfg = pyproject.get("tool", {}).get("setuptools", {}).get("packages", {}).get("find", {})
    included_globs = find_cfg.get("include", [])
    verified_packages: list[str] = []
    for pat in included_globs:
        pkg_name = pat.rstrip("*")
        pkg_dir = repo_root / pkg_name
        if not (pkg_dir.is_dir() and (pkg_dir / "__init__.py").is_file()):
            errors.append(f"Declared package missing __init__.py: {pkg_name}")
        else:
            verified_packages.append(pkg_name)

    pkg_data_cfg = pyproject.get("tool", {}).get("setuptools", {}).get("package-data", {})
    verified_data_files: list[str] = []
    for pkg_name, patterns in pkg_data_cfg.items():
        base = repo_root / pkg_name
        for pat in patterns:
            matches = sorted(p for p in base.glob(pat) if p.is_file())
            if not matches:
                errors.append(f"package-data pattern {pkg_name}:{pat} matched 0 files")
            else:
                verified_data_files.extend(str(p.relative_to(repo_root)) for p in matches)

    # 3. Declared console script entrypoints resolve & execute --help cleanly
    scripts_cfg = pyproject.get("project", {}).get("scripts", {})
    verified_scripts: list[str] = []
    for cli_name, target in sorted(scripts_cfg.items()):
        if ":" not in target:
            errors.append(f"Malformed script target for {cli_name}: {target!r}")
            continue
        mod_name, attr_name = target.split(":", 1)
        try:
            mod = importlib.import_module(mod_name)
            fn = getattr(mod, attr_name)
            if not callable(fn):
                errors.append(f"Entrypoint {cli_name} -> {target} is not callable")
                continue
        except Exception as exc:
            errors.append(f"Failed importing entrypoint {cli_name} -> {target}: {exc}")
            continue
        if run_help_smoke:
            code = f"import sys, {mod_name}; sys.argv = [{cli_name!r}, '--help']; {mod_name}.{attr_name}()"
            proc = subprocess.run(
                [sys.executable, "-c", code],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                timeout=15,
            )
            if proc.returncode != 0:
                errors.append(f"Entrypoint {cli_name} --help exited {proc.returncode}: {proc.stderr.strip()}")
                continue
        verified_scripts.append(cli_name)

    # 4. Public top-level shobdo package exports import cleanly
    import shobdo as shobdo_pkg
    for sym in ("__version__", "Phonology", "VoiceONNX", "SenseONNX", "EarONNX", "ReadONNX", "VibeONNX", "RankONNX", "ShobdoPipeline", "CalibratedRepairGuard"):
        if not hasattr(shobdo_pkg, sym):
            errors.append(f"shobdo.__init__ missing expected public export {sym!r}")

    return {
        "ok": len(errors) == 0,
        "version": __version__,
        "model_schema_version": __model_schema_version__,
        "packages": verified_packages,
        "package_data_files": verified_data_files,
        "console_scripts": verified_scripts,
        "workspace_versions": ws_versions,
        "errors": errors,
    }


def main() -> int:
    report = verify_packaging(REPO_ROOT, run_help_smoke=True)
    if not report["ok"]:
        print(json.dumps(report, indent=2, ensure_ascii=False), file=sys.stderr)
        return 1
    print(
        f"[PASS] packaging verified (v{report['version']}, {len(report['packages'])} packages, "
        f"{len(report['package_data_files'])} package-data files, "
        f"{len(report['console_scripts'])} CLI entrypoints --help OK)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
