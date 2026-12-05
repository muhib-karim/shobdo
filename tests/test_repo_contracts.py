"""Repository-level contract, multi-page hygiene, SVG, JS syntax, and packaging tests."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_web_hygiene_and_no_em_dashes():
    targets = [
        *sorted((REPO_ROOT / "web").glob("*.html")),
        REPO_ROOT / "web" / "styles.css",
        *sorted((REPO_ROOT / "web" / "src").glob("*.js")),
        REPO_ROOT / "docs" / "banner.svg",
    ]
    assert len(list((REPO_ROOT / "web").glob("*.html"))) >= 4, "Expected all 4 production web pages"
    for path in targets:
        txt = path.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Found em-dash in {path}"
        assert "transition: all" not in txt and "transition:all" not in txt, f"Found transition: all in {path}"


def test_svg_assets_parse_cleanly():
    svgs = [REPO_ROOT / "docs" / "banner.svg"]
    charts_dir = REPO_ROOT / "docs" / "charts"
    if charts_dir.exists():
        svgs.extend(sorted(charts_dir.glob("*.svg")))
    for svg in svgs:
        root = ET.fromstring(svg.read_text(encoding="utf-8"))
        assert root.tag.endswith("svg"), f"Invalid root tag in {svg}"


def test_all_browser_js_syntax_valid():
    js_files = sorted((REPO_ROOT / "web" / "src").glob("*.js"))
    assert len(js_files) >= 6
    for js in js_files:
        res = subprocess.run(["node", "--check", str(js)], capture_output=True, text=True)
        assert res.returncode == 0, f"node --check failed for {js}: {res.stderr}"


def test_rambler_bundler_creates_sha256_manifest():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        models = tmp_path / "models"
        models.mkdir()
        (models / "shobdo-sense-encoder-int8.onnx").write_bytes(b"fake-enc-onnx")
        (models / "shobdo-sense-decoder-int8.onnx").write_bytes(b"fake-dec-onnx")
        (models / "shobdo-sense-tokenizer.json").write_text("{}", encoding="utf-8")
        (models / "shobdo-sense-meta.json").write_text(json.dumps({"frontend": {"fingerprint": "abc123"}}), encoding="utf-8")
        out_dir = tmp_path / "out"
        res = subprocess.run(
            ["python3", str(REPO_ROOT / "scripts" / "export_rambler_bundle.py"),
             "--models-dir", str(models), "--output", str(out_dir), "--release-tag", "v0.2.0-test"],
            capture_output=True, text=True,
        )
        assert res.returncode == 0, res.stderr
        manifest = json.loads((out_dir / "rambler_manifest.json").read_text(encoding="utf-8"))
        assert manifest["release_tag"] == "v0.2.0-test"
        assert manifest["frontend_fingerprint"] == "abc123"
        assert len(manifest["files"]) == 4
        assert (out_dir / "SHA256SUMS.txt").exists()


def test_version_consistency_and_changelog():
    import re
    from shobdo import __version__

    pyproj = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'dynamic = ["version"]' in pyproj
    assert 'version = {attr = "shobdo._version.__version__"}' in pyproj

    cff = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    m = re.search(r'^version:\s*"([^"]+)"', cff, flags=re.MULTILINE)
    assert m is not None, "CITATION.cff missing quoted version"
    expected_semver = re.sub(r"\.dev\d+$", "-dev", __version__)
    assert m.group(1) == expected_semver, f"CITATION.cff ({m.group(1)}) != shobdo._version ({expected_semver})"

    changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "## [Unreleased]" in changelog
    assert "## [0.1.0]" in changelog
    if ".dev" not in __version__:
        assert f"## [{__version__}]" in changelog, f"Release {__version__} missing section in CHANGELOG.md"


def test_committed_metrics_and_inside_schemas():
    m_path = REPO_ROOT / "web" / "assets" / "metrics.json"
    if m_path.exists():
        data = json.loads(m_path.read_text(encoding="utf-8"))
        assert isinstance(data, dict)
        assert "voice" in data or "sense" in data
    i_path = REPO_ROOT / "web" / "assets" / "inside_data.json"
    if i_path.exists():
        inside = json.loads(i_path.read_text(encoding="utf-8"))
        assert "phoneme_pca" in inside and len(inside["phoneme_pca"]) == 46
        assert "lesion_paradox" in inside
        assert "weight_anatomy" in inside
