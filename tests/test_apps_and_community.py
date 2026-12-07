"""Tests for Task 16: 5 offline Bangla apps, 2 MV3 extensions, 4 examples, 6 notebooks, Docs Portal v2, and community governance."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_five_turnkey_offline_web_apps_and_js_syntax():
    apps = (
        "dialect-translator.html",
        "narrator.html",
        "ime-sandbox.html",
        "a11y-reader.html",
        "voice-typing.html",
    )
    for html_name in apps:
        p = REPO_ROOT / "web" / "apps" / html_name
        assert p.is_file(), f"Missing web app: {p}"
        txt = p.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Em-dash in {p}"
        assert "transition: all" not in txt
        assert "Content-Security-Policy" in txt

    for js_name in ("dialect_translator.js", "narrator.js", "voice_typing.js"):
        jp = REPO_ROOT / "web" / "src" / "apps" / js_name
        assert jp.is_file(), f"Missing app module: {jp}"
        assert "\u2014" not in jp.read_text(encoding="utf-8")
        res = subprocess.run(["node", "--check", str(jp)], capture_output=True, text=True)
        assert res.returncode == 0, f"node --check failed for {jp}: {res.stderr}"


def test_mv3_browser_extensions_offline_and_valid():
    ime_dir = REPO_ROOT / "extensions" / "shobdo-ime"
    a11y_dir = REPO_ROOT / "extensions" / "shobdo-a11y"
    for d, files in (
        (ime_dir, ("manifest.json", "background.js", "content.js", "offscreen.html", "popup.html")),
        (a11y_dir, ("manifest.json", "reader_content.js", "sidepanel.html")),
    ):
        for fn in files:
            p = d / fn
            assert p.is_file(), f"Missing extension asset: {p}"
            assert "\u2014" not in p.read_text(encoding="utf-8")
        mf = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        assert mf["manifest_version"] == 3
        assert not mf.get("host_permissions"), f"Offline extension {d.name} must not request host_permissions"
        for js in sorted(d.glob("*.js")):
            res = subprocess.run(["node", "--check", str(js)], capture_output=True, text=True)
            assert res.returncode == 0, f"node --check failed for {js}: {res.stderr}"


def test_four_new_python_examples_and_six_clean_notebooks():
    for ex in (
        "live_dialect_translator.py",
        "pdf_to_audiobook.py",
        "desktop_a11y_clipboard_tts.py",
        "voice_typing_dictation.py",
    ):
        ep = REPO_ROOT / "examples" / ex
        assert ep.is_file(), f"Missing example: {ep}"
        ast.parse(ep.read_text(encoding="utf-8"), filename=str(ep))

    nbs = sorted((REPO_ROOT / "notebooks").glob("*.ipynb"))
    assert len(nbs) >= 6, f"Expected >= 6 notebooks, found {len(nbs)}"
    for nb_path in nbs:
        raw = nb_path.read_text(encoding="utf-8")
        assert "\u2014" not in raw, f"Em-dash in {nb_path}"
        assert "/home/ubuntu" not in raw, f"Local path in {nb_path}"
        nb = json.loads(raw)
        assert nb.get("nbformat") == 4 and int(nb.get("nbformat_minor", 0)) >= 5
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        assert len(code_cells) >= 2
        for c in code_cells:
            if nb_path.name == "07_shobdo_research_atlas_and_pareto.ipynb":
                assert all(o.get("output_type") != "error" for o in c.get("outputs", []))
            else:
                assert c.get("execution_count") is None and c.get("outputs") == []
            src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
            ast.parse(src, filename=f"{nb_path.name}:{c.get('id')}")


def test_docs_portal_v2_index_and_community_submission_validator():
    idx = json.loads((REPO_ROOT / "web" / "assets" / "docs_index.json").read_text(encoding="utf-8"))
    assert len(idx.get("entries", [])) >= 8
    docs_html = (REPO_ROOT / "web" / "docs.html").read_text(encoding="utf-8")
    assert "docs-search" in docs_html and "shobdo serve" in docs_html

    for rel in (
        "docs/CONTRIBUTING_DIALECTS_AND_VOICES.md",
        "benchmarks/schema/submission_v2.schema.json",
        "scripts/validate_bench_submission.py",
        ".github/ISSUE_TEMPLATE/dialect_voice_proposal.yml",
        ".github/PULL_REQUEST_TEMPLATE/dialect_or_voice.md",
        ".github/PULL_REQUEST_TEMPLATE/shobdo_bench_submission.md",
    ):
        assert (REPO_ROOT / rel).is_file(), f"Missing community/governance file: {rel}"

    with tempfile.TemporaryDirectory() as tmp:
        good = Path(tmp) / "good.json"
        good.write_text(json.dumps({
            "schema_version": 2,
            "model_id": "shobdo-sense-v2-community",
            "family": "sense",
            "license": "Apache-2.0",
            "max_onnx_file_bytes": 24_000_000,
            "leakage_violations": 0,
            "axes": {"axis_03_banglish_sense": {"cer_pct": 6.4, "ci95": [5.9, 6.9]}},
        }), encoding="utf-8")
        r_ok = subprocess.run(["python3", str(REPO_ROOT / "scripts" / "validate_bench_submission.py"), str(good)], capture_output=True, text=True)
        assert r_ok.returncode == 0, r_ok.stderr + r_ok.stdout

        bad = Path(tmp) / "bad.json"
        bad.write_text(json.dumps({
            "schema_version": 2,
            "model_id": "bad-sa-model",
            "family": "sense",
            "license": "CC-BY-SA-4.0",
            "max_onnx_file_bytes": 35_000_000,
            "leakage_violations": 1,
            "axes": {},
        }), encoding="utf-8")
        r_bad = subprocess.run(["python3", str(REPO_ROOT / "scripts" / "validate_bench_submission.py"), str(bad)], capture_output=True, text=True)
        assert r_bad.returncode != 0, "Validator must reject CC-BY-SA / >30MB / leakage submissions"
