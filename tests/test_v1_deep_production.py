"""Deep production verification tests for 8-axis Shobdo-Bench, Ear/Read trainers, 5 live offline apps, and full LaTeX manuscript."""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_all_8_shobdo_bench_axes_execute_cleanly():
    from bench.runner import AXES, run_axis

    assert len(AXES) == 8
    for axis_id in range(1, 9):
        res = run_axis(axis_id)
        assert res["axis"] == axis_id
        assert "metrics" in res and isinstance(res["metrics"], dict)
        assert res["status"] in ("ok", "degraded", "pending_colab_telemetry")


def test_all_5_offline_apps_have_sri_ort_csp_and_valid_js():
    apps = (
        ("dialect-translator.html", "dialect_translator.js"),
        ("narrator.html", "narrator.js"),
        ("ime-sandbox.html", "ime_sandbox.js"),
        ("a11y-reader.html", "a11y_reader.js"),
        ("voice-typing.html", "voice_typing.js"),
    )
    for html_name, js_name in apps:
        html = (REPO_ROOT / "web" / "apps" / html_name).read_text(encoding="utf-8")
        assert 'http-equiv="Content-Security-Policy"' in html, f"{html_name} missing CSP"
        assert 'integrity="sha384-' in html and "ort.min.js" in html, f"{html_name} missing SRI-pinned ort.min.js"
        assert f"../src/apps/{js_name}" in html, f"{html_name} missing controller script {js_name}"
        assert "\u2014" not in html, f"{html_name} contains raw em-dash"
        js_p = REPO_ROOT / "web" / "src" / "apps" / js_name
        assert js_p.is_file(), f"Missing {js_p}"
        js_src = js_p.read_text(encoding="utf-8")
        assert "\u2014" not in js_src
        assert not re.search(r"catch\s*(?:\([^)]*\))?\s*\{\s*\}", js_src), f"Bare silent catch in {js_name}"
        chk = subprocess.run(["node", "--check", str(js_p)], capture_output=True, text=True)
        assert chk.returncode == 0, f"Syntax error in {js_name}: {chk.stderr}"


def test_read_and_ear_real_trainer_helpers_and_metrics():
    from shobdo_ear.train import _edit_dist
    from shobdo_read.train_rec import cer_edit_distance, encode_ocr_target

    assert _edit_dist(["আমি", "বাড়ি", "যাব"], ["আমি", "বারি", "যাব"]) == 1
    ids = encode_ocr_target("বিজ্ঞান ও বাংলা ভাষা")
    assert len(ids) >= 12 and all(i > 0 for i in ids)
    err, n = cer_edit_distance("বাড়ি", "বারি")
    assert err == 1 and n == 4


def test_full_latex_manuscript_substantive_and_zero_hardcoded_numbers():
    from scripts.reporting.renderers.latex import lint_paper_sections

    sec_paths = sorted((REPO_ROOT / "paper" / "sections").glob("*.tex"))
    assert len(sec_paths) == 8
    total_words = sum(len(p.read_text(encoding="utf-8").split()) for p in sec_paths)
    assert total_words >= 1200, f"Paper manuscript too thin: {total_words} words"
    assert lint_paper_sections(sec_paths) == []
    macros = (REPO_ROOT / "paper" / "generated" / "macros.tex").read_text(encoding="utf-8")
    assert "\\ShobdoVoiceVTwoSafeIntEightMb" in macros
    assert "\\ShobdoEarSizeMb" in macros
    assert "\\ShobdoReadTotalMb" in macros
    assert (REPO_ROOT / "paper" / "generated" / "tables" / "tab_ear_read.tex").is_file()
