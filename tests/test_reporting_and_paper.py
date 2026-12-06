"""Tests for Task 17: modular scripts/reporting/ pipeline and zero-manual-numbers LaTeX paper."""

from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_modular_reporting_package_structure_and_charts():
    for rel in (
        "scripts/reporting/__init__.py",
        "scripts/reporting/schema.py",
        "scripts/reporting/ingest.py",
        "scripts/reporting/cli.py",
        "scripts/reporting/charts/__init__.py",
        "scripts/reporting/charts/primitives.py",
        "scripts/reporting/charts/voice.py",
        "scripts/reporting/charts/sense.py",
        "scripts/reporting/charts/ear.py",
        "scripts/reporting/charts/read.py",
        "scripts/reporting/charts/interp.py",
        "scripts/reporting/charts/edge.py",
        "scripts/reporting/renderers/__init__.py",
        "scripts/reporting/renderers/markdown.py",
        "scripts/reporting/renderers/latex.py",
        "scripts/reporting/renderers/web_assets.py",
    ):
        assert (REPO_ROOT / rel).is_file(), f"Missing reporting module: {rel}"

    from scripts.reporting.ingest import load_unified_telemetry
    from scripts.reporting.charts import render_all_v2_charts

    uni = load_unified_telemetry(REPO_ROOT)
    assert "voice" in uni and "sense" in uni
    with tempfile.TemporaryDirectory() as tmp:
        written = render_all_v2_charts(uni, Path(tmp))
        assert len(written) >= 4
        for svg in written:
            root = ET.fromstring(svg.read_text(encoding="utf-8"))
            assert root.tag.endswith("svg")


def test_paper_sources_generated_macros_and_zero_manual_numbers_linter():
    pdir = REPO_ROOT / "paper"
    for rel in (
        "shobdo_paper.tex",
        "Makefile",
        "references.bib",
        "sections/01_intro.tex",
        "sections/02_phonology_norm.tex",
        "sections/03_voice_v2.tex",
        "sections/04_sense_v2.tex",
        "sections/05_ear_read.tex",
        "sections/06_bench_interp.tex",
        "sections/07_edge_apps.tex",
        "sections/08_ethics.tex",
        "generated/macros.tex",
        "generated/tables/tab_voice_ablation.tex",
        "generated/tables/tab_sense_tasks.tex",
        "generated/tables/tab_edge_footprint.tex",
    ):
        p = pdir / rel
        assert p.is_file(), f"Missing paper file: {p}"
        assert "\u2014" not in p.read_text(encoding="utf-8"), f"Found em-dash in {p}"

    # Verify CLI --target paper --check passes cleanly
    res = subprocess.run(
        ["python3", "-m", "scripts.reporting.cli", "--target", "paper", "--check"],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert res.returncode == 0, res.stderr + res.stdout

    # Verify zero-manual-numbers linter catches hardcoded numeric percentages
    from scripts.reporting.renderers.latex import lint_paper_sections

    with tempfile.TemporaryDirectory() as tmp:
        bad_sec = Path(tmp) / "bad.tex"
        bad_sec.write_text("Our model achieved 7.81\\% PER on IndicTTS.\n", encoding="utf-8")
        violations = lint_paper_sections([bad_sec])
        assert violations, "Paper linter must reject hardcoded numeric percentages in paper/sections/*.tex"
