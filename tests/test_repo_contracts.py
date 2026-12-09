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
    from shobdo import __version__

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
        assert manifest["package_version"] == __version__
        assert manifest["release_tag"] == "v0.2.0-test"
        assert manifest["frontend_fingerprint"] == "abc123"
        assert len(manifest["files"]) == 4
        assert (out_dir / "SHA256SUMS.txt").exists()


def test_rambler_bundler_include_voice_full_and_lite():
    from shobdo import __version__

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        models = tmp_path / "models"
        models.mkdir()
        (models / "shobdo-sense-encoder-int8.onnx").write_bytes(b"fake-enc-onnx")
        (models / "shobdo-sense-decoder-int8.onnx").write_bytes(b"fake-dec-onnx")
        (models / "shobdo-sense-tokenizer.json").write_text("{}", encoding="utf-8")
        (models / "shobdo-sense-meta.json").write_text(json.dumps({"frontend": {"fingerprint": "sense-fp"}}), encoding="utf-8")
        (models / "shobdo-voice-v0.1.onnx").write_bytes(b"fake-voice-full")
        (models / "shobdo-voice-v0.1.json").write_text(json.dumps({"frontend_fingerprint": "voice-fp"}), encoding="utf-8")

        # 1. --include-voice with Full voice only (6 files)
        out_full = tmp_path / "out_full"
        res1 = subprocess.run(
            ["python3", str(REPO_ROOT / "scripts" / "export_rambler_bundle.py"),
             "--models-dir", str(models), "--output", str(out_full), "--release-tag", "v0.2.0-test", "--include-voice"],
            capture_output=True, text=True,
        )
        assert res1.returncode == 0, res1.stderr
        m1 = json.loads((out_full / "rambler_manifest.json").read_text(encoding="utf-8"))
        assert m1["package_version"] == __version__
        assert m1["voice_variants"] == ["full"]
        assert m1["voice_frontend_fingerprint"] == "voice-fp"
        assert len(m1["files"]) == 6
        sha1 = [l for l in (out_full / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(sha1) == 6

        # 2. --include-voice with Full + optional Lite voice (8 files)
        (models / "shobdo-voice-lite-v0.1.onnx").write_bytes(b"fake-voice-lite")
        (models / "shobdo-voice-lite-v0.1.json").write_text(json.dumps({"frontend_fingerprint": "voice-fp"}), encoding="utf-8")
        out_both = tmp_path / "out_both"
        res2 = subprocess.run(
            ["python3", str(REPO_ROOT / "scripts" / "export_rambler_bundle.py"),
             "--models-dir", str(models), "--output", str(out_both), "--release-tag", "v0.2.0-test", "--include-voice"],
            capture_output=True, text=True,
        )
        assert res2.returncode == 0, res2.stderr
        m2 = json.loads((out_both / "rambler_manifest.json").read_text(encoding="utf-8"))
        assert m2["package_version"] == __version__
        assert m2["voice_variants"] == ["full", "lite"]
        assert len(m2["files"]) == 8
        names = [f["filename"] for f in m2["files"]]
        assert "shobdo-voice-v0.1.onnx" in names and "shobdo-voice-lite-v0.1.onnx" in names
        sha2 = [l for l in (out_both / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(sha2) == 8


def test_build_report_links_and_optional_voice_extra_diagnostics():
    import sys
    sys.path.insert(0, str(REPO_ROOT))
    from scripts.build_report import render_readme, render_technical_report

    metrics = json.loads((REPO_ROOT / "web" / "assets" / "metrics.json").read_text(encoding="utf-8"))
    inside = json.loads((REPO_ROOT / "web" / "assets" / "inside_data.json").read_text(encoding="utf-8"))
    readme = render_readme(metrics, inside, [])
    for link in (
        "docs/MODEL_CARD_VOICE.md",
        "docs/MODEL_CARD_SENSE.md",
        "CHANGELOG.md",
        "CONTRIBUTING.md",
        "SECURITY.md",
    ):
        assert link in readme, f"Generated README missing link: {link}"

    # Verify optional voice_extra_diagnostics renders both INT8 ONNX benchmark and hard-contrast confusion matrix
    synth_metrics = {
        **metrics,
        "voice_extra_diagnostics": {
            "voice_int8_onnx": {
                "file": "shobdo-voice-v0.2-int8.onnx",
                "size_mb": 6.4,
                "cpu_1t_realtime_factor": 42.1,
                "per_pct": 7.62,
            },
            "phoneme_confusion": {
                "labels": ["R", "r", "w", "t"],
                "matrix": [
                    [40, 8, 1, 0],
                    [2, 680, 0, 1],
                    [0, 0, 130, 6],
                    [0, 1, 4, 405],
                ],
            },
        },
    }
    readme_diag = render_readme(synth_metrics, inside, [])
    report_diag = render_technical_report(synth_metrics, inside)
    for rendered in (readme_diag, report_diag):
        assert "shobdo-voice-v0.2-int8.onnx" in rendered
        assert "42.1x real-time" in rendered
        assert "Bengali Hard-Contrast Phoneme Confusion Matrix" in rendered
        assert "| `R` | `r` | 8 |" in rendered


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


def test_voice_full_block_has_no_lite_submodules():
    src = (REPO_ROOT / "shobdo_voice" / "model.py").read_text(encoding="utf-8")
    assert "if not use_attention and dilation > 1:" in src
    assert "self.depthwise_wide = None" in src
    assert "self.se = None" in src


def test_sense_train_greedy_audit_bias_and_nfc_contracts():
    m_src = (REPO_ROOT / "shobdo_sense" / "model.py").read_text(encoding="utf-8")
    ev_src = (REPO_ROOT / "shobdo_sense" / "eval.py").read_text(encoding="utf-8")
    ex_src = (REPO_ROOT / "shobdo_sense" / "export.py").read_text(encoding="utf-8")
    assert "def generate_greedy(" in m_src and "logit_bias: torch.Tensor | None = None" in m_src.split("def generate_greedy(")[1].split("def generate_beam(")[0]
    assert "mix_latin_bias_ids" in ev_src.split("def _mix_logit_bias")[1].split("def predict_one")[0]
    assert "normalize_input(sp.decode(out))" in ev_src
    assert "predict_one(model, sp, s, m, device, beam_size=1)" in ev_src
    assert 'predict_one(model, sp, text, mode, torch.device("cpu"), beam_size=1)' in ex_src
    assert '"version": "0.3"' in ex_src


def test_benchmarks_js_and_charts_dynamic_lite_and_greedy():
    b_js = (REPO_ROOT / "web" / "src" / "benchmarks.js").read_text(encoding="utf-8")
    c_py = (REPO_ROOT / "scripts" / "generate_charts.py").read_text(encoding="utf-8")
    idx_html = (REPO_ROOT / "web" / "index.html").read_text(encoding="utf-8")
    assert "s.benchmarks_greedy" in b_js
    assert "vl.params" in b_js
    assert "3.79M Pruned Lite" not in c_py
    assert "3.94M" in idx_html


def test_model_cards_v02_internal_consistency():
    sc = (REPO_ROOT / "docs" / "MODEL_CARD_SENSE.md").read_text(encoding="utf-8")
    vc = (REPO_ROOT / "docs" / "MODEL_CARD_VOICE.md").read_text(encoding="utf-8")
    assert "2026-12-05T11:28:56Z" not in sc and "2026-12-05T11:28:56Z" not in vc
    assert "[Barishal] তোর নাম কি ?" not in sc
    assert "CER rises (`4.00% -> 7.27%`)" not in sc
    assert "29.41%" not in sc
    assert "shobdo_v02_full_gan_swa_polish" in vc or "24,587" in vc or "24.6k" in vc


def test_sense_onnx_export_enables_dynamic_beam_batch_axis():
    ex_src = (REPO_ROOT / "shobdo_sense" / "export.py").read_text(encoding="utf-8")
    m_src = (REPO_ROOT / "shobdo_sense" / "model.py").read_text(encoding="utf-8")
    exp_src = ex_src.split("def export_int8_onnx(")[1]
    assert "def from_dict(" in m_src
    assert '"token_id": {0: "beam"}' in exp_src
    assert '"logits": {0: "beam"}' in exp_src
    assert '{0: "beam", 2: "past_len"}' in exp_src
    assert '{0: "beam", 2: "total_len"}' in exp_src


def test_eval_sense_rambler_masks_pad_and_step0_eos():
    r_src = (REPO_ROOT / "scripts" / "eval_sense_rambler.py").read_text(encoding="utf-8")
    s_src = (REPO_ROOT / "shobdo" / "__init__.py").read_text(encoding="utf-8")
    assert "SenseONNX" in r_src and "beam_size" in r_src
    assert "pad_id" in s_src and "step == 0" in s_src
