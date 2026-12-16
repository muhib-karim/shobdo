"""Repository-level contract, multi-page hygiene, SVG, JS syntax, and packaging tests."""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET

from tests._helpers import EM_DASH, REPO_ROOT


def test_web_hygiene_and_no_em_dashes():
    targets = [*sorted((REPO_ROOT / "web").glob("*.html")), REPO_ROOT / "web" / "styles.css", *sorted((REPO_ROOT / "web" / "src").glob("*.js")), REPO_ROOT / "docs" / "banner.svg"]
    assert len(list((REPO_ROOT / "web").glob("*.html"))) >= 4
    for path in targets:
        txt = path.read_text(encoding="utf-8")
        assert EM_DASH not in txt and "transition: all" not in txt and "transition:all" not in txt, path


def test_svg_assets_parse_cleanly():
    svgs = [REPO_ROOT / "docs" / "banner.svg"]
    charts_dir = REPO_ROOT / "docs" / "charts"
    if charts_dir.exists():
        svgs.extend(sorted(charts_dir.glob("*.svg")))
    for svg in svgs:
        assert ET.fromstring(svg.read_text(encoding="utf-8")).tag.endswith("svg")


def test_all_browser_js_syntax_valid():
    js_files = sorted((REPO_ROOT / "web" / "src").glob("*.js"))
    assert len(js_files) >= 6
    for js in js_files:
        res = subprocess.run(["node", "--check", str(js)], capture_output=True, text=True)
        assert res.returncode == 0, f"node --check failed for {js}: {res.stderr}"


def test_rambler_bundler_creates_sha256_manifest():
    from shobdo import __version__
    with tempfile.TemporaryDirectory() as tmp:
        models, out_dir = Path(tmp) / "models", Path(tmp) / "out"
        models.mkdir()
        (models / "shobdo-sense-encoder-int8.onnx").write_bytes(b"fake-enc-onnx")
        (models / "shobdo-sense-decoder-int8.onnx").write_bytes(b"fake-dec-onnx")
        (models / "shobdo-sense-tokenizer.json").write_text("{}", encoding="utf-8")
        (models / "shobdo-sense-meta.json").write_text(json.dumps({"frontend": {"fingerprint": "abc123"}}), encoding="utf-8")
        res = subprocess.run(["python3", str(REPO_ROOT / "scripts" / "export_rambler_bundle.py"), "--models-dir", str(models), "--output", str(out_dir), "--release-tag", "v0.2.0-test"], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr
        m = json.loads((out_dir / "rambler_manifest.json").read_text(encoding="utf-8"))
        assert (m["package_version"], m["release_tag"], m["frontend_fingerprint"], len(m["files"])) == (__version__, "v0.2.0-test", "abc123", 4)
        assert (out_dir / "SHA256SUMS.txt").exists()


def test_rambler_bundler_include_voice_full_and_lite():
    from shobdo import __version__
    with tempfile.TemporaryDirectory() as tmp:
        models = Path(tmp) / "models"
        models.mkdir()
        (models / "shobdo-sense-encoder-int8.onnx").write_bytes(b"fake-enc-onnx")
        (models / "shobdo-sense-decoder-int8.onnx").write_bytes(b"fake-dec-onnx")
        (models / "shobdo-sense-tokenizer.json").write_text("{}", encoding="utf-8")
        (models / "shobdo-sense-meta.json").write_text(json.dumps({"frontend": {"fingerprint": "sense-fp"}}), encoding="utf-8")
        (models / "shobdo-voice-v0.1.onnx").write_bytes(b"fake-voice-full")
        (models / "shobdo-voice-v0.1.json").write_text(json.dumps({"frontend_fingerprint": "voice-fp"}), encoding="utf-8")
        out_full = Path(tmp) / "out_full"
        res1 = subprocess.run(["python3", str(REPO_ROOT / "scripts" / "export_rambler_bundle.py"), "--models-dir", str(models), "--output", str(out_full), "--release-tag", "v0.2.0-test", "--include-voice"], capture_output=True, text=True)
        assert res1.returncode == 0, res1.stderr
        m1 = json.loads((out_full / "rambler_manifest.json").read_text(encoding="utf-8"))
        assert (m1["package_version"], m1["voice_variants"], m1["voice_frontend_fingerprint"], len(m1["files"])) == (__version__, ["full"], "voice-fp", 6)
        assert len([l for l in (out_full / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines() if l.strip()]) == 6

        (models / "shobdo-voice-lite-v0.1.onnx").write_bytes(b"fake-voice-lite")
        (models / "shobdo-voice-lite-v0.1.json").write_text(json.dumps({"frontend_fingerprint": "voice-fp"}), encoding="utf-8")
        out_both = Path(tmp) / "out_both"
        res2 = subprocess.run(["python3", str(REPO_ROOT / "scripts" / "export_rambler_bundle.py"), "--models-dir", str(models), "--output", str(out_both), "--release-tag", "v0.2.0-test", "--include-voice"], capture_output=True, text=True)
        assert res2.returncode == 0, res2.stderr
        m2 = json.loads((out_both / "rambler_manifest.json").read_text(encoding="utf-8"))
        names = [f["filename"] for f in m2["files"]]
        assert (m2["package_version"], m2["voice_variants"], len(m2["files"])) == (__version__, ["full", "lite"], 8)
        assert "shobdo-voice-v0.1.onnx" in names and "shobdo-voice-lite-v0.1.onnx" in names
        assert len([l for l in (out_both / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines() if l.strip()]) == 8


def test_build_report_links_and_optional_voice_extra_diagnostics():
    from scripts.build_report import render_readme, render_technical_report
    metrics = json.loads((REPO_ROOT / "web" / "assets" / "metrics.json").read_text(encoding="utf-8"))
    inside = json.loads((REPO_ROOT / "web" / "assets" / "inside_data.json").read_text(encoding="utf-8"))
    readme = render_readme(metrics, inside, [])
    for link in ("docs/MODEL_CARD_VOICE.md", "docs/MODEL_CARD_SENSE.md", "CHANGELOG.md", "CONTRIBUTING.md", "SECURITY.md"):
        assert link in readme
    synth = {**metrics, "voice_extra_diagnostics": {
        "voice_int8_onnx": {"file": "shobdo-voice-v0.2-int8.onnx", "size_mb": 6.4, "cpu_1t_realtime_factor": 42.1, "per_pct": 7.62},
        "phoneme_confusion": {"labels": ["R", "r", "w", "t"], "matrix": [[40, 8, 1, 0], [2, 680, 0, 1], [0, 0, 130, 6], [0, 1, 4, 405]]},
    }}
    for rendered in (render_readme(synth, inside, []), render_technical_report(synth, inside)):
        for tok in ("shobdo-voice-v0.2-int8.onnx", "42.1x real-time", "Bengali Hard-Contrast Phoneme Confusion Matrix", "| `R` | `r` | 8 |"):
            assert tok in rendered


def test_version_consistency_and_changelog():
    from shobdo import __version__
    pyproj = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'dynamic = ["version"]' in pyproj and 'version = {attr = "shobdo._version.__version__"}' in pyproj
    m = re.search(r'^version:\s*"([^"]+)"', (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8"), flags=re.MULTILINE)
    assert m is not None and m.group(1) == re.sub(r"\.dev\d+$", "-dev", __version__)
    changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "## [Unreleased]" in changelog and "## [0.1.0]" in changelog
    if ".dev" not in __version__:
        assert f"## [{__version__}]" in changelog


def test_committed_metrics_and_inside_schemas():
    m_path, i_path = REPO_ROOT / "web" / "assets" / "metrics.json", REPO_ROOT / "web" / "assets" / "inside_data.json"
    if m_path.exists():
        data = json.loads(m_path.read_text(encoding="utf-8"))
        assert isinstance(data, dict) and ("voice" in data or "sense" in data)
    if i_path.exists():
        inside = json.loads(i_path.read_text(encoding="utf-8"))
        assert "phoneme_pca" in inside and len(inside["phoneme_pca"]) == 46 and "lesion_paradox" in inside and "weight_anatomy" in inside


def test_voice_full_block_has_no_lite_submodules():
    src = (REPO_ROOT / "shobdo_voice" / "model.py").read_text(encoding="utf-8")
    assert "if not use_attention and dilation > 1:" in src and "self.depthwise_wide = None" in src and "self.se = None" in src


def test_sense_train_greedy_audit_bias_and_nfc_contracts():
    m_src, ev_src, ex_src = (REPO_ROOT / p for p in ("shobdo_sense/model.py", "shobdo_sense/eval.py", "shobdo_sense/export.py"))
    assert "def generate_greedy(" in m_src.read_text(encoding="utf-8") and "logit_bias: torch.Tensor | None = None" in m_src.read_text(encoding="utf-8").split("def generate_greedy(")[1].split("def generate_beam(")[0]
    ev_txt, ex_txt = ev_src.read_text(encoding="utf-8"), ex_src.read_text(encoding="utf-8")
    assert "mix_latin_bias_ids" in ev_txt.split("def _mix_logit_bias")[1].split("def predict_one")[0]
    assert "normalize_input(sp.decode(out))" in ev_txt and "predict_one(model, sp, s, m, device, beam_size=1)" in ev_txt
    assert 'predict_one(model, sp, text, mode, torch.device("cpu"), beam_size=1)' in ex_txt and '"version": "0.3"' in ex_txt


def test_benchmarks_js_and_charts_dynamic_lite_and_greedy():
    b_js = (REPO_ROOT / "web" / "src" / "benchmarks.js").read_text(encoding="utf-8")
    c_py = (REPO_ROOT / "scripts" / "generate_charts.py").read_text(encoding="utf-8")
    idx_html = (REPO_ROOT / "web" / "index.html").read_text(encoding="utf-8")
    assert "s.benchmarks_greedy" in b_js and "vl.params" in b_js and "3.79M Pruned Lite" not in c_py and "3.94M" in idx_html


def test_model_cards_v02_internal_consistency():
    sc, vc = (REPO_ROOT / "docs" / "MODEL_CARD_SENSE.md").read_text(encoding="utf-8"), (REPO_ROOT / "docs" / "MODEL_CARD_VOICE.md").read_text(encoding="utf-8")
    assert "2026-12-05T11:28:56Z" not in sc and "2026-12-05T11:28:56Z" not in vc
    assert "[Barishal] তোর নাম কি ?" not in sc and "CER rises (`4.00% -> 7.27%`)" not in sc and "29.41%" not in sc
    assert "shobdo_v02_full_gan_swa_polish" in vc or "24,587" in vc or "24.6k" in vc


def test_sense_onnx_export_enables_dynamic_beam_batch_axis():
    ex_src = (REPO_ROOT / "shobdo_sense" / "export.py").read_text(encoding="utf-8").split("def export_int8_onnx(")[1]
    assert "def from_dict(" in (REPO_ROOT / "shobdo_sense" / "model.py").read_text(encoding="utf-8")
    for tok in ('"token_id": {0: "beam"}', '"logits": {0: "beam"}', '{0: "beam", 2: "past_len"}', '{0: "beam", 2: "total_len"}'):
        assert tok in ex_src


def test_eval_sense_rambler_masks_pad_and_step0_eos():
    r_src, s_src = (REPO_ROOT / "scripts" / "eval_sense_rambler.py").read_text(encoding="utf-8"), (REPO_ROOT / "shobdo" / "__init__.py").read_text(encoding="utf-8")
    assert "SenseONNX" in r_src and "beam_size" in r_src and "pad_id" in s_src and "step == 0" in s_src
