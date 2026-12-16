"""Tests verifying Shobdo Model Cards, v0.2.0 docs, governance files, SHA-256 sync, SVG cleanliness, and benchmark_local_onnx.py."""
from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

from tests._helpers import EM_DASH, REPO_ROOT


def _check_yaml_frontmatter(text: str, path: Path) -> str:
    assert text.startswith("---\n"), f"{path} missing opening YAML frontmatter"
    parts = text.split("\n---\n", 1)
    assert len(parts) == 2
    for req in ("language:", "license: apache-2.0", "tags:", "datasets:", "base_model:"):
        assert req in parts[0]
    return parts[0]


def test_model_cards_grounded_in_committed_telemetry():
    metrics = json.loads((REPO_ROOT / "web" / "assets" / "metrics.json").read_text(encoding="utf-8"))
    inside = json.loads((REPO_ROOT / "web" / "assets" / "inside_data.json").read_text(encoding="utf-8"))
    vc_p, sc_p = REPO_ROOT / "docs" / "MODEL_CARD_VOICE.md", REPO_ROOT / "docs" / "MODEL_CARD_SENSE.md"
    vc, sc = vc_p.read_text(encoding="utf-8"), sc_p.read_text(encoding="utf-8")
    _check_yaml_frontmatter(vc, vc_p)
    _check_yaml_frontmatter(sc, sc_p)
    assert EM_DASH not in vc and EM_DASH not in sc
    v, lp = metrics["voice"], inside["lesion_paradox"]
    for n in (f"{inside['total_params']:,}", "4.53M", "3.79M", "SPRINGLab/IndicTTS_Bengali", "gender='male'", "n4ze3m/tiny-voca", "Polish", "bn-IN",
              f"{v['onnx_export']['size_mb']} MB", f"{v['onnx_export']['cpu_1t_realtime_factor']}x", f"{v['asr_eval']['shobdo_v02_gan_polish']['overall']['per_pct']}%",
              f"{v['asr_eval']['human_recordings']['overall']['per_pct']}%", f"{v['alignment_phonological']['counts']['train']:,}",
              f"{v['alignment_naive']['counts']['train']:,}", f"{lp['full_v02']['per_pct']}%", f"{lp['mute_all_5_acoustic_attentions']['per_pct']}%",
              f"{lp['mute_acoustic_1_to_3_conv_ffn']['per_pct']}%"):
        assert n in vc
    s, sb, reval = metrics["sense"], metrics["sense"]["benchmarks"], metrics["rambler_eval"]
    for n in (f"{s['params']:,}", "3x4", "5x4", "google/flan-t5-small", "<bn>", "<mix>", "<dialect>", "<fix>", "tgt_emb",
              f"{s['onnx_export']['total_mb']} MB", f"{s['onnx_export']['encoder_mb']} MB", f"{s['onnx_export']['decoder_mb']} MB",
              f"{s['onnx_export']['cpu_1t_tokens_per_sec']} tok/s", f"{sb['banglatlit_bn']['cer_pct']}%", f"{sb['vashantor_dialect_bn']['bleu']}",
              f"{reval['before_wer_pct']}%", f"{reval['after_wer_pct']}%", "Rambler-Bangla"):
        assert n in sc


def test_architecture_and_training_docs_cover_v020():
    for doc_name in ("ARCHITECTURE.md", "TRAINING.md"):
        txt = (REPO_ROOT / "docs" / doc_name).read_text(encoding="utf-8")
        assert EM_DASH not in txt
        for req in ("acoustic_attention=False", "22-point", "eval_voice_acoustics.py", "5x4", "R-Drop", "SWA", "Beam-4", "INT8", "FP32"):
            assert req.lower() in txt.lower()


def test_governance_and_github_templates_present():
    contrib = (REPO_ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    security = (REPO_ROOT / "SECURITY.md").read_text(encoding="utf-8")
    files = (contrib, security, (REPO_ROOT / ".github" / "ISSUE_TEMPLATE" / "bug_report.md").read_text(encoding="utf-8"),
             (REPO_ROOT / ".github" / "ISSUE_TEMPLATE" / "model_evaluation.md").read_text(encoding="utf-8"),
             (REPO_ROOT / ".github" / "PULL_REQUEST_TEMPLATE.md").read_text(encoding="utf-8"))
    for txt in files:
        assert len(txt.strip()) >= 200 and EM_DASH not in txt
    for tok in ("verify_js_parity.py", "build_report.py --check", "CHANGELOG.md", "Apache-2.0", "CC-BY-SA"):
        assert tok in contrib
    sha_file = REPO_ROOT / "dist" / "v0.1.0" / "SHA256SUMS.txt"
    if sha_file.is_file():
        for line in sha_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                assert line.split()[0] in security
    assert "offline" in security.lower() and "security/advisories" in security.lower()


def test_benchmark_local_onnx_script_syntax_and_cli():
    sp = REPO_ROOT / "scripts" / "benchmark_local_onnx.py"
    ast.parse(sp.read_text(encoding="utf-8"), filename=str(sp))
    rh = subprocess.run([sys.executable, str(sp), "--help"], cwd=REPO_ROOT, capture_output=True, text=True)
    assert rh.returncode == 0 and "--models-dir" in rh.stdout and "--threads" in rh.stdout
    spec = importlib.util.spec_from_file_location("benchmark_local_onnx", sp)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod._percentile([10.0, 20.0, 30.0, 40.0], 50.0) == 25.0
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "shobdo-voice-v0.1.onnx").write_bytes(b"stub")
        (d / "shobdo-voice-v0.1.json").write_text("{}", encoding="utf-8")
        assert [p.name for p in mod.discover_voice_models(d, None)] == ["shobdo-voice-v0.1.onnx"]
    if importlib.util.find_spec("onnxruntime") is None:
        rr = subprocess.run([sys.executable, str(sp)], cwd=REPO_ROOT, capture_output=True, text=True)
        assert rr.returncode != 0 and "Traceback" not in rr.stderr and "pip install" in rr.stderr


def test_all_repo_svgs_clean_xml_and_zero_em_dashes():
    svgs = sorted(REPO_ROOT.rglob("*.svg"))
    assert svgs
    for svg in svgs:
        txt = svg.read_text(encoding="utf-8")
        assert EM_DASH not in txt and ET.fromstring(txt).tag.endswith("svg")
