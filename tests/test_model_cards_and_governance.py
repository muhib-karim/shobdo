"""Tests verifying Shobdo Model Cards, v0.2.0 docs, governance files, SHA-256 sync,
SVG cleanliness, and scripts/benchmark_local_onnx.py syntax & graceful fallback.
"""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parents[1]


def _check_yaml_frontmatter(text: str, path: Path) -> str:
    assert text.startswith("---\n"), f"{path} missing opening YAML frontmatter"
    parts = text.split("\n---\n", 1)
    assert len(parts) == 2, f"{path} missing closing YAML frontmatter delimiter"
    fm = parts[0]
    for required in ("language:", "license: apache-2.0", "tags:", "datasets:", "base_model:"):
        assert required in fm, f"{path} YAML frontmatter missing {required!r}"
    return fm


def test_model_cards_grounded_in_committed_telemetry():
    metrics = json.loads((REPO_ROOT / "web" / "assets" / "metrics.json").read_text(encoding="utf-8"))
    inside = json.loads((REPO_ROOT / "web" / "assets" / "inside_data.json").read_text(encoding="utf-8"))

    # --- Shobdo Voice Model Card ---
    voice_card_path = REPO_ROOT / "docs" / "MODEL_CARD_VOICE.md"
    assert voice_card_path.is_file(), "Missing docs/MODEL_CARD_VOICE.md"
    vc = voice_card_path.read_text(encoding="utf-8")
    _check_yaml_frontmatter(vc, voice_card_path)
    assert "\u2014" not in vc, "Found em-dash in docs/MODEL_CARD_VOICE.md"

    v = metrics["voice"]
    gan_pol = v["asr_eval"]["shobdo_v02_gan_polish"]["overall"]
    human = v["asr_eval"]["human_recordings"]["overall"]
    lp = inside["lesion_paradox"]
    for needle in (
        f"{inside['total_params']:,}",
        "4.53M",
        "3.79M",
        "SPRINGLab/IndicTTS_Bengali",
        "gender='male'",
        "n4ze3m/tiny-voca",
        "Polish",
        "bn-IN",
        f"{v['onnx_export']['size_mb']} MB",
        f"{v['onnx_export']['cpu_1t_realtime_factor']}x",
        f"{gan_pol['per_pct']}%",
        f"{human['per_pct']}%",
        f"{v['alignment_phonological']['counts']['train']:,}",
        f"{v['alignment_naive']['counts']['train']:,}",
        f"{lp['full_v02']['per_pct']}%",
        f"{lp['mute_all_5_acoustic_attentions']['per_pct']}%",
        f"{lp['mute_acoustic_1_to_3_conv_ffn']['per_pct']}%",
    ):
        assert needle in vc, f"docs/MODEL_CARD_VOICE.md missing verified figure/fact: {needle!r}"

    # --- Shobdo Sense Model Card ---
    sense_card_path = REPO_ROOT / "docs" / "MODEL_CARD_SENSE.md"
    assert sense_card_path.is_file(), "Missing docs/MODEL_CARD_SENSE.md"
    sc = sense_card_path.read_text(encoding="utf-8")
    _check_yaml_frontmatter(sc, sense_card_path)
    assert "\u2014" not in sc, "Found em-dash in docs/MODEL_CARD_SENSE.md"

    s = metrics["sense"]
    sb = s["benchmarks"]
    reval = metrics["rambler_eval"]
    for needle in (
        f"{s['params']:,}",
        "3x4",
        "5x4",
        "google/flan-t5-small",
        "<bn>",
        "<mix>",
        "<dialect>",
        "<fix>",
        "tgt_emb",
        f"{s['onnx_export']['total_mb']} MB",
        f"{s['onnx_export']['encoder_mb']} MB",
        f"{s['onnx_export']['decoder_mb']} MB",
        f"{s['onnx_export']['cpu_1t_tokens_per_sec']} tok/s",
        f"{sb['banglatlit_bn']['cer_pct']}%",
        f"{sb['vashantor_dialect_bn']['bleu']}",
        f"{reval['before_wer_pct']}%",
        f"{reval['after_wer_pct']}%",
        "Rambler-Bangla",
    ):
        assert needle in sc, f"docs/MODEL_CARD_SENSE.md missing verified figure/fact: {needle!r}"


def test_architecture_and_training_docs_cover_v020():
    arch = (REPO_ROOT / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
    train = (REPO_ROOT / "docs" / "TRAINING.md").read_text(encoding="utf-8")
    assert "\u2014" not in arch, "Found em-dash in docs/ARCHITECTURE.md"
    assert "\u2014" not in train, "Found em-dash in docs/TRAINING.md"

    for doc_name, txt in (("ARCHITECTURE.md", arch), ("TRAINING.md", train)):
        for required in (
            "acoustic_attention=False",
            "22-point",
            "eval_voice_acoustics.py",
            "5x4",
            "R-Drop",
            "SWA",
            "Beam-4",
            "INT8",
            "FP32",
        ):
            assert required.lower() in txt.lower(), f"docs/{doc_name} missing v0.2.0 topic: {required!r}"


def test_governance_and_github_templates_present():
    contrib = (REPO_ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    security = (REPO_ROOT / "SECURITY.md").read_text(encoding="utf-8")
    bug_tpl = (REPO_ROOT / ".github" / "ISSUE_TEMPLATE" / "bug_report.md").read_text(encoding="utf-8")
    eval_tpl = (REPO_ROOT / ".github" / "ISSUE_TEMPLATE" / "model_evaluation.md").read_text(encoding="utf-8")
    pr_tpl = (REPO_ROOT / ".github" / "PULL_REQUEST_TEMPLATE.md").read_text(encoding="utf-8")

    for name, txt in (
        ("CONTRIBUTING.md", contrib),
        ("SECURITY.md", security),
        ("bug_report.md", bug_tpl),
        ("model_evaluation.md", eval_tpl),
        ("PULL_REQUEST_TEMPLATE.md", pr_tpl),
    ):
        assert len(txt.strip()) >= 200, f"{name} unexpectedly short"
        assert "\u2014" not in txt, f"Found em-dash in {name}"

    for token in ("verify_js_parity.py", "build_report.py --check", "CHANGELOG.md", "Apache-2.0", "CC-BY-SA"):
        assert token in contrib, f"CONTRIBUTING.md missing {token!r}"

    # Verify every SHA-256 hash in dist/v0.1.0/SHA256SUMS.txt is documented in SECURITY.md
    sha_file = REPO_ROOT / "dist" / "v0.1.0" / "SHA256SUMS.txt"
    if sha_file.is_file():
        for line in sha_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                digest = line.split()[0]
                assert digest in security, f"SECURITY.md missing SHA-256 digest {digest}"
    assert "offline" in security.lower() and "security/advisories" in security.lower()


def test_benchmark_local_onnx_script_syntax_and_cli():
    script_path = REPO_ROOT / "scripts" / "benchmark_local_onnx.py"
    assert script_path.is_file(), "Missing scripts/benchmark_local_onnx.py"
    src = script_path.read_text(encoding="utf-8")
    ast.parse(src, filename=str(script_path))

    # --help must work cleanly even without onnxruntime installed
    res_help = subprocess.run(
        [sys.executable, str(script_path), "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert res_help.returncode == 0, res_help.stderr
    assert "--models-dir" in res_help.stdout
    assert "--threads" in res_help.stdout

    # Import helper utilities cleanly without requiring onnxruntime
    spec = importlib.util.spec_from_file_location("benchmark_local_onnx", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert mod._percentile([10.0, 20.0, 30.0, 40.0], 50.0) == 25.0
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "shobdo-voice-v0.1.onnx").write_bytes(b"stub")
        (d / "shobdo-voice-v0.1.json").write_text("{}", encoding="utf-8")
        found = mod.discover_voice_models(d, None)
        assert [p.name for p in found] == ["shobdo-voice-v0.1.onnx"]

    # If onnxruntime is not installed in this test environment, running must exit gracefully without traceback
    if importlib.util.find_spec("onnxruntime") is None:
        res_run = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        assert res_run.returncode != 0
        assert "Traceback" not in res_run.stderr
        assert "pip install" in res_run.stderr


def test_all_repo_svgs_clean_xml_and_zero_em_dashes():
    svgs = sorted(REPO_ROOT.rglob("*.svg"))
    assert svgs, "Expected SVG assets in repository"
    for svg in svgs:
        txt = svg.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Found em-dash in SVG {svg}"
        root = ET.fromstring(txt)
        assert root.tag.endswith("svg"), f"Invalid SVG root in {svg}"
