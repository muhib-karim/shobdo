"""Tests for Shobdo v1.0 distribution contracts: npm/TS monorepo, Android SDK, iOS guide, Rambler v2 bundler & Release CI."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_npm_typescript_monorepo_contracts():
    root_pkg = json.loads((REPO_ROOT / "package.json").read_text(encoding="utf-8"))
    assert root_pkg.get("private") is True
    assert "packages/*" in root_pkg.get("workspaces", [])

    for sub in ("phonology", "web", "node"):
        pdir = REPO_ROOT / "packages" / sub
        pkg = json.loads((pdir / "package.json").read_text(encoding="utf-8"))
        tsc = json.loads((pdir / "tsconfig.json").read_text(encoding="utf-8"))
        assert pkg["name"] == f"@shobdo/{sub}"
        assert pkg["version"] == "1.0.0"
        assert pkg["license"] == "Apache-2.0"
        assert tsc["compilerOptions"]["strict"] is True
        assert (pdir / "src" / "index.ts").is_file()
        if sub == "phonology":
            assert not pkg.get("dependencies"), "@shobdo/phonology must have zero runtime dependencies"


def test_parity_v2_golden_fixture_matches_python_and_js():
    fx_path = REPO_ROOT / "tests" / "fixtures" / "parity_v2.json"
    fx = json.loads(fx_path.read_text(encoding="utf-8"))
    assert fx["schema_version"] == 2
    assert len(fx["voice_v2_cases"]) >= 10
    assert len(fx["sense_v2_cases"]) >= 6

    from shobdo_norm import normalize_text
    from shobdo_sense.frontend import encode_source
    from shobdo_voice.text import phonemize

    for case in fx["voice_v2_cases"]:
        norm = normalize_text(case["text"])
        ph = phonemize(case["text"], mode="phonological", rules="v2", schema=2, normalize=True)
        assert norm == case["normalized"], f"Norm drift on {case['text']}"
        assert list(ph.symbols) == case["symbols"], f"Symbol drift on {case['text']}"
        assert list(ph.ids) == case["ids"], f"ID drift on {case['text']}"

    for case in fx["sense_v2_cases"]:
        ids, _ = encode_source(case["text"], case["mode"], max_len=128, schema=2)
        assert ids == case["ids"], f"Sense v2 ID drift on {case['text']} ({case['mode']})"

    # Cross-check exact JS parity against the same golden JSON fixture
    js_check = """
import fs from 'node:fs';
import { normalizeText } from './web/src/normalizer.js';
import { phonemize } from './web/src/phonology.js';
import { encodeSenseSource, SYMBOLS_V2 } from './web/src/sense_frontend.js';
const fx = JSON.parse(fs.readFileSync('tests/fixtures/parity_v2.json', 'utf8'));
for (const c of fx.voice_v2_cases) {
  const n = normalizeText(c.text);
  const ph = phonemize(c.text, 'phonological', { rules: 'v2', schema: 2, normalize: true });
  if (n !== c.normalized || JSON.stringify(ph.symbols) !== JSON.stringify(c.symbols) || JSON.stringify(ph.ids) !== JSON.stringify(c.ids)) {
    console.error('JS_VOICE_PARITY_MISMATCH', c.text, { n, syms: ph.symbols, ids: ph.ids });
    process.exit(1);
  }
}
for (const c of fx.sense_v2_cases) {
  const { ids } = encodeSenseSource(c.text, c.mode, SYMBOLS_V2, 128);
  if (JSON.stringify(ids) !== JSON.stringify(c.ids)) {
    console.error('JS_SENSE_PARITY_MISMATCH', c.text, c.mode, ids, c.ids);
    process.exit(1);
  }
}
console.log('PARITY_V2_OK');
"""
    res = subprocess.run(["node", "--input-type=module", "-e", js_check], cwd=REPO_ROOT, capture_output=True, text=True)
    assert res.returncode == 0 and "PARITY_V2_OK" in res.stdout, res.stderr + res.stdout


def test_android_kotlin_sdk_and_ios_guide_contracts():
    adir = REPO_ROOT / "android" / "shobdo-android"
    gradle = (adir / "build.gradle.kts").read_text(encoding="utf-8")
    assert "onnxruntime-android" in gradle
    for kt in (
        "src/main/kotlin/dev/shobdo/ShobdoModelManager.kt",
        "src/main/kotlin/dev/shobdo/BanglaPhonology.kt",
        "src/main/kotlin/dev/shobdo/SenseFrontend.kt",
        "src/main/kotlin/dev/shobdo/VoiceEngine.kt",
        "src/main/kotlin/dev/shobdo/SenseEngine.kt",
        "src/main/kotlin/dev/shobdo/EarEngine.kt",
        "src/main/kotlin/dev/shobdo/ReadEngine.kt",
        "src/test/kotlin/dev/shobdo/ParityV2Test.kt",
    ):
        p = adir / kt
        assert p.is_file(), f"Missing Android SDK file: {kt}"
    mgr = (adir / "src/main/kotlin/dev/shobdo/ShobdoModelManager.kt").read_text(encoding="utf-8")
    assert "SHA-256" in mgr and ".part" in mgr and "ALLOWED_HOSTS" in mgr

    ios = (REPO_ROOT / "docs" / "IOS_COREML_ORT_GUIDE.md").read_text(encoding="utf-8")
    assert "CoreML" in ios and "AVAudioEngine" in ios and "30 MB" in ios


def test_rambler_v2_bundler_include_all_and_release_ci():
    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp)
        models = tp / "models"
        models.mkdir()
        (models / "shobdo-sense-encoder-int8.onnx").write_bytes(b"sense-enc")
        (models / "shobdo-sense-decoder-int8.onnx").write_bytes(b"sense-dec")
        (models / "shobdo-sense-tokenizer.json").write_text("{}", encoding="utf-8")
        (models / "shobdo-sense-meta.json").write_text(json.dumps({"frontend": {"fingerprint": "s-fp"}}), encoding="utf-8")
        (models / "shobdo-voice-v0.1.onnx").write_bytes(b"voice-full")
        (models / "shobdo-voice-v0.1.json").write_text(json.dumps({"frontend_fingerprint": "v-fp"}), encoding="utf-8")
        (models / "shobdo-ear-fc22-int8.onnx").write_bytes(b"ear-fc22")
        (models / "shobdo-ear-fc22-int8.json").write_text("{}", encoding="utf-8")
        (models / "shobdo-read-det-int8.onnx").write_bytes(b"read-det")
        (models / "shobdo-read-rec-int8.onnx").write_bytes(b"read-rec")
        (models / "shobdo-read-meta.json").write_text("{}", encoding="utf-8")

        out = tp / "bundle"
        res = subprocess.run(
            ["python3", str(REPO_ROOT / "scripts" / "export_rambler_bundle.py"),
             "--models-dir", str(models), "--output", str(out), "--release-tag", "v1.0.0", "--include-all"],
            capture_output=True, text=True,
        )
        assert res.returncode == 0, res.stderr
        m2 = json.loads((out / "rambler_manifest.v2.json").read_text(encoding="utf-8"))
        assert m2["schema_version"] == 2
        assert set(m2["families"].keys()) == {"voice", "sense", "ear", "read"}
        assert m2["max_file_bytes"] == 30_000_000
        assert (out / "SHA256SUMS.txt").is_file()

    rel_yml = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "id-token: write" in rel_yml
    assert "pypi-publish" in rel_yml
    assert "--provenance" in rel_yml
    assert "export_rambler_bundle.py" in rel_yml
