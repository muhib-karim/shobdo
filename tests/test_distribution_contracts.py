"""Tests for Shobdo v1.0 distribution contracts: npm/TS monorepo, Android SDK, iOS guide, Rambler v2 bundler & Release CI."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile

from tests._helpers import REPO_ROOT


def test_npm_typescript_monorepo_contracts():
    root_pkg = json.loads((REPO_ROOT / "package.json").read_text(encoding="utf-8"))
    assert root_pkg.get("private") is True and "packages/*" in root_pkg.get("workspaces", [])
    for sub in ("phonology", "web", "node"):
        pdir = REPO_ROOT / "packages" / sub
        pkg, tsc = json.loads((pdir / "package.json").read_text(encoding="utf-8")), json.loads((pdir / "tsconfig.json").read_text(encoding="utf-8"))
        assert (pkg["name"], pkg["version"], pkg["license"], tsc["compilerOptions"]["strict"]) == (f"@shobdo/{sub}", "2.0.0", "Apache-2.0", True)
        assert (pdir / "src" / "index.ts").is_file() and (sub != "phonology" or not pkg.get("dependencies"))


def test_parity_v2_golden_fixture_matches_python_and_js():
    from shobdo_norm import normalize_text
    from shobdo_sense.frontend import encode_source
    from shobdo_voice.text import phonemize
    fx = json.loads((REPO_ROOT / "tests" / "fixtures" / "parity_v2.json").read_text(encoding="utf-8"))
    assert fx["schema_version"] == 2 and len(fx["voice_v2_cases"]) >= 10 and len(fx["sense_v2_cases"]) >= 6
    for c in fx["voice_v2_cases"]:
        ph = phonemize(c["text"], mode="phonological", rules="v2", schema=2, normalize=True)
        assert (normalize_text(c["text"]), list(ph.symbols), list(ph.ids)) == (c["normalized"], c["symbols"], c["ids"])
    for c in fx["sense_v2_cases"]:
        assert encode_source(c["text"], c["mode"], max_len=128, schema=2)[0] == c["ids"]
    js_check = """import fs from 'node:fs'; import { normalizeText } from './web/src/normalizer.js'; import { phonemize } from './web/src/phonology.js'; import { encodeSenseSource, SYMBOLS_V2 } from './web/src/sense_frontend.js';
const fx = JSON.parse(fs.readFileSync('tests/fixtures/parity_v2.json', 'utf8'));
for (const c of fx.voice_v2_cases) { const ph = phonemize(c.text, 'phonological', { rules: 'v2', schema: 2, normalize: true });
  if (normalizeText(c.text) !== c.normalized || JSON.stringify(ph.symbols) !== JSON.stringify(c.symbols) || JSON.stringify(ph.ids) !== JSON.stringify(c.ids)) process.exit(1); }
for (const c of fx.sense_v2_cases) if (JSON.stringify(encodeSenseSource(c.text, c.mode, SYMBOLS_V2, 128).ids) !== JSON.stringify(c.ids)) process.exit(1);
console.log('PARITY_V2_OK');"""
    res = subprocess.run(["node", "--input-type=module", "-e", js_check], cwd=REPO_ROOT, capture_output=True, text=True)
    assert res.returncode == 0 and "PARITY_V2_OK" in res.stdout, res.stderr


def test_android_kotlin_sdk_and_ios_guide_contracts():
    adir = REPO_ROOT / "android" / "shobdo-android"
    assert "onnxruntime-android" in (adir / "build.gradle.kts").read_text(encoding="utf-8")
    for kt in ("ShobdoModelManager.kt", "BanglaPhonology.kt", "SenseFrontend.kt", "VoiceEngine.kt", "SenseEngine.kt", "EarEngine.kt", "ReadEngine.kt"):
        assert (adir / "src" / "main" / "kotlin" / "dev" / "shobdo" / kt).is_file()
    assert (adir / "src" / "test" / "kotlin" / "dev" / "shobdo" / "ParityV2Test.kt").is_file()
    mgr = (adir / "src" / "main" / "kotlin" / "dev" / "shobdo" / "ShobdoModelManager.kt").read_text(encoding="utf-8")
    ios = (REPO_ROOT / "docs" / "IOS_COREML_ORT_GUIDE.md").read_text(encoding="utf-8")
    assert all(t in mgr for t in ("SHA-256", ".part", "ALLOWED_HOSTS")) and all(t in ios for t in ("CoreML", "AVAudioEngine", "30 MB"))


def test_rambler_v2_bundler_include_all_and_release_ci():
    with tempfile.TemporaryDirectory() as tmp:
        models, out = Path(tmp) / "models", Path(tmp) / "bundle"
        models.mkdir()
        for fn, data in (("shobdo-sense-encoder-int8.onnx", b"sense-enc"), ("shobdo-sense-decoder-int8.onnx", b"sense-dec"), ("shobdo-voice-v0.1.onnx", b"voice-full"),
                         ("shobdo-ear-fc22-int8.onnx", b"ear-fc22"), ("shobdo-read-det-int8.onnx", b"read-det"), ("shobdo-read-rec-int8.onnx", b"read-rec")):
            (models / fn).write_bytes(data)
        for fn, obj in (("shobdo-sense-tokenizer.json", {}), ("shobdo-sense-meta.json", {"frontend": {"fingerprint": "s-fp"}}),
                        ("shobdo-voice-v0.1.json", {"frontend_fingerprint": "v-fp"}), ("shobdo-ear-fc22-int8.json", {}), ("shobdo-read-meta.json", {})):
            (models / fn).write_text(json.dumps(obj), encoding="utf-8")
        res = subprocess.run(["python3", str(REPO_ROOT / "scripts" / "export_rambler_bundle.py"), "--models-dir", str(models), "--output", str(out), "--release-tag", "v1.0.0", "--include-all"], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr
        m2 = json.loads((out / "rambler_manifest.v2.json").read_text(encoding="utf-8"))
        assert (m2["schema_version"], set(m2["families"].keys()), m2["max_file_bytes"]) == (2, {"voice", "sense", "ear", "read"}, 30_000_000) and (out / "SHA256SUMS.txt").is_file()
    rel = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert all(t in rel for t in ("id-token: write", "pypi-publish", "--provenance", "export_rambler_bundle.py"))
