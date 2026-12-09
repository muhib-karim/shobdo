"""Tests for canonical schemas/symbols.json, clean-room provenance registry,
salted eval blocklist, and fail-closed frontend_fingerprint validation."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_symbols_schema_strict_append_only():
    from shobdo_sense.frontend import SYMBOLS as SENSE_V1
    from shobdo_voice.text import SYMBOLS as VOICE_V1

    p = REPO_ROOT / "schemas" / "symbols.json"
    assert p.is_file(), "Missing canonical schemas/symbols.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    v1, v2 = data["voice"]["v1"], data["voice"]["v2"]
    assert tuple(v1) == VOICE_V1 and len(v1) == 46
    assert len(v2) == 67 and v2[:46] == v1
    assert v2[46:64] == [
        "I", "U", "@", "3", "V", "A", "ai", "au", "ei",
        "f", "v", "T", "D", "z", "Z", "r\\", "W", "L",
    ]
    assert v2[64:67] == ["oi~", "ou~", "<br>"]

    sv1, sv2 = data["sense"]["v1"], data["sense"]["v2"]
    assert tuple(sv1) == SENSE_V1 and len(sv1) == 187
    assert len(sv2) == 197 and sv2[:187] == sv1
    assert sv2[187:193] == ["<roman>", "<norm>", "<g2p>", "<en>", "<register>", "<punct>"]
    assert sv2[193:197] == ["\u09f3", "\u2013", "\u2014", "\u2026"]


def test_provenance_registry_and_ast_gate():
    from scripts.verify_provenance import verify_registry_and_ast

    res = verify_registry_and_ast(REPO_ROOT)
    assert res["entries"] >= 20
    assert res["blocked_count"] >= 15
    assert res["violations"] == [], f"Unexpected provenance violations: {res['violations']}"


def test_frozen_blocklist_salted_and_zero_raw_text():
    p = REPO_ROOT / "eval" / "frozen_blocklist.json"
    assert p.is_file(), "Missing eval/frozen_blocklist.json"
    raw = p.read_text(encoding="utf-8")
    data = json.loads(raw)
    assert data["schema_version"] == 1
    assert data["salt"] == "shobdo-eval-blocklist-v1"
    ram = data["sets"]["rambler_bangla_dictation"]
    assert ram["count"] >= 158
    assert len(ram["salted_sha256"]) >= 158
    assert len(ram["minhash_13g"]) >= 158
    # Guarantee zero Bengali raw strings leaked into committed blocklist
    assert not any("\u0980" <= ch <= "\u09ff" for ch in raw), "Raw Bengali text found in frozen_blocklist.json"


def test_third_party_notices_documents_vashantor_license():
    txt = (REPO_ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    assert "10.17632/bj5jgk878b.2" in txt
    assert "CC-BY-4.0" in txt.split("7. **Vashantor")[1].split("\n8.")[0]


def test_python_and_js_loaders_fail_closed_on_fingerprint_mismatch():
    from shobdo import SenseONNX, VoiceONNX

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "bad-voice.onnx").write_bytes(b"stub")
        (d / "bad-voice.json").write_text(json.dumps({
            "voices": ["female"], "sample_rate": 24000,
            "frontend_fingerprint": "0" * 64,
        }), encoding="utf-8")
        try:
            VoiceONNX(d / "bad-voice.onnx")
            raise AssertionError("VoiceONNX must fail closed on mismatched frontend_fingerprint")
        except ValueError as exc:
            assert "frontend_fingerprint" in str(exc)

        (d / "shobdo-sense-meta.json").write_text(json.dumps({
            "encoder_file": "e.onnx", "decoder_file": "d.onnx", "tokenizer_file": "t.json",
            "frontend": {"fingerprint": "0" * 64},
        }), encoding="utf-8")
        (d / "shobdo-sense-tokenizer.json").write_text(json.dumps({"pieces": []}), encoding="utf-8")
        try:
            SenseONNX(d)
            raise AssertionError("SenseONNX must fail closed on mismatched frontend fingerprint")
        except ValueError as exc:
            assert "fingerprint" in str(exc)

    # Verify JS exports exact matching fingerprints and fail-closed checks
    node_code = (
        "import { VOICE_FRONTEND_FINGERPRINT } from './web/src/phonology.js';\n"
        "import { SENSE_FRONTEND_FINGERPRINT } from './web/src/sense_frontend.js';\n"
        "import fs from 'node:fs';\n"
        "if (VOICE_FRONTEND_FINGERPRINT !== 'c9f5b3068331a4c31d5fbe977545d5c0885629a0034d45c4de68340e7417990d') process.exit(2);\n"
        "if (SENSE_FRONTEND_FINGERPRINT !== '5019973461fce8a224a45f4dd08b27bee636f3b1ce80202690de799ea21157d8') process.exit(3);\n"
        "const ov = fs.readFileSync('./web/src/onnx_voice.js', 'utf8');\n"
        "const os = fs.readFileSync('./web/src/onnx_sense.js', 'utf8');\n"
        "if (!ov.includes('VOICE_FRONTEND_FINGERPRINT') || !os.includes('SENSE_FRONTEND_FINGERPRINT')) process.exit(4);\n"
        "console.log('JS_FP_OK');\n"
    )
    res = subprocess.run(["node", "--input-type=module", "-e", node_code], cwd=REPO_ROOT, capture_output=True, text=True)
    assert res.returncode == 0, f"Node fingerprint check failed: {res.stderr}"
    assert "JS_FP_OK" in res.stdout


if __name__ == "__main__":
    unittest.main()
