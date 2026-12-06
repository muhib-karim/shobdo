"""Regression tests pinning silent production bugs fixed in Phase 0 Task 2:
1. id() cache aliasing in mix_latin_bias_ids and _SP_PIECES_CACHE
2. Silent >254-char truncation in encode_source (explicit on_overflow='raise' + encode_source_chunks)
3. Silent unknown-voice speaker-0 fallback in web/src/onnx_voice.js
4. Dynamic --voice CLI validation in shobdo/cli.py
5. Auto-discovering unittest CI + concurrency cancellation in .github/workflows/ci.yml
"""

from __future__ import annotations

import gc
from pathlib import Path
import subprocess

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_content_hash_cache_no_id_aliasing():
    from shobdo_sense.frontend import mix_latin_bias_ids

    # Allocate & free many equal-length piece lists to trigger id() address reuse
    p1 = ["<pad>", "</s>", "<unk>", "\u2581office", "office", "\u2581meeting", "meeting"]
    assert mix_latin_bias_ids("office meeting", p1) == [3, 4, 5, 6]
    del p1
    gc.collect()
    p2 = ["<pad>", "</s>", "<unk>", "\u2581laptop", "laptop", "\u2581office", "office"]
    assert mix_latin_bias_ids("office laptop", p2) == [3, 4, 5, 6]
    assert mix_latin_bias_ids("meeting", p2) == []

    # Ensure train.py also no longer keys _SP_PIECES_CACHE on bare id(sp)
    t_src = (REPO_ROOT / "shobdo_sense" / "train.py").read_text(encoding="utf-8")
    assert "_SP_PIECES_CACHE.get(id(" not in t_src


def test_encode_source_on_overflow_raise_and_chunk():
    from shobdo_sense.frontend import encode_source, encode_source_chunks

    long_text = " ".join(f"word{i}" for i in range(80))  # > 400 chars
    # Default backward-compatible truncate stays intact
    ids, feats = encode_source(long_text, "<bn>", max_len=256)
    assert len(ids) == 256 and len(feats) == 256

    # Explicit on_overflow='raise' must fail loudly with exact lengths
    try:
        encode_source(long_text, "<bn>", max_len=256, on_overflow="raise")
        raise AssertionError("Expected ValueError on overflow")
    except ValueError as exc:
        msg = str(exc)
        assert "254" in msg and str(len(long_text)) in msg

    # Lossless chunking produces multiple valid chunks covering the tail word
    chunks = encode_source_chunks(long_text, "<bn>", max_len=128, overlap=24)
    assert len(chunks) >= 4
    for c_ids, c_feats, c_txt in chunks:
        assert len(c_ids) <= 128 and len(c_ids) == len(c_feats)
    assert "word79" in chunks[-1][2]


def test_js_unknown_voice_throws_instead_of_fallback():
    node_code = (
        "import { ShobdoVoiceEngine } from './web/src/onnx_voice.js';\n"
        "globalThis.window = { ort: { Tensor: class { constructor(t,d,s){this.t=t;this.d=d;this.s=s;} } } };\n"
        "const e = new ShobdoVoiceEngine('./models');\n"
        "e.metas.full = { voices: ['female', 'male'], sample_rate: 24000, hop: 256 };\n"
        "e.sessions.full = { run: async () => { throw new Error('should not run'); } };\n"
        "try {\n"
        "  await e.synthesize('বাংলা', { voice: 'nonexistent_speaker' });\n"
        "  process.exit(2);\n"
        "} catch (err) {\n"
        "  if (!String(err.message).includes('nonexistent_speaker')) process.exit(3);\n"
        "  console.log('JS_VOICE_THROW_OK');\n"
        "}\n"
    )
    res = subprocess.run(["node", "--input-type=module", "-e", node_code], cwd=REPO_ROOT, capture_output=True, text=True)
    assert res.returncode == 0, f"Node unknown-voice test failed: {res.stderr}"
    assert "JS_VOICE_THROW_OK" in res.stdout


def test_cli_voice_not_hardcoded_and_ci_uses_unittest_discover():
    cli_src = (REPO_ROOT / "shobdo" / "cli.py").read_text(encoding="utf-8")
    assert 'choices": ("female", "male")' not in cli_src

    ci_src = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "python3 -m unittest discover -s tests -v" in ci_src
    assert "cancel-in-progress: true" in ci_src
    assert "scripts/verify_provenance.py" in ci_src
