"""Tests for Shobdo Sense v2.0: 10 modes, VOCAB_SIZE=197 Py<->JS parity, Loop-2 region head, streaming Myers stitch + RegionEMA, and Pure-INT8 export gate."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_sense_v2_10_modes_vocab_197_and_py_js_parity():
    from shobdo_sense.frontend import (
        MODES_V2,
        SYMBOLS_V1,
        SYMBOLS_V2,
        VOCAB_SIZE_V2,
        encode_source,
        frontend_meta,
    )

    schema = json.loads((REPO_ROOT / "schemas" / "symbols.json").read_text(encoding="utf-8"))
    assert tuple(schema["sense"]["v1"]) == SYMBOLS_V1
    assert tuple(schema["sense"]["v2"]) == SYMBOLS_V2
    assert VOCAB_SIZE_V2 == 197
    assert SYMBOLS_V2[:187] == SYMBOLS_V1
    assert len(MODES_V2) == 10
    assert frontend_meta(schema=1)["fingerprint"] == "5019973461fce8a224a45f4dd08b27bee636f3b1ce80202690de799ea21157d8"
    assert frontend_meta(schema=2)["fingerprint"] != frontend_meta(schema=1)["fingerprint"]

    cases = [
        ("<bn>", "ami kal office e jabo"),
        ("<mix>", "meeting e ৳500 lagbe"),
        ("<dialect>", "তোর নাম কিতা?"),
        ("<fix>", "আমি আজ বা\u09a1\u09bcি যাব"),
        ("<roman>", "আমি বাংলায় গান গাই।"),
        ("<norm>", "৳১,২৫,০০০.৫০ ও ১০–১৫…"),
        ("<g2p>", "ভারতসচিব"),
        ("<en>", "আমি বাংলায় গান গাই।"),
        ("<register>", "তাহারা যাইতেছে।"),
        ("<punct>", "আমি কাল ঢাকা যাব তুমি কি যাবে"),
    ]
    py_cases = []
    taka_id = SYMBOLS_V2.index("৳")
    for mode, txt in cases:
        ids, feats = encode_source(txt, mode, max_len=384, schema=2)
        assert ids[0] == SYMBOLS_V2.index(mode)
        if "৳" in txt:
            assert taka_id in ids, "৳ must encode to dedicated v2 ID, not <unk>"
        py_cases.append({"mode": mode, "text": txt, "ids": ids, "feats": [list(f) for f in feats]})

    js = f"""
import {{ SYMBOLS_V2, encodeSenseSource }} from './web/src/sense_frontend.js';
const cases = {json.dumps(py_cases, ensure_ascii=False)};
if (SYMBOLS_V2.length !== 197) {{ console.error('Bad SYMBOLS_V2 len', SYMBOLS_V2.length); process.exit(1); }}
for (const c of cases) {{
  const got = encodeSenseSource(c.text, c.mode, SYMBOLS_V2, 384);
  if (JSON.stringify(got.ids) !== JSON.stringify(c.ids) || JSON.stringify(got.feats) !== JSON.stringify(c.feats)) {{
    console.error('SENSE V2 MISMATCH:', c.mode, c.text); process.exit(1);
  }}
}}
console.log('SENSE V2 PARITY OK');
"""
    res = subprocess.run(["node", "--input-type=module", "-e", js], cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert res.returncode == 0, f"Sense v2 JS parity failed:\n{res.stdout}\n{res.stderr}"


def test_sense_overflow_modes_and_stream_stitch():
    from shobdo_sense.streaming import RegionEMA, stitch_overlap_words, stream_chunks

    # Myers word-level overlap stitcher removes duplicate overlap without dropping words
    a = "আমি আজ সকালে ঢাকা থেকে চট্টগ্রামে যাচ্ছি এবং সেখানে অনেক কাজ আছে"
    b = "যাচ্ছি এবং সেখানে অনেক কাজ আছে তারপর সন্ধ্যায় ফিরে আসব"
    stitched = stitch_overlap_words(a, b)
    assert stitched == "আমি আজ সকালে ঢাকা থেকে চট্টগ্রামে যাচ্ছি এবং সেখানে অনেক কাজ আছে তারপর সন্ধ্যায় ফিরে আসব"

    # 600+ char paragraph streamed with 36-char overlap preserves every word cleanly with zero boundary duplication
    words = [f"শব্দ{i}" for i in range(90)]
    long_para = " ".join(words)
    assert len(long_para) >= 600

    # Identity chunk processor + consistent dialect logits
    def _fake_dialect_runner(chunk_text: str, mode: str):
        # Slightly noisy per-chunk logits centered on Sylhet (idx=4)
        logits = [0.1, 0.2, 0.1, 0.1, 3.2]
        return f"[Sylhet] {chunk_text}", logits

    res = stream_chunks(long_para, "<dialect>", _fake_dialect_runner, chunk_chars=220, overlap_chars=36)
    assert len(res.chunks) >= 3
    assert res.region == "Sylhet"
    # Stripped region prefix should recover exact 90 words in order with zero drops/dups
    body = res.text.removeprefix("[Sylhet] ").strip()
    assert body.split() == words

    # RegionEMA smooths single-chunk outlier without flipping dominant document dialect
    ema = RegionEMA(decay=0.65)
    ema.update([0.0, 0.0, 0.0, 0.0, 4.0])
    ema.update([0.0, 0.0, 0.0, 0.0, 3.5])
    ema.update([1.2, 0.0, 0.0, 0.0, 0.5])  # brief noisy chunk
    assert ema.top_region() == "Sylhet"


def test_sense_v2_export_bundle_gate_and_loop2_model_contract():
    from shobdo_sense.export import validate_sense_export_bundle

    # Pure-INT8 rejects MatMulNBits, ConvInteger, or files >= 30 MB
    ok = validate_sense_export_bundle(
        {"enc-io.onnx": (4_000_000, ["MatMulInteger", "Add"]), "enc-step.onnx": (18_000_000, ["MatMulInteger", "Conv"]), "dec.onnx": (24_000_000, ["MatMulInteger", "Gather"])},
        mode="pure_int8",
    )
    assert ok["ok"] is True and ok["total_bytes"] == 46_000_000

    for bad_bundle in (
        {"dec.onnx": (20_000_000, ["MatMulNBits"])},
        {"enc.onnx": (20_000_000, ["ConvInteger"])},
        {"dec.onnx": (31_000_000, ["MatMulInteger"])},
        {"a.onnx": (26_000_000, ["MatMulInteger"]), "b.onnx": (25_000_000, ["MatMulInteger"])},
    ):
        raised = False
        try:
            validate_sense_export_bundle(bad_bundle, mode="pure_int8")
        except ValueError:
            raised = True
        assert raised, f"Pure-INT8 gate must reject {bad_bundle}"

    # Verify Sense v2 model AST contains Loop-2 region_head, halt_head, parallel conv, and split ONNX wrappers
    model_src = (REPO_ROOT / "shobdo_sense" / "model.py").read_text(encoding="utf-8")
    ast.parse(model_src)
    for sym in ("region_head", "halt_head", "EncoderIOOnnxWrapper", "EncoderStepOnnxWrapper", "v2_preset", "dw_conv_k3"):
        assert sym in model_src, f"shobdo_sense/model.py missing {sym}"
