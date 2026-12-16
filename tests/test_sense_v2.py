"""Tests for Shobdo Sense v2.0: 10 modes, VOCAB_SIZE=197 Py<->JS parity, Loop-2 region head, streaming Myers stitch + RegionEMA, and Pure-INT8 export gate."""
from __future__ import annotations

import ast
import json
import subprocess

from tests._helpers import REPO_ROOT


def test_sense_v2_10_modes_vocab_197_and_py_js_parity():
    from shobdo_sense.frontend import MODES_V2, SYMBOLS_V1, SYMBOLS_V2, VOCAB_SIZE_V2, encode_source, frontend_meta
    schema = json.loads((REPO_ROOT / "schemas" / "symbols.json").read_text(encoding="utf-8"))
    assert tuple(schema["sense"]["v1"]) == SYMBOLS_V1 and tuple(schema["sense"]["v2"]) == SYMBOLS_V2 and VOCAB_SIZE_V2 == 197 and SYMBOLS_V2[:187] == SYMBOLS_V1 and len(MODES_V2) == 10
    assert frontend_meta(schema=1)["fingerprint"] == "5019973461fce8a224a45f4dd08b27bee636f3b1ce80202690de799ea21157d8" and frontend_meta(schema=2)["fingerprint"] != frontend_meta(schema=1)["fingerprint"]
    cases = [("<bn>", "ami kal office e jabo"), ("<mix>", "meeting e ৳500 lagbe"), ("<dialect>", "তোর নাম কিতা?"), ("<fix>", "আমি আজ বা\u09a1\u09bcি যাব"),
             ("<roman>", "আমি বাংলায় গান গাই।"), ("<norm>", "৳১,২৫,০০০.৫০ ও ১০–১৫…"), ("<g2p>", "ভারতসচিব"), ("<en>", "আমি বাংলায় গান গাই।"),
             ("<register>", "তাহারা যাইতেছে।"), ("<punct>", "আমি কাল ঢাকা যাব তুমি কি যাবে")]
    py_cases, taka_id = [], SYMBOLS_V2.index("৳")
    for mode, txt in cases:
        ids, feats = encode_source(txt, mode, max_len=384, schema=2)
        assert ids[0] == SYMBOLS_V2.index(mode) and ("৳" not in txt or taka_id in ids)
        py_cases.append({"mode": mode, "text": txt, "ids": ids, "feats": [list(f) for f in feats]})
    js = f"""import {{ SYMBOLS_V2, encodeSenseSource }} from './web/src/sense_frontend.js';
if (SYMBOLS_V2.length !== 197) process.exit(1);
for (const c of {json.dumps(py_cases, ensure_ascii=False)}) {{
  const g = encodeSenseSource(c.text, c.mode, SYMBOLS_V2, 384);
  if (JSON.stringify(g.ids) !== JSON.stringify(c.ids) || JSON.stringify(g.feats) !== JSON.stringify(c.feats)) process.exit(1);
}}"""
    assert subprocess.run(["node", "--input-type=module", "-e", js], cwd=str(REPO_ROOT), capture_output=True, text=True).returncode == 0


def test_sense_overflow_modes_and_stream_stitch():
    from shobdo_sense.streaming import RegionEMA, stitch_overlap_words, stream_chunks
    a, b = "আমি আজ সকালে ঢাকা থেকে চট্টগ্রামে যাচ্ছি এবং সেখানে অনেক কাজ আছে", "যাচ্ছি এবং সেখানে অনেক কাজ আছে তারপর সন্ধ্যায় ফিরে আসব"
    assert stitch_overlap_words(a, b) == "আমি আজ সকালে ঢাকা থেকে চট্টগ্রামে যাচ্ছি এবং সেখানে অনেক কাজ আছে তারপর সন্ধ্যায় ফিরে আসব"
    words = [f"শব্দ{i}" for i in range(90)]
    long_para = " ".join(words)
    assert len(long_para) >= 600
    res = stream_chunks(long_para, "<dialect>", lambda t, _m: (f"[Sylhet] {t}", [0.1, 0.2, 0.1, 0.1, 3.2]), chunk_chars=220, overlap_chars=36)
    assert len(res.chunks) >= 3 and res.region == "Sylhet" and res.text.removeprefix("[Sylhet] ").strip().split() == words
    ema = RegionEMA(decay=0.65)
    for vec in ([0.0, 0.0, 0.0, 0.0, 4.0], [0.0, 0.0, 0.0, 0.0, 3.5], [1.2, 0.0, 0.0, 0.0, 0.5]):
        ema.update(vec)
    assert ema.top_region() == "Sylhet"


def test_sense_v2_export_bundle_gate_and_loop2_model_contract():
    from shobdo_sense.export import validate_sense_export_bundle
    ok = validate_sense_export_bundle({"enc-io.onnx": (4_000_000, ["MatMulInteger", "Add"]), "enc-step.onnx": (18_000_000, ["MatMulInteger", "Conv"]), "dec.onnx": (24_000_000, ["MatMulInteger", "Gather"])}, mode="pure_int8")
    assert ok["ok"] is True and ok["total_bytes"] == 46_000_000
    for bad in ({"dec.onnx": (20_000_000, ["MatMulNBits"])}, {"enc.onnx": (20_000_000, ["ConvInteger"])}, {"dec.onnx": (31_000_000, ["MatMulInteger"])}, {"a.onnx": (26_000_000, ["MatMulInteger"]), "b.onnx": (25_000_000, ["MatMulInteger"])}):
        try:
            validate_sense_export_bundle(bad, mode="pure_int8")
            assert False
        except ValueError:
            pass
    model_src = (REPO_ROOT / "shobdo_sense" / "model.py").read_text(encoding="utf-8")
    ast.parse(model_src)
    assert all(sym in model_src for sym in ("region_head", "halt_head", "EncoderIOOnnxWrapper", "EncoderStepOnnxWrapper", "v2_preset", "dw_conv_k3"))
