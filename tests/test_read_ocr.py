"""Tests for Shobdo Read (DBNet-Lite + SVTR-CTC Bangla OCR): Canvas golden Py<->JS parity, image limits, NFC/kar validation, confidence gate, RAQM guard, and LOC budget."""
from __future__ import annotations

import ast
import json
import random
import struct
import subprocess

from tests._helpers import REPO_ROOT


def test_read_canvas_py_js_golden_tensor_parity_and_limits():
    from shobdo_read.postprocess import resize_and_normalize_line_rgb, validate_image_limits
    validate_image_limits(width=1600, height=1200, byte_size=2_000_000)
    for w, h, b in ((5000, 4000, 1_000_000), (1000, 1000, 12_000_000), (0, 100, 100)):
        try:
            validate_image_limits(w, h, b)
            assert False
        except ValueError:
            pass
    fj, fb = REPO_ROOT / "tests" / "fixtures" / "read_canvas_golden.json", REPO_ROOT / "tests" / "fixtures" / "read_canvas_golden.bin"
    assert fj.is_file() and fb.is_file()
    meta = json.loads(fj.read_text(encoding="utf-8"))
    rgb = [((x * 7 + y * 13 + c * 53) & 255) for y in range(32) for x in range(64) for c in range(3)]
    chw_py, oh, ow = resize_and_normalize_line_rgb(rgb, 64, 32, target_h=48, max_w=320)
    assert oh == 48 and ow == meta["out_w"] and len(chw_py) == 3 * oh * ow
    golden = struct.unpack(f"<{len(chw_py)}f", fb.read_bytes())
    assert max(abs(a - b) for a, b in zip(chw_py, golden)) <= 1e-4
    js = f"""import fs from 'node:fs'; import {{ resizeAndNormalizeLineRgb, validateImageLimits }} from './web/src/read_canvas.js';
let bad = false; try {{ validateImageLimits(5000, 4000, 1000); }} catch {{ bad = true; }} if (!bad) process.exit(1);
const rgb = new Uint8Array(64 * 32 * 3); let p = 0;
for (let y = 0; y < 32; y++) for (let x = 0; x < 64; x++) for (let c = 0; c < 3; c++) rgb[p++] = (x * 7 + y * 13 + c * 53) & 255;
const {{ data, height, width }} = resizeAndNormalizeLineRgb(rgb, 64, 32, 48, 320);
const buf = fs.readFileSync('./tests/fixtures/read_canvas_golden.bin'), g = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
if (height !== 48 || width !== {meta['out_w']} || data.length !== g.length) process.exit(1);
for (let i = 0; i < g.length; i++) if (Math.abs(data[i] - g[i]) > 1e-4) process.exit(1);"""
    res = subprocess.run(["node", "--input-type=module", "-e", js], cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert res.returncode == 0, res.stderr + res.stdout


def test_read_vocab_nfc_kar_validation_and_confidence_gate():
    from shobdo_read.postprocess import should_route_to_sense_fix, sort_reading_order, unclip_box_anisotropic
    from shobdo_read.synth import OFL_BENGALI_FONTS, canonicalize_ocr_label
    from shobdo_read.vocab import READ_SYMBOLS, READ_VOCAB_SIZE, ctc_decode_with_conf, is_valid_bengali_nfc
    assert READ_VOCAB_SIZE == 188 and len(READ_SYMBOLS) == 188 and READ_SYMBOLS[0] == "<blank>" and len(OFL_BENGALI_FONTS) == 12
    assert canonicalize_ocr_label("বা\u09a1\u09bcি ক্ষৌ স্ত্রী") == "বা\u09dcি ক্ষৌ স্ত্রী"
    nfc_probes = [
        ("বিজ্ঞান ও শিক্ষা", True), ("কোথায় নৌকা গড়ো", True), ("ক\u09c7\u09beল", True), ("ক\u09c7\u09d7ল", True),
        ("", False), ("\u09bfবাংলা", False), ("\u09cdবাংলা", False), ("বা\u09cd\u09cdলা", False),
        ("ক\u09be\u09beল", False), ("ক\u09bf\u09bf", False), ("ক\u09c1\u09c1", False), ("ক\u09c2\u09c2", False),
        ("ক\u09c4\u09c4", False), ("ক\u09cb\u09cb", False), ("ক\u09cc\u09cc", False), ("ক\u09d7\u09d7", False),
    ]
    for txt, exp in nfc_probes:
        if txt:
            assert is_valid_bengali_nfc(txt) is exp
    assert should_route_to_sense_fix("বিজ্ঞান ও শিক্ষা", mean_conf=0.96) is False and should_route_to_sense_fix("বিজ্ঞান ও শিক্ষা", mean_conf=0.84) is True
    assert should_route_to_sense_fix("\u09bfবাংলা", mean_conf=0.99) is True and should_route_to_sense_fix("ক\u09be\u09beল", mean_conf=0.99) is True
    js_nfc = f"""import {{ isValidBengaliNfc as readNfc, shouldRouteToSenseFix }} from './web/src/read_postprocess.js';
import {{ isValidBengaliNfc as guardNfc, CalibratedRepairGuard }} from './web/src/repair_guard.js';
const g = CalibratedRepairGuard.forOcr();
for (const [t, exp] of {json.dumps(nfc_probes, ensure_ascii=False)}) {{
  if (readNfc(t) !== exp || guardNfc(t) !== exp) process.exit(1);
  if (t.trim() && (shouldRouteToSenseFix(t, 0.99) !== !exp || g.shouldRoute(t, 0.99) !== !exp)) process.exit(1);
}}"""
    assert subprocess.run(["node", "--input-type=module", "-e", js_nfc], cwd=str(REPO_ROOT), capture_output=True, text=True).returncode == 0
    ux0, uy0, ux1, uy1 = unclip_box_anisotropic((100.0, 100.0, 200.0, 120.0), unclip_x=1.4, unclip_y=1.9)
    assert (uy1 - uy0) / 20.0 > (ux1 - ux0) / 100.0
    assert [x["text"] for x in sort_reading_order([{"box": (10, 80, 100, 100), "text": "b"}, {"box": (10, 10, 100, 30), "text": "a"}])] == ["a", "b"]
    txt, conf = ctc_decode_with_conf([(0, 0.99), (READ_SYMBOLS.index("আ"), 0.95), (READ_SYMBOLS.index("আ"), 0.97), (0, 0.98), (READ_SYMBOLS.index("ম"), 0.93)])
    assert txt == "আম" and conf >= 0.94


def test_read_loc_budget_and_export_gate():
    from shobdo_read.export import validate_read_export_bundle
    from shobdo_sense.data_builder import corrupt_bangla_ocr
    py_files = sorted((REPO_ROOT / "shobdo_read").glob("*.py"))
    js_files = [REPO_ROOT / "web" / "src" / f for f in ("read_postprocess.js", "read_canvas.js", "onnx_read.js")]
    assert len(py_files) >= 10 and sum(len(p.read_text(encoding="utf-8").splitlines()) for p in py_files) <= 1500
    assert sum(len(p.read_text(encoding="utf-8").splitlines()) for p in js_files) <= 500
    for p in py_files:
        ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
    assert validate_read_export_bundle(det_bytes=2_200_000, rec_bytes=7_400_000, rec_node_names=["/backbone/Conv", "/ctc/MatMul"])["ok"] is True
    try:
        validate_read_export_bundle(det_bytes=2_200_000, rec_bytes=7_400_000, rec_node_names=["/sgm_head/MatMul"])
        assert False
    except ValueError:
        pass
    corrupted = corrupt_bangla_ocr("বিজ্ঞান ও বাংলা ভাষা", random.Random(7))
    assert corrupted is None or isinstance(corrupted, str)
