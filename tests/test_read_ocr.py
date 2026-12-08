"""Tests for Shobdo Read (DBNet-Lite + SVTR-CTC Bangla OCR): Canvas golden Py<->JS parity, image limits, NFC/kar validation, confidence gate, RAQM guard, and LOC budget."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import struct
import subprocess

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_read_canvas_py_js_golden_tensor_parity_and_limits():
    from shobdo_read.postprocess import resize_and_normalize_line_rgb, validate_image_limits

    # Reject >16 MP or >10 MB loudly
    validate_image_limits(width=1600, height=1200, byte_size=2_000_000)
    for w, h, b in ((5000, 4000, 1_000_000), (1000, 1000, 12_000_000), (0, 100, 100)):
        raised = False
        try:
            validate_image_limits(w, h, b)
        except ValueError:
            raised = True
        assert raised, f"validate_image_limits must reject ({w}, {h}, {b})"

    fixture_json = REPO_ROOT / "tests" / "fixtures" / "read_canvas_golden.json"
    fixture_bin = REPO_ROOT / "tests" / "fixtures" / "read_canvas_golden.bin"
    assert fixture_json.is_file() and fixture_bin.is_file(), "Missing golden Read Canvas fixtures"
    meta = json.loads(fixture_json.read_text(encoding="utf-8"))

    # Deterministic 64x32 RGB Bangla-text-like gradient pattern
    w_in, h_in = 64, 32
    rgb = [((x * 7 + y * 13 + c * 53) & 255) for y in range(h_in) for x in range(w_in) for c in range(3)]
    chw_py, out_h, out_w = resize_and_normalize_line_rgb(rgb, w_in, h_in, target_h=48, max_w=320)
    assert out_h == 48 and out_w == meta["out_w"] and len(chw_py) == 3 * out_h * out_w

    golden = struct.unpack(f"<{len(chw_py)}f", fixture_bin.read_bytes())
    max_err_golden = max(abs(a - b) for a, b in zip(chw_py, golden))
    assert max_err_golden <= 1e-4, f"Python Canvas tensor drifted from golden: {max_err_golden}"

    js = f"""
import fs from 'node:fs';
import {{ resizeAndNormalizeLineRgb, validateImageLimits }} from './web/src/read_canvas.js';
let badCaught = false;
try {{ validateImageLimits(5000, 4000, 1000); }} catch {{ badCaught = true; }}
if (!badCaught) {{ console.error('JS failed to reject >16MP'); process.exit(1); }}
const wIn = 64, hIn = 32;
const rgb = new Uint8Array(wIn * hIn * 3);
let p = 0;
for (let y = 0; y < hIn; y++) for (let x = 0; x < wIn; x++) for (let c = 0; c < 3; c++) rgb[p++] = (x * 7 + y * 13 + c * 53) & 255;
const {{ data, height, width }} = resizeAndNormalizeLineRgb(rgb, wIn, hIn, 48, 320);
const buf = fs.readFileSync('./tests/fixtures/read_canvas_golden.bin');
const golden = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
if (height !== 48 || width !== {meta['out_w']} || data.length !== golden.length) {{
  console.error('JS Canvas shape mismatch', height, width, data.length, golden.length); process.exit(1);
}}
let maxErr = 0;
for (let i = 0; i < golden.length; i++) maxErr = Math.max(maxErr, Math.abs(data[i] - golden[i]));
if (maxErr > 1e-4) {{ console.error('JS vs golden Canvas maxErr:', maxErr); process.exit(1); }}
console.log('READ CANVAS PARITY OK maxErr=' + maxErr.toExponential(2));
"""
    res = subprocess.run(["node", "--input-type=module", "-e", js], cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert res.returncode == 0, f"Read JS Canvas parity failed:\n{res.stdout}\n{res.stderr}"


def test_read_vocab_nfc_kar_validation_and_confidence_gate():
    from shobdo_read.postprocess import should_route_to_sense_fix, sort_reading_order, unclip_box_anisotropic
    from shobdo_read.synth import OFL_BENGALI_FONTS, canonicalize_ocr_label
    from shobdo_read.vocab import READ_SYMBOLS, READ_VOCAB_SIZE, ctc_decode_with_conf, is_valid_bengali_nfc

    assert READ_VOCAB_SIZE == 188 and len(READ_SYMBOLS) == 188 and READ_SYMBOLS[0] == "<blank>"
    assert len(OFL_BENGALI_FONTS) == 12
    assert canonicalize_ocr_label("বা\u09a1\u09bcি ক্ষৌ স্ত্রী") == "বা\u09dcি ক্ষৌ স্ত্রী"

    # Valid NFC vs illegal dangling kar/virama and consecutive duplicate vowel-sign kars
    assert is_valid_bengali_nfc("বিজ্ঞান ও শিক্ষা") is True
    assert is_valid_bengali_nfc("কোথায় নৌকা গড়ো") is True  # legitimate NFC two-part vowels
    assert is_valid_bengali_nfc("ক\u09c7\u09beল") is True  # distinct non-identical kars (e-kar + aa-kar)
    assert is_valid_bengali_nfc("ক\u09c7\u09d7ল") is True  # distinct non-identical kars (e-kar + au-length-mark)
    assert is_valid_bengali_nfc("\u09bfবাংলা") is False  # leading dangling kar
    assert is_valid_bengali_nfc("বা\u09cd\u09cdলা") is False  # double hasanta
    for dup_kar in ("ক\u09be\u09beল", "ক\u09bf\u09bf", "ক\u09c1\u09c1", "ক\u09c2\u09c2", "ক\u09c4\u09c4", "ক\u09cb\u09cb", "ক\u09cc\u09cc", "ক\u09d7\u09d7"):
        assert is_valid_bengali_nfc(dup_kar) is False, f"Duplicate kar must fail NFC check: {dup_kar!r}"

    # Confidence gate: >=0.92 & valid NFC bypasses Sense <fix>; <0.92 or invalid NFC triggers <fix>
    assert should_route_to_sense_fix("বিজ্ঞান ও শিক্ষা", mean_conf=0.96) is False
    assert should_route_to_sense_fix("বিজ্ঞান ও শিক্ষা", mean_conf=0.84) is True
    assert should_route_to_sense_fix("\u09bfবাংলা", mean_conf=0.99) is True
    assert should_route_to_sense_fix("ক\u09be\u09beল", mean_conf=0.99) is True

    # 1:1 Py <-> JS parity for isValidBengaliNfc and shouldRouteToSenseFix across read_postprocess.js & repair_guard.js
    nfc_probes = [
        ("বিজ্ঞান ও শিক্ষা", True),
        ("কোথায় নৌকা গড়ো", True),
        ("ক\u09c7\u09beল", True),
        ("ক\u09c7\u09d7ল", True),
        ("", False),
        ("\u09bfবাংলা", False),
        ("\u09cdবাংলা", False),
        ("বা\u09cd\u09cdলা", False),
        ("ক\u09be\u09beল", False),
        ("ক\u09bf\u09bf", False),
        ("ক\u09c1\u09c1", False),
        ("ক\u09c4\u09c4", False),
        ("ক\u09cb\u09cb", False),
        ("ক\u09cc\u09cc", False),
        ("ক\u09d7\u09d7", False),
    ]
    js_nfc = f"""
import {{ isValidBengaliNfc as readNfc, shouldRouteToSenseFix }} from './web/src/read_postprocess.js';
import {{ isValidBengaliNfc as guardNfc, CalibratedRepairGuard }} from './web/src/repair_guard.js';
const probes = {json.dumps(nfc_probes, ensure_ascii=False)};
const guard = CalibratedRepairGuard.forOcr();
for (const [text, expected] of probes) {{
  if (readNfc(text) !== expected) {{ console.error('read_postprocess NFC mismatch:', JSON.stringify(text)); process.exit(1); }}
  if (guardNfc(text) !== expected) {{ console.error('repair_guard NFC mismatch:', JSON.stringify(text)); process.exit(1); }}
  if (text.trim()) {{
    const expRoute = !expected;
    if (shouldRouteToSenseFix(text, 0.99) !== expRoute) {{ console.error('shouldRouteToSenseFix mismatch:', JSON.stringify(text)); process.exit(1); }}
    if (guard.shouldRoute(text, 0.99) !== expRoute) {{ console.error('guard.shouldRoute mismatch:', JSON.stringify(text)); process.exit(1); }}
  }}
}}
console.log('READ NFC PARITY OK');
"""
    nfc_res = subprocess.run(["node", "--input-type=module", "-e", js_nfc], cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert nfc_res.returncode == 0, f"Read/Guard JS NFC parity failed:\n{nfc_res.stdout}\n{nfc_res.stderr}"

    # Anisotropic unclip expands height more than width (preserving upper/lower Bangla diacritics)
    ux0, uy0, ux1, uy1 = unclip_box_anisotropic((100.0, 100.0, 200.0, 120.0), unclip_x=1.4, unclip_y=1.9)
    assert (uy1 - uy0) / 20.0 > (ux1 - ux0) / 100.0
    ordered = sort_reading_order([{"box": (10, 80, 100, 100), "text": "b"}, {"box": (10, 10, 100, 30), "text": "a"}])
    assert [x["text"] for x in ordered] == ["a", "b"]

    # CTC decode with confidence
    idx_a = READ_SYMBOLS.index("আ")
    idx_m = READ_SYMBOLS.index("ম")
    txt, conf = ctc_decode_with_conf([(0, 0.99), (idx_a, 0.95), (idx_a, 0.97), (0, 0.98), (idx_m, 0.93)])
    assert txt == "আম" and conf >= 0.94


def test_read_loc_budget_and_export_gate():
    from shobdo_read.export import validate_read_export_bundle
    from shobdo_sense.data_builder import corrupt_bangla_ocr

    py_files = sorted((REPO_ROOT / "shobdo_read").glob("*.py"))
    js_files = [
        REPO_ROOT / "web" / "src" / "read_postprocess.js",
        REPO_ROOT / "web" / "src" / "read_canvas.js",
        REPO_ROOT / "web" / "src" / "onnx_read.js",
    ]
    assert len(py_files) >= 10
    py_loc = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in py_files)
    js_loc = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in js_files)
    assert py_loc <= 1500, f"shobdo_read/ exceeded 1,500 Py LOC budget: {py_loc}"
    assert js_loc <= 500, f"web/src/*read*.js exceeded 500 JS LOC budget: {js_loc}"

    for p in py_files:
        ast.parse(p.read_text(encoding="utf-8"), filename=str(p))

    assert validate_read_export_bundle(det_bytes=2_200_000, rec_bytes=7_400_000, rec_node_names=["/backbone/Conv", "/ctc/MatMul"])["ok"] is True
    # SGM training-only head leaking into export must raise ValueError
    raised = False
    try:
        validate_read_export_bundle(det_bytes=2_200_000, rec_bytes=7_400_000, rec_node_names=["/sgm_head/MatMul"])
    except ValueError:
        raised = True
    assert raised

    import random
    corrupted = corrupt_bangla_ocr("বিজ্ঞান ও বাংলা ভাষা", random.Random(7))
    assert corrupted is None or isinstance(corrupted, str)
