"""Tests for Shobdo Ear (FC22 cache-aware streaming Bangla+Banglish ASR): golden mel Py<->JS parity, FIR resampler, streaming cache contract, LOC budget, and zero-ConvInteger gate."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import struct
import subprocess

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_ear_mel_py_js_golden_tensor_parity():
    from shobdo_ear.frontend import extract_log_mel, resample_fir

    fixture_json = REPO_ROOT / "tests" / "fixtures" / "ear_mel_golden.json"
    fixture_bin = REPO_ROOT / "tests" / "fixtures" / "ear_mel_golden.bin"
    assert fixture_json.is_file() and fixture_bin.is_file(), "Missing golden Ear mel fixtures"

    meta = json.loads(fixture_json.read_text(encoding="utf-8"))
    pcm_48k = [0.4 * math.sin(2 * math.pi * (220.0 + 600.0 * t / 9600) * t / 48000.0) for t in range(9600)]
    pcm_16k = resample_fir(pcm_48k, src_sr=48000, dst_sr=16000)
    assert abs(len(pcm_16k) - 3200) <= 4

    # Deterministic 16 kHz chirp + speech-like formant signal (0.32s = 5120 samples -> 32 mel frames)
    pcm = [
        0.35 * math.sin(2 * math.pi * (180.0 + 1400.0 * (i / 5120.0)) * (i / 16000.0))
        + 0.20 * math.sin(2 * math.pi * 850.0 * (i / 16000.0))
        for i in range(5120)
    ]
    mel_py, _ = extract_log_mel(pcm)
    assert len(mel_py) == meta["frames"] and len(mel_py[0]) == 80

    raw = fixture_bin.read_bytes()
    golden = struct.unpack(f"<{meta['frames'] * 80}f", raw)
    flat_py = [v for row in mel_py for v in row]
    max_err_golden = max(abs(a - b) for a, b in zip(flat_py, golden))
    assert max_err_golden <= 1e-4, f"Python mel drifted from golden fixture: max_err={max_err_golden}"

    # Verify JS web/src/ear_frontend.js matches Python within <= 1e-4 across all [T, 80] bins AND FIR resampler
    js = f"""
import fs from 'node:fs';
import {{ extractLogMel, resampleFir }} from './web/src/ear_frontend.js';
const pcm48 = {json.dumps(pcm_48k[:960])};
const rsPy = {json.dumps(resample_fir(pcm_48k[:960], 48000, 16000))};
const rsJs = Array.from(resampleFir(new Float32Array(pcm48), 48000, 16000));
if (rsJs.length !== rsPy.length) {{ console.error('FIR len mismatch', rsJs.length, rsPy.length); process.exit(1); }}
let firErr = 0;
for (let i = 0; i < rsPy.length; i++) firErr = Math.max(firErr, Math.abs(rsJs[i] - rsPy[i]));
if (firErr > 1e-4) {{ console.error('FIR err:', firErr); process.exit(1); }}

const pcm = new Float32Array(5120);
for (let i = 0; i < 5120; i++) {{
  pcm[i] = 0.35 * Math.sin(2 * Math.PI * (180.0 + 1400.0 * (i / 5120.0)) * (i / 16000.0))
         + 0.20 * Math.sin(2 * Math.PI * 850.0 * (i / 16000.0));
}}
const {{ mel, frames }} = extractLogMel(pcm);
const buf = fs.readFileSync('./tests/fixtures/ear_mel_golden.bin');
const golden = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
if (frames !== {meta['frames']} || mel.length !== golden.length) {{
  console.error('Shape mismatch', frames, mel.length, golden.length); process.exit(1);
}}
let maxErr = 0;
for (let i = 0; i < golden.length; i++) maxErr = Math.max(maxErr, Math.abs(mel[i] - golden[i]));
if (maxErr > 1e-4) {{ console.error('JS vs golden mel maxErr:', maxErr); process.exit(1); }}
console.log('EAR MEL PARITY OK maxErr=' + maxErr.toExponential(2));
"""
    res = subprocess.run(["node", "--input-type=module", "-e", js], cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert res.returncode == 0, f"Ear JS mel parity failed:\n{res.stdout}\n{res.stderr}"


def test_ear_streaming_cache_contract_vad_and_routing():
    from shobdo_ear import EarConfig, route_to_sense_mode
    from shobdo_ear.frontend import ctc_greedy_decode
    from shobdo_ear.vad import EnergyZCRGate, StreamingVADState

    cfg = EarConfig()
    assert cfg.d_model == 256 and cfg.num_layers == 14 and cfg.num_heads == 4 and cfg.vocab_size == 1025
    assert cfg.cache_shapes() == {
        "cache_k": (14, 1, 4, 64, 64),
        "cache_v": (14, 1, 4, 64, 64),
        "cache_conv": (14, 1, 256, 8),
        "cache_len": (1,),
        "cache_s1": (1, 1, 2, 80),
        "cache_s2": (1, 128, 2, 40),
        "cache_s3": (1, 128, 2, 20),
    }
    assert cfg.cache_ram_bytes() < 2_100_000

    # CTC greedy collapse + NFC composed nukta (ড + ় -> \u09dc)
    pieces = ["<blank>", "\u2581বা", "ড\u09bcি", "\u2581যাব"]
    assert ctc_greedy_decode([0, 1, 1, 0, 2, 2, 0, 3], pieces) == "বা\u09dcি যাব"

    # Sense auto-routing based on Latin script ratio
    assert route_to_sense_mode("আমি আজ সকালে বাড়ি যাব") == "<fix>"
    assert route_to_sense_mode("kal amar office e meeting ache") == "<bn>"
    assert route_to_sense_mode("আমার office-এ আজকে meeting আছে") == "<mix>"

    # VAD pre-roll + silence commit state machine
    gate = EnergyZCRGate(rms_threshold=0.02)
    assert gate.is_speech([0.0] * 320) is False
    assert gate.is_speech([0.2 * math.sin(2 * math.pi * 400 * i / 16000) for i in range(320)]) is True
    vad = StreamingVADState(frame_ms=20, preroll_ms=240, silence_commit_ms=700)
    for _ in range(10):
        ev = vad.step([0.15] * 320, prob=0.9)
    assert vad.in_speech is True
    committed = None
    for _ in range(40):
        ev = vad.step([0.0] * 320, prob=0.05)
        if ev == "commit":
            committed = True
            break
    assert committed is True


def test_ear_loc_budget_and_zero_convinteger():
    from shobdo_ear.export import validate_ear_export_ops

    py_files = sorted((REPO_ROOT / "shobdo_ear").glob("*.py"))
    js_files = [REPO_ROOT / "web" / "src" / "ear_frontend.js", REPO_ROOT / "web" / "src" / "onnx_ear.js"]
    assert len(py_files) >= 8
    py_loc = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in py_files)
    js_loc = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in js_files)
    assert py_loc <= 1500, f"shobdo_ear/ exceeded 1,500 Py LOC budget: {py_loc}"
    assert js_loc <= 500, f"web/src/*ear*.js exceeded 500 JS LOC budget: {js_loc}"

    for p in py_files:
        ast.parse(p.read_text(encoding="utf-8"), filename=str(p))

    assert validate_ear_export_ops(["MatMulInteger", "Conv", "Add", "Softmax"], size_bytes=23_800_000)["ok"] is True
    for bad_ops, bad_sz in ((["ConvInteger", "MatMulInteger"], 20_000_000), (["MatMulInteger"], 26_000_000)):
        raised = False
        try:
            validate_ear_export_ops(bad_ops, size_bytes=bad_sz)
        except ValueError:
            raised = True
        assert raised
