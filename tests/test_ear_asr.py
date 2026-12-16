"""Tests for Shobdo Ear (FC22 cache-aware streaming Bangla+Banglish ASR): golden mel Py<->JS parity, FIR resampler, streaming cache contract, LOC budget, and zero-ConvInteger gate."""
from __future__ import annotations

import ast
import json
import math
import struct
import subprocess

from tests._helpers import REPO_ROOT


def test_ear_mel_py_js_golden_tensor_parity():
    from shobdo_ear.frontend import extract_log_mel, resample_fir
    fj, fb = REPO_ROOT / "tests" / "fixtures" / "ear_mel_golden.json", REPO_ROOT / "tests" / "fixtures" / "ear_mel_golden.bin"
    assert fj.is_file() and fb.is_file()
    meta = json.loads(fj.read_text(encoding="utf-8"))
    pcm_48k = [0.4 * math.sin(2 * math.pi * (220.0 + 600.0 * t / 9600) * t / 48000.0) for t in range(9600)]
    assert abs(len(resample_fir(pcm_48k, src_sr=48000, dst_sr=16000)) - 3200) <= 4
    pcm = [0.35 * math.sin(2 * math.pi * (180.0 + 1400.0 * (i / 5120.0)) * (i / 16000.0)) + 0.20 * math.sin(2 * math.pi * 850.0 * (i / 16000.0)) for i in range(5120)]
    mel_py, _ = extract_log_mel(pcm)
    assert len(mel_py) == meta["frames"] and len(mel_py[0]) == 80
    golden = struct.unpack(f"<{meta['frames'] * 80}f", fb.read_bytes())
    assert max(abs(a - b) for a, b in zip([v for row in mel_py for v in row], golden)) <= 1e-4
    js = f"""import fs from 'node:fs'; import {{ extractLogMel, resampleFir }} from './web/src/ear_frontend.js';
const rsPy = {json.dumps(resample_fir(pcm_48k[:960], 48000, 16000))}, rsJs = Array.from(resampleFir(new Float32Array({json.dumps(pcm_48k[:960])}), 48000, 16000));
if (rsJs.length !== rsPy.length || rsPy.some((v, i) => Math.abs(rsJs[i] - v) > 1e-4)) process.exit(1);
const pcm = new Float32Array(5120);
for (let i = 0; i < 5120; i++) pcm[i] = 0.35 * Math.sin(2 * Math.PI * (180.0 + 1400.0 * (i / 5120.0)) * (i / 16000.0)) + 0.20 * Math.sin(2 * Math.PI * 850.0 * (i / 16000.0));
const {{ mel, frames }} = extractLogMel(pcm), buf = fs.readFileSync('./tests/fixtures/ear_mel_golden.bin'), g = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
if (frames !== {meta['frames']} || mel.length !== g.length) process.exit(1);
for (let i = 0; i < g.length; i++) if (Math.abs(mel[i] - g[i]) > 1e-4) process.exit(1);"""
    assert subprocess.run(["node", "--input-type=module", "-e", js], cwd=str(REPO_ROOT), capture_output=True, text=True).returncode == 0


def test_ear_streaming_cache_contract_vad_and_routing():
    from shobdo_ear import EarConfig, route_to_sense_mode
    from shobdo_ear.frontend import ctc_greedy_decode
    from shobdo_ear.vad import EnergyZCRGate, StreamingVADState
    cfg = EarConfig()
    assert (cfg.d_model, cfg.num_layers, cfg.num_heads, cfg.vocab_size) == (256, 14, 4, 1025)
    assert cfg.cache_shapes() == {"cache_k": (14, 1, 4, 64, 64), "cache_v": (14, 1, 4, 64, 64), "cache_conv": (14, 1, 256, 8),
                                  "cache_len": (1,), "cache_s1": (1, 1, 2, 80), "cache_s2": (1, 128, 2, 40), "cache_s3": (1, 128, 2, 20)}
    assert cfg.cache_ram_bytes() < 2_100_000
    assert ctc_greedy_decode([0, 1, 1, 0, 2, 2, 0, 3], ["<blank>", "\u2581বা", "ড\u09bcি", "\u2581যাব"]) == "বা\u09dcি যাব"
    assert (route_to_sense_mode("আমি আজ সকালে বাড়ি যাব"), route_to_sense_mode("kal amar office e meeting ache"), route_to_sense_mode("আমার office-এ আজকে meeting আছে")) == ("<fix>", "<bn>", "<mix>")
    gate = EnergyZCRGate(rms_threshold=0.02)
    assert not gate.is_speech([0.0] * 320) and gate.is_speech([0.2 * math.sin(2 * math.pi * 400 * i / 16000) for i in range(320)])
    vad = StreamingVADState(frame_ms=20, preroll_ms=240, silence_commit_ms=700)
    for _ in range(10):
        vad.step([0.15] * 320, prob=0.9)
    assert vad.in_speech is True and any(vad.step([0.0] * 320, prob=0.05) == "commit" for _ in range(40))


def test_ear_loc_budget_and_zero_convinteger():
    from shobdo_ear.export import validate_ear_export_ops
    py_files = sorted((REPO_ROOT / "shobdo_ear").glob("*.py"))
    js_files = [REPO_ROOT / "web" / "src" / "ear_frontend.js", REPO_ROOT / "web" / "src" / "onnx_ear.js"]
    assert len(py_files) >= 8 and sum(len(p.read_text(encoding="utf-8").splitlines()) for p in py_files) <= 1500
    assert sum(len(p.read_text(encoding="utf-8").splitlines()) for p in js_files) <= 500
    for p in py_files:
        ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
    assert validate_ear_export_ops(["MatMulInteger", "Conv", "Add", "Softmax"], size_bytes=23_800_000)["ok"] is True
    for bad_ops, bad_sz in ((["ConvInteger", "MatMulInteger"], 20_000_000), (["MatMulInteger"], 26_000_000)):
        try:
            validate_ear_export_ops(bad_ops, size_bytes=bad_sz)
            assert False
        except ValueError:
            pass
