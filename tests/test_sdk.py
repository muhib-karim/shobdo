"""Tests for the unified Shobdo Python SDK, CLI, WAV writer, and Lite config."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

from shobdo import Phonology, __version__, write_pcm16_wav
from shobdo_voice.config import Config
from tests._helpers import REPO_ROOT


def test_sdk_phonology_and_version():
    assert __version__.startswith("2.0")
    assert len(Phonology.trace("বিজ্ঞান ও স্বাধীন দেশের মানুষ।")["words"]) >= 4
    assert "o" in Phonology.phonemize("অতি সুন্দর নদী").symbols


def test_voice_lite_config_roundtrip():
    assert Config().acoustic_attention is True
    cfg_lite = Config(acoustic_attention=False)
    d = cfg_lite.to_dict()
    assert d["acoustic_attention"] is False and Config.from_dict(d).acoustic_attention is False


def test_write_pcm16_wav_header():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "tone.wav"
        write_pcm16_wav(out, [0.0, 0.5, -0.5, 1.0, -1.0] * 100, sample_rate=24000)
        with wave.open(str(out), "rb") as wf:
            assert (wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()) == (1, 2, 24000, 500)


def test_cli_phonology_and_quickstart_example():
    res = subprocess.run([sys.executable, "-c", "from shobdo.cli import main_phonology; main_phonology(['--json', 'বাড়ি আর বারি'])"], cwd=REPO_ROOT, capture_output=True, text=True)
    assert res.returncode == 0 and len(json.loads(res.stdout)["words"]) == 3
    ex = subprocess.run([sys.executable, str(REPO_ROOT / "examples" / "quickstart_phonology.py")], cwd=REPO_ROOT, env={"PYTHONPATH": str(REPO_ROOT)}, capture_output=True, text=True)
    assert ex.returncode == 0 and "Tokens:" in ex.stdout


def test_sense_onnx_stub_mix_isolation_masking_and_beam4():
    js_test = r"""import { ShobdoSenseEngine } from './web/src/onnx_sense.js';
const pieces = ['<pad>', '</s>', '<unk>', '[Sylhet]', '\u2581office', '\u2581অফিস', '\u2581good', '\u2581bad'], V = pieces.length;
globalThis.window = { ort: { Tensor: class Tensor { constructor(t, d, dims) { this.type = t; this.data = d; this.dims = dims; } } } };
const mkEngine = (scenario) => {
  const e = new ShobdoSenseEngine('./models');
  e.meta = { config: { max_src_len: 64, max_tgt_len: 16, dec_layers: 1, dec_n_heads: 2, dec_d_kv: 4, pad_id: 0, bos_id: 0, eos_id: 1 },
             frontend: { symbols: ['<pad>', '<bos>', '<eos>', '<unk>', '<bn>', '<mix>', '<dialect>', '<fix>', ...' abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'] } };
  e.tok = { pieces };
  e.encSession = { async run(f) { const s = f.src_ids.dims[1], z = new window.ort.Tensor('float32', new Float32Array(2 * s * 4), [1, 2, s, 4]); return { cross_k_0: z, cross_v_0: z }; } };
  e.decSession = { async run(f) {
    const b = f.token_id.dims[0], step = Number(f.step_pos.data[0]), data = new Float32Array(b * V).fill(-10);
    for (let bi = 0; bi < b; bi++) {
      const off = bi * V, tok = Number(f.token_id.data[bi]);
      if (scenario === 'mix_and_mask') { if (step === 0) { data[off] = 50; data[off + 1] = 40; data[off + 5] = 2; data[off + 4] = 1; } else { data[off + 1] = 10; } }
      else { if (step === 0) { data[off + 7] = 10; data[off + 6] = 9.7; } else if (step === 1 && tok === 7) { data.fill(0, off, off + V); data[off + 3] = 0.2; } else { data[off + 1] = 10; } }
    }
    const p = f.past_k_0.dims[2], pres = new window.ort.Tensor('float32', new Float32Array(b * 2 * (p + 1) * 4), [b, 2, p + 1, 4]);
    return { logits: new window.ort.Tensor('float32', data, [b, V]), present_k_0: pres, present_v_0: pres };
  } };
  return e;
};
const rBn = (await mkEngine('mix_and_mask').run('office', '<bn>')).output, rMix = (await mkEngine('mix_and_mask').run('office', '<mix>')).output;
const rG = (await mkEngine('beam4').run('test', '<bn>', { beamSize: 1 })).output, rB = (await mkEngine('beam4').run('test', '<bn>', { beamSize: 4 })).output;
if (rBn !== 'অফিস' || rMix !== 'office' || rG !== 'bad[Sylhet]' || rB !== 'good') process.exit(1);"""
    res = subprocess.run(["node", "--input-type=module", "-e", js_test], cwd=REPO_ROOT, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr + res.stdout
    if importlib.util.find_spec("numpy") is None:
        return
    import numpy as np
    from shobdo import SenseONNX
    pieces = ["<pad>", "</s>", "<unk>", "[Sylhet]", "\u2581office", "\u2581অফিস", "\u2581good", "\u2581bad"]
    V = len(pieces)

    class _FakeEnc:
        def run(self, _out, feed):
            return [np.zeros((1, 2, feed["src_ids"].shape[1], 4), dtype=np.float32) for _ in range(2)]

    class _FakeDec:
        def __init__(self, scenario: str):
            self.scenario = scenario

        def run(self, _out, feed):
            tok, step, b = feed["token_id"], int(feed["step_pos"][0]), feed["token_id"].shape[0]
            logits = np.full((b, V), -10.0, dtype=np.float32)
            if self.scenario == "mix_and_mask":
                if step == 0:
                    logits[:, 0], logits[:, 1], logits[:, 5], logits[:, 4] = 50.0, 40.0, 2.0, 1.0
                else:
                    logits[:, 1] = 10.0
            elif step == 0:
                logits[:, 7], logits[:, 6] = 10.0, 9.7
            elif step == 1:
                for bi in range(b):
                    if int(tok[bi, 0]) == 7:
                        logits[bi, :], logits[bi, 3] = 0.0, 0.2
                    else:
                        logits[bi, 1] = 10.0
            else:
                logits[:, 1] = 10.0
            pres = np.zeros((b, 2, feed["past_k_0"].shape[2] + 1, 4), dtype=np.float32)
            return [logits, pres, pres]

    def _mk(sc: str) -> SenseONNX:
        s = SenseONNX.__new__(SenseONNX)
        s.meta = {"config": {"max_src_len": 64, "max_tgt_len": 16, "dec_layers": 1, "dec_n_heads": 2, "dec_d_kv": 4, "pad_id": 0, "bos_id": 0, "eos_id": 1}}
        s.tok, s.enc, s.dec = {"pieces": pieces}, _FakeEnc(), _FakeDec(sc)
        return s

    assert _mk("mix_and_mask").run("office", mode="<bn>") == "অফিস" and _mk("mix_and_mask").run("office", mode="<mix>") == "office"
    assert _mk("beam4").run("test", mode="<bn>", beam_size=1) == "bad[Sylhet]" and _mk("beam4").run("test", mode="<bn>", beam_size=4) == "good"
