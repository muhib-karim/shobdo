"""Tests for Shobdo Voice v2.0: Schema v2 config, SpeakerBalancedBucketSampler, SSML-Lite Py<->JS parity, streaming crossfade, Safe-INT8 gate, and optional PyTorch checks."""
from __future__ import annotations

import ast
import json
import math
import subprocess

from tests._helpers import REPO_ROOT


def test_voice_v2_config_schema_and_fingerprint():
    from shobdo_voice.config import Config
    c1 = Config()
    assert c1.schema_version == 1 and c1.vocab_size == 46 and c1.acoustic_config["pitch_reference_hz"] == 200
    c2 = Config(schema_version=2, vocab_size=67, speakers=("bd_female_01", "bd_male_01", "in_female_01", "in_male_01"),
                locales=("bn-BD", "bn-IN", "en-US"), speaker_locales=(0, 0, 1, 1), speaker_f0_hz=(215.0, 125.0, 210.0, 120.0),
                speaker_film_dim=64, num_languages=2, pro_mode="sf_plus")
    assert c2.vocab_size == 67 and c2.speaker_film_dim == 64 and Config.from_dict(c2.to_dict()) == c2
    try:
        Config(schema_version=2, vocab_size=50)
        assert False
    except ValueError:
        pass


def test_speaker_balanced_bucket_sampler_quotas():
    from shobdo_voice.sampler import SpeakerBalancedBucketSampler
    lengths, speakers = [80] * 300 + [240] * 100, [0] * 300 + [1] * 100
    sampler = SpeakerBalancedBucketSampler(lengths=lengths, speakers=speakers, frame_budget=4800, max_batch=24, seed=42)
    spk = {0: 0, 1: 0}
    for _ in range(120):
        for idx in sampler.next():
            spk[speakers[idx]] += lengths[idx]
    assert abs(spk[0] / (spk[0] + spk[1]) - 0.5) <= 0.03
    s2 = SpeakerBalancedBucketSampler(lengths=[100] * 300, speakers=["in_female"] * 120 + ["in_male"] * 80 + ["bd_female"] * 60 + ["bd_male"] * 40, frame_budget=3200, max_batch=16, seed=7)
    b1, st = s2.next(), s2.state()
    s3 = SpeakerBalancedBucketSampler(lengths=[100] * 300, speakers=["in_female"] * 120 + ["in_male"] * 80 + ["bd_female"] * 60 + ["bd_male"] * 40, frame_budget=3200, max_batch=16, seed=99)
    s3.load_state(st)
    assert s2.next() == s3.next() and len(b1) >= 1


def test_ssml_lite_python_and_js_parity():
    from shobdo_voice.ssml import parse_ssml
    cases = ["<emphasis>বাড়ি</emphasis><break time='200ms'/> এবং বারি।",
             "<prosody rate='1.15' pitch='+2st'>আজকের খবর</prosody><break time='0.5s'/><lang xml:lang='en'>AI meeting</lang>",
             "নরমাল টেক্সট <phoneme ph='a f S o s'>আফশোস</phoneme>।"]
    py_out = {c: [seg.to_dict() for seg in parse_ssml(c)] for c in cases}
    assert py_out[cases[0]][0]["emphasis"] is True and py_out[cases[0]][1]["break_ms"] == 200
    assert py_out[cases[1]][0]["rate"] == 1.15 and py_out[cases[1]][0]["pitch_st"] == 2.0 and py_out[cases[1]][1]["break_ms"] == 500 and py_out[cases[1]][2]["lang"] == "en"
    assert py_out[cases[2]][1]["phonemes"] == ["a", "f", "S", "o", "s"]
    js = f"""import {{ parseSSML }} from './web/src/ssml.js';
for (const [src, exp] of Object.entries({json.dumps(py_out, ensure_ascii=False)})) {{
  if (JSON.stringify(parseSSML(src)) !== JSON.stringify(exp)) process.exit(1);
}}"""
    res = subprocess.run(["node", "--input-type=module", "-e", js], cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_streaming_crossfade_and_lookahead_trim():
    from shobdo_voice.stream import crossfade_chunks, plan_streaming_chunks, trim_lookahead_samples
    chunks = plan_streaming_chunks("আমি বাংলায় গান গাই। বাংলাদেশ সুন্দর দেশ। বিজ্ঞান ও প্রযুক্তি এগিয়ে চলেছে।", max_tokens=60, lookahead_words=2)
    assert len(chunks) >= 2 and chunks[0].lookahead_tokens >= 0
    stitched = crossfade_chunks([[0.5] * 2000, [0.5] * 2000], sample_rate=24000, crossfade_ms=16.0)
    assert len(stitched) == 3616 and all(math.isclose(x, 0.5, abs_tol=1e-5) for x in stitched[1500:2200])
    assert len(trim_lookahead_samples([0.1] * 2560, durations=[3, 4, 3], lookahead_tokens=1, hop=256)) == 7 * 256


def test_safe_int8_dsp_node_filter_and_parity_gate():
    from shobdo_voice.quantize import find_dsp_nodes, verify_int8_parity
    nodes = ["/encoder/blocks.0/qkv/MatMul", "/acoustic_stack/blocks.2/expand/MatMul", "/vocoder/stft_conv/Conv",
             "/vocoder/istft_conv_transpose/ConvTranspose", "/vocoder/cepstrum_matmul/MatMul", "/vocoder/dirichlet_pulse/Sin", "/vocoder/treble_conv/Conv"]
    dsp = find_dsp_nodes(nodes)
    assert all(n not in dsp for n in nodes[:2]) and all(n in dsp for n in nodes[2:])
    assert verify_int8_parity(size_bytes=9_800_000, delta_per_pct=0.08)["ok"] is True
    for bad_kw in ({"size_bytes": 11_200_000, "delta_per_pct": 0.05}, {"size_bytes": 9_400_000, "delta_per_pct": 0.25}):
        try:
            verify_int8_parity(**bad_kw)
            assert False
        except ValueError:
            pass


def test_voice_v2_modules_syntax_and_contracts():
    for rel in ("shobdo_voice/config.py", "shobdo_voice/model.py", "shobdo_voice/losses.py", "shobdo_voice/pro_flow.py", "shobdo_voice/transplant.py",
                "shobdo_voice/export.py", "shobdo_voice/stream.py", "shobdo_voice/ssml.py", "shobdo_voice/sampler.py", "shobdo_voice/quantize.py"):
        ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"), filename=rel)
    for rel, sym in (("transplant.py", "transplant_v2"), ("losses.py", "NasalBandLoss"), ("pro_flow.py", "MatchaLiteVocos"), ("model.py", "ExcitationResNet")):
        assert sym in (REPO_ROOT / "shobdo_voice" / rel).read_text(encoding="utf-8")
