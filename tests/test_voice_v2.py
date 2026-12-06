"""Tests for Shobdo Voice v2.0: Schema v2 config, SpeakerBalancedBucketSampler, SSML-Lite Py<->JS parity, streaming crossfade, Safe-INT8 gate, and optional PyTorch checks."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_voice_v2_config_schema_and_fingerprint():
    from shobdo_voice.config import Config

    # v1 remains 100% backward compatible
    c1 = Config()
    assert c1.schema_version == 1 and c1.vocab_size == 46
    assert c1.acoustic_config["pitch_reference_hz"] == 200

    # v2 accepts unified 67-symbol bilingual inventory + locales + FiLM
    c2 = Config(
        schema_version=2,
        vocab_size=67,
        speakers=("bd_female_01", "bd_male_01", "in_female_01", "in_male_01"),
        locales=("bn-BD", "bn-IN", "en-US"),
        speaker_locales=(0, 0, 1, 1),
        speaker_f0_hz=(215.0, 125.0, 210.0, 120.0),
        speaker_film_dim=64,
        num_languages=2,
        pro_mode="sf_plus",
    )
    assert c2.vocab_size == 67 and c2.speaker_film_dim == 64
    c2_rt = Config.from_dict(c2.to_dict())
    assert c2_rt == c2

    # Invalid vocab size for schema=2 raises ValueError
    raised = False
    try:
        Config(schema_version=2, vocab_size=50)
    except ValueError:
        raised = True
    assert raised


def test_speaker_balanced_bucket_sampler_quotas():
    from shobdo_voice.sampler import SpeakerBalancedBucketSampler

    # Deliberately skewed dataset: 300 female short clips vs 100 male long clips
    lengths = [80] * 300 + [240] * 100
    speakers = [0] * 300 + [1] * 100
    sampler = SpeakerBalancedBucketSampler(lengths=lengths, speakers=speakers, frame_budget=4800, max_batch=24, seed=42)

    spk_frames = {0: 0, 1: 0}
    for _ in range(120):
        batch = sampler.next()
        for idx in batch:
            spk_frames[speakers[idx]] += lengths[idx]
    tot = spk_frames[0] + spk_frames[1]
    share_0 = spk_frames[0] / tot
    assert abs(share_0 - 0.5) <= 0.03, f"Speaker frame quota imbalanced: female_share={share_0:.4f}"

    # Verify string speaker names (e.g., 4-speaker multi-locale bn-IN + bn-BD) + state round-trip
    str_speakers = ["in_female"] * 120 + ["in_male"] * 80 + ["bd_female"] * 60 + ["bd_male"] * 40
    str_lengths = [100] * 300
    s2 = SpeakerBalancedBucketSampler(lengths=str_lengths, speakers=str_speakers, frame_budget=3200, max_batch=16, seed=7)
    b1 = s2.next()
    st = s2.state()
    s3 = SpeakerBalancedBucketSampler(lengths=str_lengths, speakers=str_speakers, frame_budget=3200, max_batch=16, seed=99)
    s3.load_state(st)
    assert s2.next() == s3.next() and len(b1) >= 1


def test_ssml_lite_python_and_js_parity():
    from shobdo_voice.ssml import parse_ssml

    cases = [
        "<emphasis>বাড়ি</emphasis><break time='200ms'/> এবং বারি।",
        "<prosody rate='1.15' pitch='+2st'>আজকের খবর</prosody><break time='0.5s'/><lang xml:lang='en'>AI meeting</lang>",
        "নরমাল টেক্সট <phoneme ph='a f S o s'>আফশোস</phoneme>।",
    ]
    py_out = {c: [seg.to_dict() for seg in parse_ssml(c)] for c in cases}
    assert py_out[cases[0]][0]["emphasis"] is True
    assert py_out[cases[0]][1]["break_ms"] == 200
    assert py_out[cases[1]][0]["rate"] == 1.15 and py_out[cases[1]][0]["pitch_st"] == 2.0
    assert py_out[cases[1]][1]["break_ms"] == 500
    assert py_out[cases[1]][2]["lang"] == "en"
    assert py_out[cases[2]][1]["phonemes"] == ["a", "f", "S", "o", "s"]

    js = f"""
import {{ parseSSML }} from './web/src/ssml.js';
const pyOut = {json.dumps(py_out, ensure_ascii=False)};
for (const [src, exp] of Object.entries(pyOut)) {{
  const got = parseSSML(src);
  if (JSON.stringify(got) !== JSON.stringify(exp)) {{
    console.error('SSML MISMATCH:', src, 'EXP:', exp, 'GOT:', got); process.exit(1);
  }}
}}
console.log('SSML PARITY OK');
"""
    res = subprocess.run(["node", "--input-type=module", "-e", js], cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert res.returncode == 0, f"SSML JS parity failed:\n{res.stdout}\n{res.stderr}"


def test_streaming_crossfade_and_lookahead_trim():
    from shobdo_voice.stream import crossfade_chunks, plan_streaming_chunks, trim_lookahead_samples

    chunks = plan_streaming_chunks("আমি বাংলায় গান গাই। বাংলাদেশ সুন্দর দেশ। বিজ্ঞান ও প্রযুক্তি এগিয়ে চলেছে।", max_tokens=60, lookahead_words=2)
    assert len(chunks) >= 2
    assert chunks[0].lookahead_tokens >= 0

    # Verify 16 ms (384-sample @ 24kHz) raised-cosine crossfade preserves amplitude continuity
    c1 = [0.5] * 2000
    c2 = [0.5] * 2000
    stitched = crossfade_chunks([c1, c2], sample_rate=24000, crossfade_ms=16.0)
    assert len(stitched) == 2000 + 2000 - 384
    assert all(math.isclose(x, 0.5, abs_tol=1e-5) for x in stitched[1500:2200])

    trimmed = trim_lookahead_samples([0.1] * 2560, durations=[3, 4, 3], lookahead_tokens=1, hop=256)
    assert len(trimmed) == (3 + 4) * 256


def test_safe_int8_dsp_node_filter_and_parity_gate():
    from shobdo_voice.quantize import find_dsp_nodes, verify_int8_parity

    node_names = [
        "/encoder/blocks.0/qkv/MatMul",
        "/acoustic_stack/blocks.2/expand/MatMul",
        "/vocoder/stft_conv/Conv",
        "/vocoder/istft_conv_transpose/ConvTranspose",
        "/vocoder/cepstrum_matmul/MatMul",
        "/vocoder/dirichlet_pulse/Sin",
        "/vocoder/treble_conv/Conv",
    ]
    dsp = find_dsp_nodes(node_names)
    assert "/encoder/blocks.0/qkv/MatMul" not in dsp
    assert "/acoustic_stack/blocks.2/expand/MatMul" not in dsp
    for must_keep_fp32 in node_names[2:]:
        assert must_keep_fp32 in dsp, f"DSP node {must_keep_fp32} must stay FP32"

    assert verify_int8_parity(size_bytes=9_800_000, delta_per_pct=0.08)["ok"] is True
    for bad_kw in ({"size_bytes": 11_200_000, "delta_per_pct": 0.05}, {"size_bytes": 9_400_000, "delta_per_pct": 0.25}):
        raised = False
        try:
            verify_int8_parity(**bad_kw)
        except ValueError:
            raised = True
        assert raised, f"verify_int8_parity must reject {bad_kw}"


def test_voice_v2_modules_syntax_and_contracts():
    import ast

    for rel in (
        "shobdo_voice/config.py",
        "shobdo_voice/model.py",
        "shobdo_voice/losses.py",
        "shobdo_voice/pro_flow.py",
        "shobdo_voice/transplant.py",
        "shobdo_voice/export.py",
        "shobdo_voice/stream.py",
        "shobdo_voice/ssml.py",
        "shobdo_voice/sampler.py",
        "shobdo_voice/quantize.py",
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        ast.parse(src, filename=rel)

    assert "transplant_v2" in (REPO_ROOT / "shobdo_voice" / "transplant.py").read_text(encoding="utf-8")
    assert "NasalBandLoss" in (REPO_ROOT / "shobdo_voice" / "losses.py").read_text(encoding="utf-8")
    assert "MatchaLiteVocos" in (REPO_ROOT / "shobdo_voice" / "pro_flow.py").read_text(encoding="utf-8")
    assert "ExcitationResNet" in (REPO_ROOT / "shobdo_voice" / "model.py").read_text(encoding="utf-8")
