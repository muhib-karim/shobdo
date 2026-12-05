"""Tests for the unified Shobdo Python SDK, CLI, WAV writer, and Lite config."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

from shobdo import Phonology, __version__, write_pcm16_wav
from shobdo_voice.config import Config

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_sdk_phonology_and_version():
    assert __version__.startswith("0.2")
    tr = Phonology.trace("বিজ্ঞান ও স্বাধীন দেশের মানুষ।")
    assert len(tr["words"]) >= 4
    ph = Phonology.phonemize("অতি সুন্দর নদী")
    assert "o" in ph.symbols


def test_voice_lite_config_roundtrip():
    cfg_full = Config()
    assert cfg_full.acoustic_attention is True
    cfg_lite = Config(acoustic_attention=False)
    d = cfg_lite.to_dict()
    assert d["acoustic_attention"] is False
    restored = Config.from_dict(d)
    assert restored.acoustic_attention is False


def test_write_pcm16_wav_header():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "tone.wav"
        write_pcm16_wav(out, [0.0, 0.5, -0.5, 1.0, -1.0] * 100, sample_rate=24000)
        with wave.open(str(out), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == 24000
            assert wf.getnframes() == 500


def test_cli_phonology_and_quickstart_example():
    res = subprocess.run(
        [sys.executable, "-c", "from shobdo.cli import main_phonology; main_phonology(['--json', 'বাড়ি আর বারি'])"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    parsed = json.loads(res.stdout)
    assert len(parsed["words"]) == 3

    ex = subprocess.run(
        [sys.executable, str(REPO_ROOT / "examples" / "quickstart_phonology.py")],
        cwd=REPO_ROOT,
        env={"PYTHONPATH": str(REPO_ROOT)},
        capture_output=True,
        text=True,
    )
    assert ex.returncode == 0, ex.stderr
    assert "Tokens:" in ex.stdout
