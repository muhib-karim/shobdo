"""Tests for Shobdo v1.0 Python SDK: zero-dep core, fail-closed ModelHub, EarONNX/ReadONNX/ShobdoPipeline, and unified CLI."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_zero_dep_core_imports_and_version_v1():
    import shobdo
    from shobdo import EarONNX, ModelHub, Phonology, ReadONNX, SenseONNX, ShobdoPipeline, VoiceONNX

    assert shobdo.__version__ == "1.0.0"
    assert shobdo.__model_schema_version__ == "2"
    assert all(cls is not None for cls in (ModelHub, Phonology, VoiceONNX, SenseONNX, EarONNX, ReadONNX, ShobdoPipeline))

    pyproj = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "dependencies = []" in pyproj, "Core shobdo package must have dependencies = []"
    for extra in ("[project.optional-dependencies]", "onnx =", "ocr =", "serve =", "all =", "train ="):
        assert extra in pyproj, f"pyproject.toml missing {extra}"
    assert 'shobdo = "shobdo.cli:main"' in pyproj


def test_model_hub_fail_closed_allowlist_and_sha256_atomic_cleanup():
    from shobdo.hub import ModelHub

    payload = b"clean-room-onnx-payload-bytes"
    good_sha = hashlib.sha256(payload).hexdigest()

    with tempfile.TemporaryDirectory() as tmp:
        cache_dir = Path(tmp) / "cache"
        reg = {
            "schema_version": 2,
            "families": {
                "voice": {
                    "default": {
                        "file": "shobdo-voice.onnx",
                        "sha256": good_sha,
                        "mirrors": [
                            "https://huggingface.co/muhib-karim/shobdo/resolve/main/shobdo-voice.onnx",
                            "https://github.com/muhib-karim/shobdo/releases/download/v1.0.0/shobdo-voice.onnx",
                        ],
                    },
                    "evil": {
                        "file": "evil.onnx",
                        "sha256": good_sha,
                        "mirrors": ["https://evil.example.com/evil.onnx"],
                    },
                }
            },
        }
        reg_p = Path(tmp) / "registry.json"
        reg_p.write_text(json.dumps(reg), encoding="utf-8")

        # 1. Reject non-allowlisted domain loudly
        hub_evil = ModelHub(cache_dir=cache_dir, registry_path=reg_p, downloader=lambda url: payload)
        rejected = False
        try:
            hub_evil.ensure("voice", "evil")
        except ValueError as exc:
            rejected = "allowlist" in str(exc).lower()
        assert rejected, "ModelHub must reject non-allowlisted mirror host"

        # 2. Tampered download fails closed and leaves zero .part files behind
        hub_tamper = ModelHub(cache_dir=cache_dir, registry_path=reg_p, downloader=lambda url: b"TAMPERED")
        tamper_caught = False
        try:
            hub_tamper.ensure("voice", "default")
        except ValueError as exc:
            tamper_caught = "sha-256" in str(exc).lower() or "sha256" in str(exc).lower()
        assert tamper_caught
        assert not list(cache_dir.rglob("*.part*")), "Tampered .part file must be deleted atomically"

        # 3. Clean download succeeds with failover from mirror 1 to mirror 2 and caches verified file
        calls = []

        def _failover(url: str) -> bytes:
            calls.append(url)
            if "huggingface.co" in url:
                raise RuntimeError("HF 503 transient")
            return payload

        hub_ok = ModelHub(cache_dir=cache_dir, registry_path=reg_p, downloader=_failover)
        out_path = hub_ok.ensure("voice", "default")
        assert out_path.is_file() and out_path.read_bytes() == payload and len(calls) == 2

        # Second call serves verified local cache with zero extra downloads
        out_path2 = hub_ok.ensure("voice", "default", verify_cached=True)
        assert out_path2 == out_path and len(calls) == 2


def test_shobdo_pipeline_chaining_with_stubs():
    from shobdo.pipeline import ShobdoPipeline

    class _StubVoice:
        def speak(self, text, **kw): return [0.0, 0.1, -0.1, 0.0], 24000

    class _StubSense:
        def run(self, text, mode="<fix>", **kw): return f"{text} [fixed:{mode}]"

    class _StubEar:
        def transcribe(self, pcm, sample_rate=16000): return "আমার office-এ meeting আছে"

    class _StubRead:
        def read_image(self, image_bytes): return [{"text": "বিজ্ঞান", "conf": 0.85}]

    pipe = ShobdoPipeline(voice=_StubVoice(), sense=_StubSense(), ear=_StubEar(), read=_StubRead())
    s2s = pipe.speech_to_speech([0.0] * 320, sample_rate=16000)
    assert "[fixed:<mix>]" in s2s["sense_text"] and s2s["sample_rate"] == 24000
    i2s = pipe.image_to_speech(b"fake-img")
    assert "[fixed:<fix>]" in i2s["text"] and i2s["sample_rate"] == 24000
