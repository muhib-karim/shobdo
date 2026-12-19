"""Unit tests for Shobdo v3 pure-Python Bangla dictation postprocessing and offline pipeline."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import types
import unicodedata
import unittest
from unittest import mock
import wave

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests._helpers import (
    EM_DASH,
    assert_all_numbers_finite,
    assert_pure_stdlib,
    strict_json_loads,
    write_wav,
)

POSTPROCESS_PATH = REPO_ROOT / "shobdo_v3" / "postprocess.py"
DICTATION_PATH = REPO_ROOT / "shobdo_v3" / "dictation.py"
TEST_PATH = REPO_ROOT / "tests" / "test_shobdo_v3_dictation.py"


def _sine_pcm16_bytes(duration_s: float, sample_rate: int = 16000, *, freq_hz: float = 220.0, amp: int = 3500) -> bytes:
    n_samples = int(round(duration_s * sample_rate))
    samples = [
        max(-32768, min(32767, int(round(amp * math.sin(2.0 * math.pi * freq_hz * i / float(sample_rate))))))
        for i in range(n_samples)
    ]
    return struct.pack(f"<{len(samples)}h", *samples)


def _silence_pcm16_bytes(duration_s: float, sample_rate: int = 16000) -> bytes:
    return b"\x00\x00" * int(round(duration_s * sample_rate))


def _write_pcm16_wav(path: Path, pcm_bytes: bytes, *, sample_rate: int = 16000, channels: int = 1) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return path


class TestDictationHygieneAndImports(unittest.TestCase):
    def test_pure_stdlib_and_zero_top_level_heavy_imports(self) -> None:
        assert_pure_stdlib(self, POSTPROCESS_PATH, top_level_only=False)
        assert_pure_stdlib(self, DICTATION_PATH, top_level_only=True)

        probe = (
            "import sys, shobdo_v3.postprocess, shobdo_v3.dictation\n"
            "heavy = sorted({'numpy', 'torch', 'faster_whisper', 'ctranslate2', 'transformers', "
            "'peft', 'huggingface_hub', 'scipy', 'soundfile', 'librosa', 'onnxruntime'} & set(sys.modules))\n"
            "assert not heavy, f'Unexpected heavy imports: {heavy}'\n"
            "print('DICTATION_CLEAN_IMPORTS')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual((proc.returncode, proc.stdout.strip()), (0, "DICTATION_CLEAN_IMPORTS"), proc.stderr)

    def test_zero_em_dashes_in_dictation_files(self) -> None:
        for file_path in (POSTPROCESS_PATH, DICTATION_PATH, TEST_PATH):
            text = file_path.read_text(encoding="utf-8")
            self.assertNotIn(EM_DASH, text, f"Unicode em-dash found in {file_path}")


class TestBanglaPostprocess(unittest.TestCase):
    def test_normalize_bangla_dictation_nfc_and_whitespace(self) -> None:
        from shobdo_v3.postprocess import normalize_bangla_dictation

        nfd_text = unicodedata.normalize("NFD", "আমি   বাংলায়\t\tকথা   বলি।\r\n\r\n  বড়   বাড়ি  ")
        out = normalize_bangla_dictation(nfd_text)
        self.assertEqual(out, unicodedata.normalize("NFC", "আমি বাংলায় কথা বলি।\nবড় বাড়ি"))
        self.assertTrue(unicodedata.is_normalized("NFC", out))
        self.assertEqual(normalize_bangla_dictation("   \t\n  "), "")
        self.assertEqual(
            normalize_bangla_dictation("মা\u09c7দী\nড\u09bcাকা\tর\u200d\u09cdযাব\u200b"),
            "মোদী\nড়াকা র\u200d\u09cdযাব",
        )

    def test_apply_spoken_punctuation_commands_and_word_boundaries(self) -> None:
        from shobdo_v3.postprocess import apply_spoken_punctuation

        self.assertEqual(apply_spoken_punctuation("সব ঠিক আছে দাঁড়ি"), "সব ঠিক আছে।")
        nfd_dadi = "সব ঠিক আছে দ\u09beড\u09bcি"
        self.assertEqual(apply_spoken_punctuation(nfd_dadi), "সব ঠিক আছে।")
        self.assertEqual(apply_spoken_punctuation("কাজ শেষ পূর্ণচ্ছেদ"), "কাজ শেষ।")
        self.assertEqual(apply_spoken_punctuation("তুমি কেমন আছো প্রশ্নবোধক"), "তুমি কেমন আছো?")
        self.assertEqual(apply_spoken_punctuation("কী দারুণ খবর বিস্ময়সূচক"), "কী দারুণ খবর!")
        self.assertEqual(
            apply_spoken_punctuation("ঢাকা কমা চট্টগ্রাম এবং সিলেট দাঁড়ি"),
            "ঢাকা, চট্টগ্রাম এবং সিলেট।",
        )
        self.assertEqual(
            apply_spoken_punctuation("প্রথম লাইন দাঁড়ি নতুন লাইন দ্বিতীয় লাইন পূর্ণচ্ছেদ"),
            "প্রথম লাইন।\nদ্বিতীয় লাইন।",
        )

        # Standalone boundary checks: never corrupt real Bangla words containing command substrings.
        protected = "আমি দাঁড়িয়ে আছি এবং দাম কমাও না, একমাথা রকমারি প্রশ্নবোধকভাবে নতুন লাইনের কথা বলছি।"
        self.assertEqual(apply_spoken_punctuation(protected), unicodedata.normalize("NFC", protected))

        # Digit grouping comma must stay intact while spacing around punctuation is cleaned.
        self.assertEqual(
            apply_spoken_punctuation("মোট দাম ১,০০০ টাকা কমা যা একদম ঠিক দাঁড়ি"),
            "মোট দাম ১,০০০ টাকা, যা একদম ঠিক।",
        )

    def test_collapse_repetitions_1_to_4_ngrams_and_preserve_valid_bangla(self) -> None:
        from shobdo_v3.postprocess import collapse_repetitions

        # 1-word >= 3x loop (including trailing punctuation on last occurrence).
        self.assertEqual(collapse_repetitions("ধন্যবাদ ধন্যবাদ ধন্যবাদ ধন্যবাদ"), "ধন্যবাদ")
        self.assertEqual(collapse_repetitions("ধন্যবাদ ধন্যবাদ ধন্যবাদ।"), "ধন্যবাদ।")
        self.assertEqual(collapse_repetitions("হ্যাঁ, হ্যাঁ, হ্যাঁ!"), "হ্যাঁ!")

        # 2-word >= 3x loop (including 6x which must collapse down to 1, not 2).
        self.assertEqual(collapse_repetitions("আমি যাব আমি যাব আমি যাব"), "আমি যাব")
        self.assertEqual(
            collapse_repetitions("আমি যাব আমি যাব আমি যাব আমি যাব আমি যাব আমি যাব"),
            "আমি যাব",
        )

        # 3-word and 4-word >= 3x loops.
        self.assertEqual(
            collapse_repetitions("সবাইকে অনেক ধন্যবাদ সবাইকে অনেক ধন্যবাদ সবাইকে অনেক ধন্যবাদ"),
            "সবাইকে অনেক ধন্যবাদ",
        )
        self.assertEqual(
            collapse_repetitions("আজকের মতো এখানেই শেষ আজকের মতো এখানেই শেষ আজকের মতো এখানেই শেষ।"),
            "আজকের মতো এখানেই শেষ।",
        )

        # Legitimate 2x Bangla reduplications must remain untouched.
        for valid in (
            "ভালো ভালো খাবার",
            "ধীরে ধীরে চলো",
            "বড় বড় বাড়ি",
            "ছোট ছোট কথা",
            "ভালো ভালো দিন দিন",
        ):
            self.assertEqual(collapse_repetitions(valid), valid)

        # Mixed valid 2x + 3x loop + multiline preservation.
        mixed = "ভালো ভালো কথা।\nধন্যবাদ ধন্যবাদ ধন্যবাদ\nধীরে ধীরে বলুন।"
        self.assertEqual(collapse_repetitions(mixed), "ভালো ভালো কথা।\nধন্যবাদ\nধীরে ধীরে বলুন।")

        # 5-word repeat is above default max_ngram=4 and stays intact.
        five_word = "এক দুই তিন চার পাঁচ এক দুই তিন চার পাঁচ এক দুই তিন চার পাঁচ"
        self.assertEqual(collapse_repetitions(five_word, max_ngram=4), five_word)

    def test_postprocess_dictation_text_orchestration_and_flags(self) -> None:
        from shobdo_v3.postprocess import postprocess_dictation_text

        raw = "  ভালো ভালো খাবার কমা   খুব ভালো খুব ভালো খুব ভালো দাঁড়ি   নতুন লাইন   কেমন আছো   প্রশ্নবোধক  "
        self.assertEqual(
            postprocess_dictation_text(raw),
            "ভালো ভালো খাবার, খুব ভালো।\nকেমন আছো?",
        )
        self.assertEqual(
            postprocess_dictation_text("ধন্যবাদ ধন্যবাদ ধন্যবাদ দাঁড়ি", spoken_punctuation=False, dedup=True),
            "ধন্যবাদ দাঁড়ি",
        )
        self.assertEqual(
            postprocess_dictation_text("ধন্যবাদ ধন্যবাদ ধন্যবাদ দাঁড়ি", spoken_punctuation=True, dedup=False),
            "ধন্যবাদ ধন্যবাদ ধন্যবাদ।",
        )


class TestDictationVadCatalogAndSha256(unittest.TestCase):
    def test_dictation_tiers_metadata(self) -> None:
        from shobdo_v3.dictation import DICTATION_TIERS

        self.assertEqual(
            set(DICTATION_TIERS.keys()),
            {"mobile-q4_k", "mobile-q5_0", "flagship-q4_k", "flagship-q5_0", "flagship-ct2-int8", "ct2-int8", "w2vbert-onnx"},
        )
        self.assertEqual(DICTATION_TIERS["mobile-q5_0"]["repo"], "muhib-karim/shobdo-v3-asr-mobile")
        self.assertEqual(DICTATION_TIERS["mobile-q5_0"]["format"], "gguf")
        self.assertEqual(DICTATION_TIERS["flagship-q4_k"]["repo"], "muhib-karim/shobdo-v3-asr")
        self.assertEqual(DICTATION_TIERS["ct2-int8"]["format"], "ct2")
        self.assertEqual(DICTATION_TIERS["ct2-int8"]["filename_pattern"], "ct2-int8/model.bin")

    def test_segment_speech_pcm16_vad_and_overlap_splitting(self) -> None:
        from shobdo_v3.dictation import segment_speech_pcm16

        self.assertEqual(segment_speech_pcm16(b""), [])
        self.assertEqual(segment_speech_pcm16(_silence_pcm16_bytes(1.0)), [])

        # Pure DC offset must be rejected by the zero-crossing-rate check.
        dc_pcm = struct.pack("<8000h", *([4000] * 8000))
        self.assertEqual(segment_speech_pcm16(dc_pcm), [])

        # Short transient burst (60ms < 240ms min_speech_ms) must be filtered out.
        transient = _silence_pcm16_bytes(0.3) + _sine_pcm16_bytes(0.06) + _silence_pcm16_bytes(0.3)
        self.assertEqual(segment_speech_pcm16(transient), [])

        # Two separated speech bursts with silence around and between them.
        two_bursts = (
            _silence_pcm16_bytes(0.45)
            + _sine_pcm16_bytes(0.48)
            + _silence_pcm16_bytes(0.45)
            + _sine_pcm16_bytes(0.48)
            + _silence_pcm16_bytes(0.45)
        )
        segs = segment_speech_pcm16(two_bursts, sample_rate=16000)
        self.assertEqual(len(segs), 2)
        for seg in segs:
            self.assertEqual(set(seg.keys()), {"start_ms", "end_ms", "pcm_bytes", "duration_s"})
            self.assertIsInstance(seg["pcm_bytes"], bytes)
            self.assertGreater(seg["end_ms"], seg["start_ms"])
            self.assertGreaterEqual(seg["duration_s"], 0.24)
        self.assertLess(segs[0]["end_ms"], segs[1]["start_ms"])

        # Long continuous speech split into overlapping chunks preserving overlap_ms.
        long_speech = _sine_pcm16_bytes(5.0, sample_rate=16000)
        split_segs = segment_speech_pcm16(
            long_speech,
            sample_rate=16000,
            max_chunk_s=2.0,
            overlap_ms=250,
        )
        self.assertEqual(len(split_segs), 3)
        self.assertEqual(split_segs[0]["end_ms"] - split_segs[1]["start_ms"], 250)
        self.assertEqual(split_segs[1]["end_ms"] - split_segs[2]["start_ms"], 250)
        overlap_bytes = int(round(0.25 * 16000)) * 2
        self.assertEqual(split_segs[0]["pcm_bytes"][-overlap_bytes:], split_segs[1]["pcm_bytes"][:overlap_bytes])

    def test_verify_file_sha256_fail_closed(self) -> None:
        from shobdo_v3.dictation import verify_file_sha256

        with tempfile.TemporaryDirectory() as tmp:
            fp = Path(tmp) / "weights.bin"
            payload = b"shobdo-v3-offline-weights"
            fp.write_bytes(payload)
            digest = hashlib.sha256(payload).hexdigest()

            self.assertTrue(verify_file_sha256(fp, digest))
            self.assertFalse(verify_file_sha256(fp, digest.upper()))
            self.assertFalse(verify_file_sha256(fp, ""))
            self.assertFalse(verify_file_sha256(fp, "not-hex"))
            self.assertFalse(verify_file_sha256(fp, "0" * 64))
            self.assertFalse(verify_file_sha256(Path(tmp) / "missing.bin", digest))

    def test_fetch_offline_export_catalog_and_select_export_artifact(self) -> None:
        from shobdo_v3.dictation import fetch_offline_export_catalog, select_export_artifact

        mobile_manifest = {
            "schema_version": 1,
            "hf_repo": "muhib-karim/shobdo-v3-asr-mobile",
            "artifacts": [
                {"rel_path": "gguf/ggml-shobdo-asr-v3-mobile-q4_k.bin", "format": "ggml", "quant": "q4_k", "sha256": "a" * 64},
                {"rel_path": "gguf/ggml-shobdo-asr-v3-mobile-q5_0.bin", "format": "ggml", "quant": "q5_0", "sha256": "b" * 64},
                {"rel_path": "ct2-int8/model.bin", "format": "ctranslate2", "quant": "int8", "sha256": "c" * 64},
            ],
        }
        flagship_manifest = {
            "schema_version": 1,
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "artifacts": [
                {"rel_path": "gguf/ggml-shobdo-asr-v3-q4_k.bin", "format": "ggml", "quant": "q4_k", "sha256": "d" * 64},
                {"rel_path": "gguf/ggml-shobdo-asr-v3-q5_0.bin", "format": "ggml", "quant": "q5_0", "sha256": "e" * 64},
            ],
        }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            local_json = root / "offline_exports.json"
            local_json.write_text(json.dumps(mobile_manifest), encoding="utf-8")

            loaded = fetch_offline_export_catalog("muhib-karim/shobdo-v3-asr-mobile", local_manifest_path=local_json)
            self.assertEqual(loaded["hf_repo"], "muhib-karim/shobdo-v3-asr-mobile")

            with self.assertRaises(RuntimeError):
                fetch_offline_export_catalog("muhib-karim/shobdo-v3-asr-mobile", local_manifest_path=root / "absent.json")

            hf_mod = types.ModuleType("huggingface_hub")
            hf_mod.hf_hub_download = lambda repo_id, filename: str(local_json)
            with mock.patch.dict(sys.modules, {"huggingface_hub": hf_mod}):
                fetched = fetch_offline_export_catalog("muhib-karim/shobdo-v3-asr-mobile")
            self.assertEqual(len(fetched["artifacts"]), 3)

            hf_err = types.ModuleType("huggingface_hub")
            hf_err.hf_hub_download = mock.Mock(side_effect=OSError("404"))
            with mock.patch.dict(sys.modules, {"huggingface_hub": hf_err}):
                with self.assertRaises(RuntimeError):
                    fetch_offline_export_catalog("muhib-karim/shobdo-v3-asr-mobile")

        self.assertEqual(select_export_artifact(mobile_manifest, "mobile-q5_0")["rel_path"], "gguf/ggml-shobdo-asr-v3-mobile-q5_0.bin")
        self.assertEqual(select_export_artifact(mobile_manifest, "mobile-q4_k")["rel_path"], "gguf/ggml-shobdo-asr-v3-mobile-q4_k.bin")
        self.assertEqual(select_export_artifact(mobile_manifest, "ct2-int8")["rel_path"], "ct2-int8/model.bin")
        self.assertIsNone(select_export_artifact(mobile_manifest, "flagship-q5_0"))
        self.assertEqual(select_export_artifact(flagship_manifest, "flagship-q5_0")["rel_path"], "gguf/ggml-shobdo-asr-v3-q5_0.bin")
        self.assertIsNone(select_export_artifact(flagship_manifest, "mobile-q5_0"))
        self.assertIsNone(select_export_artifact(mobile_manifest, "unknown-tier"))

        skipped_manifest = {
            "hf_repo": "muhib-karim/shobdo-v3-asr-mobile",
            "artifacts": [
                {"rel_path": "gguf/ggml-shobdo-asr-v3-mobile-q5_0.bin", "format": "ggml", "quant": "q5_0", "status": "failed"},
            ],
        }
        self.assertIsNone(select_export_artifact(skipped_manifest, "mobile-q5_0"))


class TestOfflineDictationPipeline(unittest.TestCase):
    def test_transcribe_audio_dry_run_and_validation(self) -> None:
        from shobdo_v3.dictation import OfflineDictationPipeline

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pcm = _silence_pcm16_bytes(0.3) + _sine_pcm16_bytes(0.45) + _silence_pcm16_bytes(0.3)
            wav_path = _write_pcm16_wav(root / "speech.wav", pcm, sample_rate=16000)

            pipe = OfflineDictationPipeline(cache_dir=root / "cache", tier="mobile-q5_0")
            res = pipe.transcribe_audio(wav_path, dry_run=True)

            self.assertEqual(
                set(res.keys()),
                {"status", "dry_run", "text", "raw_text", "segments", "backend", "tier", "duration_s", "sha256_verified"},
            )
            self.assertEqual(res["status"], "ok")
            self.assertTrue(res["dry_run"])
            self.assertEqual(res["tier"], "mobile-q5_0")
            self.assertFalse(res["sha256_verified"])
            self.assertAlmostEqual(res["duration_s"], 1.05, places=2)
            self.assertEqual(len(res["segments"]), 1)
            self.assertEqual(res["text"], "আমি বাংলায় কথা বলছি।")

            # Stereo PCM16 WAV downmixes cleanly for VAD, and 0-frame valid WAV returns 0 segments.
            mono_vals = struct.unpack(f"<{len(pcm) // 2}h", pcm)
            stereo_pcm = struct.pack(f"<{len(mono_vals) * 2}h", *[v for s in mono_vals for v in (s, s)])
            stereo_wav = _write_pcm16_wav(root / "stereo.wav", stereo_pcm, sample_rate=16000, channels=2)
            stereo_res = pipe.transcribe_audio(stereo_wav, dry_run=True)
            self.assertEqual(len(stereo_res["segments"]), 1)

            empty_wav = _write_pcm16_wav(root / "empty.wav", b"", sample_rate=16000)
            empty_res = pipe.transcribe_audio(empty_wav, dry_run=True)
            self.assertEqual((empty_res["duration_s"], empty_res["segments"]), (0.0, []))

            # Ensure strict JSON serialization (segments contain no raw bytes, all numbers finite).
            parsed = strict_json_loads(json.dumps(res, ensure_ascii=False, allow_nan=False))
            assert_all_numbers_finite(parsed)

            # Corrupt WAV fails validation even in dry_run.
            bad_wav = root / "corrupt.wav"
            bad_wav.write_bytes(b"RIFF-invalid-wav")
            with self.assertRaises(ValueError):
                pipe.transcribe_audio(bad_wav, dry_run=True)

            # Missing audio fails when dry_run=False.
            with self.assertRaises(FileNotFoundError):
                pipe.transcribe_audio(root / "missing.wav", dry_run=False)

            with self.assertRaises(ValueError):
                OfflineDictationPipeline(tier="invalid-tier")
            with self.assertRaises(ValueError):
                pipe.transcribe_audio(wav_path, backend="unsupported", dry_run=True)

    def test_transcribe_audio_mocked_whisper_cli_and_fail_closed_sha256(self) -> None:
        from shobdo_v3.dictation import OfflineDictationPipeline

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav_path = _write_pcm16_wav(root / "dictate.wav", _sine_pcm16_bytes(0.45), sample_rate=16000)
            model_bin = root / "ggml-shobdo-asr-v3-mobile-q5_0.bin"
            model_bytes = b"mock-ggml-q5_0-weights"
            model_bin.write_bytes(model_bytes)
            good_sha = hashlib.sha256(model_bytes).hexdigest()

            pipe = OfflineDictationPipeline(cache_dir=root, tier="mobile-q5_0")

            seen_cmds: list[list[str]] = []

            def _fake_run(cmd, *, capture_output=True, text=True, check=False):
                seen_cmds.append(list(cmd))
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout="  আমি বাংলায় কথা বলছি কমা ধন্যবাদ ধন্যবাদ ধন্যবাদ দাঁড়ি  \n",
                    stderr="",
                )

            with (
                mock.patch("shobdo_v3.dictation.shutil.which", return_value="/usr/local/bin/whisper-cli"),
                mock.patch("shobdo_v3.dictation.subprocess.run", side_effect=_fake_run),
            ):
                res = pipe.transcribe_audio(
                    wav_path,
                    backend="whisper-cli",
                    model_path=model_bin,
                    expected_sha256=good_sha,
                )

            self.assertEqual(len(seen_cmds), 1)
            cmd = seen_cmds[0]
            self.assertEqual(cmd[0], "/usr/local/bin/whisper-cli")
            self.assertIn("-l", cmd)
            self.assertEqual(cmd[cmd.index("-l") + 1], "bn")
            self.assertIn("--no-timestamps", cmd)
            self.assertEqual(cmd[cmd.index("-m") + 1], str(model_bin))
            self.assertEqual(cmd[cmd.index("-f") + 1], str(wav_path))

            self.assertEqual(res["backend"], "whisper-cli")
            self.assertTrue(res["sha256_verified"])
            self.assertEqual(res["text"], "আমি বাংলায় কথা বলছি, ধন্যবাদ।")
            self.assertIn("ধন্যবাদ ধন্যবাদ ধন্যবাদ", res["raw_text"])

            # Fail-closed SHA-256 mismatch or uppercase hash must block subprocess execution.
            with (
                mock.patch("shobdo_v3.dictation.shutil.which", return_value="/usr/local/bin/whisper-cli"),
                mock.patch("shobdo_v3.dictation.subprocess.run") as mock_sub,
            ):
                with self.assertRaises(ValueError):
                    pipe.transcribe_audio(
                        wav_path,
                        backend="whisper-cli",
                        model_path=model_bin,
                        expected_sha256="f" * 64,
                    )
                with self.assertRaises(ValueError):
                    pipe.transcribe_audio(
                        wav_path,
                        backend="whisper-cli",
                        model_path=model_bin,
                        expected_sha256=good_sha.upper(),
                    )
                mock_sub.assert_not_called()

            # Non-zero exit code and missing binary both fail closed with RuntimeError.
            with (
                mock.patch("shobdo_v3.dictation.shutil.which", return_value="/usr/local/bin/whisper-cli"),
                mock.patch(
                    "shobdo_v3.dictation.subprocess.run",
                    return_value=subprocess.CompletedProcess(["whisper-cli"], 1, stdout="", stderr="decode error"),
                ),
            ):
                with self.assertRaises(RuntimeError):
                    pipe.transcribe_audio(wav_path, backend="whisper-cli", model_path=model_bin)

            with mock.patch("shobdo_v3.dictation.shutil.which", return_value=None):
                with self.assertRaises(RuntimeError):
                    pipe.transcribe_audio(wav_path, backend="whisper-cli", model_path=model_bin)

    def test_transcribe_audio_mocked_faster_whisper_lazy_backend(self) -> None:
        from shobdo_v3.dictation import OfflineDictationPipeline

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav_path = write_wav(root / "fw.wav", sample_rate=16000, n_frames=8000, amplitude=900)
            ct2_dir = root / "ct2-int8"
            ct2_dir.mkdir(parents=True)
            model_bin = ct2_dir / "model.bin"
            model_bytes = b"mock-ct2-int8-model"
            model_bin.write_bytes(model_bytes)
            good_sha = hashlib.sha256(model_bytes).hexdigest()

            init_calls: list[tuple[str, str, str]] = []

            class _FakeWhisperModel:
                def __init__(self, model_dir: str, device: str = "cpu", compute_type: str = "int8") -> None:
                    init_calls.append((model_dir, device, compute_type))

                def transcribe(self, audio_file: str, language: str = "bn", task: str = "transcribe", vad_filter: bool = True):
                    return [
                        types.SimpleNamespace(text="প্রথম লাইন দাঁড়ি"),
                        types.SimpleNamespace(text="নতুন লাইন কেমন আছো প্রশ্নবোধক"),
                    ], None

            fw_mod = types.ModuleType("faster_whisper")
            fw_mod.WhisperModel = _FakeWhisperModel

            pipe = OfflineDictationPipeline(cache_dir=root, tier="ct2-int8")
            with mock.patch.dict(sys.modules, {"faster_whisper": fw_mod}):
                res = pipe.transcribe_audio(
                    wav_path,
                    backend="auto",
                    model_path=ct2_dir,
                    expected_sha256=good_sha,
                )
                with self.assertRaises(ValueError):
                    pipe.transcribe_audio(
                        wav_path,
                        backend="faster-whisper",
                        model_path=ct2_dir,
                        expected_sha256="0" * 64,
                    )

            self.assertEqual(len(init_calls), 1)
            self.assertEqual(res["backend"], "faster-whisper")
            self.assertTrue(res["sha256_verified"])
            self.assertEqual(res["text"], "প্রথম লাইন।\nকেমন আছো?")

    def test_w2vbert_onnx_tier_and_transcribe_ensemble(self) -> None:
        from shobdo_v3.dictation import DICTATION_TIERS, OfflineDictationPipeline

        self.assertIn("w2vbert-onnx", DICTATION_TIERS)
        self.assertEqual(DICTATION_TIERS["w2vbert-onnx"]["repo"], "muhib-karim/shobdo-v3-asr-ctc")
        self.assertEqual(DICTATION_TIERS["w2vbert-onnx"]["filename_pattern"], "onnx-int8/model_int8.onnx")

        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "sample.wav"
            _write_pcm16_wav(wav_path, _sine_pcm16_bytes(0.3))

            pipe_onnx = OfflineDictationPipeline(cache_dir=Path(tmpdir), tier="w2vbert-onnx")
            res_onnx = pipe_onnx.transcribe_audio(wav_path, backend="onnx-ctc", dry_run=True)
            self.assertEqual(res_onnx["status"], "ok")
            self.assertEqual(res_onnx["backend"], "onnx-ctc")
            self.assertTrue(res_onnx["dry_run"])

            pipe_ens = OfflineDictationPipeline(cache_dir=Path(tmpdir), tier="mobile-q5_0")
            res_ens = pipe_ens.transcribe_ensemble(
                wav_path,
                backends=("whisper-cli", "faster-whisper", "onnx-ctc"),
                weights=[1.2, 1.0, 1.3],
                dry_run=True,
            )
            self.assertEqual(res_ens["status"], "ok")
            self.assertTrue(res_ens["dry_run"])
            self.assertEqual(res_ens["backends"], ["whisper-cli", "faster-whisper", "onnx-ctc"])
            self.assertEqual(len(res_ens["votes"]), 3)
            self.assertIn("আমি বাংলায় কথা বলছি।", res_ens["text"])


if __name__ == "__main__":
    unittest.main()
