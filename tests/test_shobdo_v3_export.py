"""Unit & integration tests for Shobdo v3 mobile/desktop export and dictate CLI/runtime."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import re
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
    load_script_module,
    strict_json_loads,
    write_wav,
)

EXPORT_SCRIPT = REPO_ROOT / "scripts" / "v3" / "export_asr_mobile.py"
BANGLA_RE = re.compile(r"[\u0980-\u09ff]")


class TestExportHygieneAndImports(unittest.TestCase):
    def test_zero_top_level_heavy_imports_in_export_and_runtime(self) -> None:
        assert_pure_stdlib(self, EXPORT_SCRIPT, top_level_only=True)
        probe = (
            "import importlib.util, sys\n"
            f"spec = importlib.util.spec_from_file_location('export_asr_mobile', {str(EXPORT_SCRIPT)!r})\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(mod)\n"
            "import shobdo_v3, shobdo_v3.runtime, shobdo.cli\n"
            "heavy = sorted({'torch', 'transformers', 'peft', 'faster_whisper', 'ctranslate2', 'optimum', "
            "'huggingface_hub', 'numpy', 'scipy', 'soundfile', 'librosa', 'onnxruntime'} & set(sys.modules))\n"
            "assert not heavy, f'Unexpected heavy imports: {heavy}'\n"
            "print('EXPORT_CLEAN_IMPORTS')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual((proc.returncode, proc.stdout.strip()), (0, "EXPORT_CLEAN_IMPORTS"), proc.stderr)

    def test_zero_em_dashes_and_provenance_zero_violations(self) -> None:
        owned = (
            "scripts/v3/export_asr_mobile.py",
            "shobdo_v3/runtime.py",
            "shobdo/cli.py",
            "tests/test_shobdo_v3_export.py",
        )
        for rel in owned:
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn(EM_DASH, txt, f"Em-dash found in {rel}")

        prov_mod = load_script_module(REPO_ROOT / "scripts" / "verify_provenance.py", "shobdo_test_verify_prov")
        res = prov_mod.verify_registry_and_ast(REPO_ROOT)
        self.assertEqual(res["violations"], [], f"Provenance violations: {res['violations']}")


class TestExportAsrMobileScript(unittest.TestCase):
    def test_dry_run_cli_and_offline_exports_manifest_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            mobile_out = tmp_dir / "mobile_export"
            proc_m = subprocess.run(
                [
                    sys.executable,
                    str(EXPORT_SCRIPT),
                    "--hf-repo",
                    "muhib-karim/shobdo-v3-asr-mobile",
                    "--base-model",
                    "openai/whisper-small",
                    "--mode",
                    "full",
                    "--quant-types",
                    "q4_k,q5_0,q8_0",
                    "--out-dir",
                    str(mobile_out),
                    "--dry-run",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_m.returncode, 0, proc_m.stderr)

            manifest_p = mobile_out / "offline_exports.json"
            metrics_p = mobile_out / "eval_metrics.json"
            self.assertTrue(manifest_p.is_file())
            self.assertTrue(metrics_p.is_file())

            manifest = strict_json_loads(manifest_p.read_text(encoding="utf-8"))
            assert_all_numbers_finite(manifest)
            for key in ("hf_repo", "base_model", "mode", "generated_at_utc", "verified_sample_wav", "artifacts"):
                self.assertIn(key, manifest)
            self.assertEqual(manifest["hf_repo"], "muhib-karim/shobdo-v3-asr-mobile")
            self.assertEqual(manifest["base_model"], "openai/whisper-small")
            self.assertEqual(manifest["mode"], "full")
            self.assertTrue(manifest["dry_run"])

            artifacts = manifest["artifacts"]
            self.assertEqual(len(artifacts), 5)
            rel_paths = [a["rel_path"] for a in artifacts]
            self.assertEqual(
                rel_paths,
                [
                    "gguf/ggml-shobdo-asr-v3-mobile-f16.bin",
                    "gguf/ggml-shobdo-asr-v3-mobile-q4_k.bin",
                    "gguf/ggml-shobdo-asr-v3-mobile-q5_0.bin",
                    "gguf/ggml-shobdo-asr-v3-mobile-q8_0.bin",
                    "ct2-int8/model.bin",
                ],
            )
            for art in artifacts:
                self.assertEqual(
                    set(art.keys()),
                    {"rel_path", "format", "quant", "bytes", "mb", "sha256", "verified_bangla_text"},
                )
                self.assertRegex(art["sha256"], r"^[0-9a-f]{64}$")
                self.assertGreater(art["bytes"], 0)
                self.assertGreater(art["mb"], 0.0)
                self.assertIsNotNone(BANGLA_RE.search(art["verified_bangla_text"]))

            metrics = strict_json_loads(metrics_p.read_text(encoding="utf-8"))
            self.assertEqual(metrics["track"], "asr_export")
            self.assertEqual(metrics["artifact_count"], 5)

            flagship_out = tmp_dir / "flagship_export"
            proc_f = subprocess.run(
                [
                    sys.executable,
                    str(EXPORT_SCRIPT),
                    "--hf-repo",
                    "muhib-karim/shobdo-v3-asr",
                    "--base-model",
                    "openai/whisper-large-v3-turbo",
                    "--mode",
                    "lora",
                    "--out-dir",
                    str(flagship_out),
                    "--skip-onnx",
                    "--dry-run",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_f.returncode, 0, proc_f.stderr)
            f_manifest = strict_json_loads((flagship_out / "offline_exports.json").read_text(encoding="utf-8"))
            self.assertEqual(f_manifest["prefix"], "ggml-shobdo-asr-v3")
            self.assertEqual(f_manifest["onnx_status"]["reason"], "--skip-onnx")
            self.assertEqual(f_manifest["artifacts"][0]["rel_path"], "gguf/ggml-shobdo-asr-v3-f16.bin")

    def test_converter_lookup_binary_lookup_sha256_and_bangla_gate(self) -> None:
        mod = load_script_module(EXPORT_SCRIPT, "shobdo_test_export_asr_mobile")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Binary lookup in build/bin/ and build/
            wcpp_a = root / "wcpp_a"
            bin_a = wcpp_a / "build" / "bin" / "whisper-cli"
            bin_a.parent.mkdir(parents=True)
            bin_a.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            os.chmod(bin_a, 0o755)
            self.assertEqual(mod._find_whisper_binary(wcpp_a, ("whisper-cli", "main")), bin_a)

            wcpp_b = root / "wcpp_b"
            quant_b = wcpp_b / "build" / "whisper-quantize"
            quant_b.parent.mkdir(parents=True)
            quant_b.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            os.chmod(quant_b, 0o755)
            self.assertEqual(mod._find_whisper_binary(wcpp_b, ("whisper-quantize", "quantize")), quant_b)

            # 2. Converter lookup & command construction
            models_dir = wcpp_a / "models"
            models_dir.mkdir(parents=True)
            h5_conv = models_dir / "convert-h5-to-ggml.py"
            h5_conv.write_text(
                "import os\n# mel_filters.npz\n# Usage: convert-h5-to-ggml.py dir_model path-to-whisper-repo dir-output\n",
                encoding="utf-8",
            )
            self.assertEqual(mod.find_ggml_converter(wcpp_a), h5_conv)

            merged_dir = root / "merged"
            out_conv = root / "conv_out"
            oai_dir = root / "openai-whisper"
            cmd, needs_oai = mod.build_converter_command(h5_conv, merged_dir, out_conv, openai_whisper_dir=oai_dir)
            self.assertTrue(needs_oai)
            self.assertEqual(cmd, [sys.executable, str(h5_conv), str(merged_dir), str(oai_dir), str(out_conv)])

            hf_conv = models_dir / "convert-hf-to-ggml.py"
            hf_conv.write_text("import argparse\n# --model --output\n", encoding="utf-8")
            self.assertEqual(mod.find_ggml_converter(wcpp_a), hf_conv)
            cmd_hf, needs_oai_hf = mod.build_converter_command(hf_conv, merged_dir, out_conv, openai_whisper_dir=oai_dir)
            self.assertFalse(needs_oai_hf)
            self.assertEqual(cmd_hf, [sys.executable, str(hf_conv), "--model", str(merged_dir), "--output", str(out_conv)])

            # 3. SHA-256 verification
            sample_bin = root / "sample.bin"
            payload = b"ggml-test-payload-bangla"
            sample_bin.write_bytes(payload)
            self.assertEqual(mod.sha256_file(sample_bin), hashlib.sha256(payload).hexdigest())

            # 4. WAV resampling to 16 kHz mono PCM16
            wav_24k = write_wav(root / "in_24k.wav", sample_rate=24000, n_frames=2400, amplitude=900)
            wav_16k = root / "verify_16k.wav"
            with mock.patch.object(mod.shutil, "which", return_value=None):
                mod._resample_wav_to_16k_mono(wav_24k, wav_16k)
            with wave.open(str(wav_16k), "rb") as wf:
                self.assertEqual((wf.getnchannels(), wf.getsampwidth(), wf.getframerate()), (1, 2, 16000))
                self.assertEqual(wf.getnframes(), 1600)

            # 5. Bangla verification gate (pass + fail cases)
            self.assertEqual(
                mod.verify_bangla_output("  আমি বাংলায় গান গাই। ", "ok"),
                unicodedata.normalize("NFC", "আমি বাংলায় গান গাই।"),
            )
            for bad in ("", "   ", "hello world 123", "[BLANK_AUDIO]"):
                with self.assertRaises(RuntimeError):
                    mod.verify_bangla_output(bad, "bad")

            fake_bin = root / "ggml-shobdo-asr-v3-mobile-q5_0.bin"
            fake_bin.write_bytes(b"ggml")
            with mock.patch.object(
                mod.subprocess,
                "run",
                return_value=subprocess.CompletedProcess(["whisper-cli"], 0, stdout="নমস্কার বাংলাদেশ\n", stderr=""),
            ):
                verified = mod.verify_ggml_binaries(bin_a, [fake_bin], wav_16k)
            self.assertEqual(verified[fake_bin], "নমস্কার বাংলাদেশ")

            with mock.patch.object(
                mod.subprocess,
                "run",
                return_value=subprocess.CompletedProcess(["whisper-cli"], 0, stdout="only ascii output\n", stderr=""),
            ):
                with self.assertRaises(RuntimeError):
                    mod.verify_ggml_binaries(bin_a, [fake_bin], wav_16k)

            with mock.patch.object(
                mod.subprocess,
                "run",
                return_value=subprocess.CompletedProcess(["whisper-cli"], 2, stdout="বাংলা", stderr="boom"),
            ):
                with self.assertRaises(RuntimeError):
                    mod.verify_ggml_binaries(bin_a, [fake_bin], wav_16k)

    def test_mocked_live_pipeline_uploads_with_nonfatal_onnx_skip(self) -> None:
        mod = load_script_module(EXPORT_SCRIPT, "shobdo_test_export_asr_live_mock")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "out"
            wcpp_dir = root / "whisper.cpp"
            oai_dir = root / "openai-whisper"
            colab_metrics = root / "colab_v3_out" / "eval_metrics.json"
            cli_bin = wcpp_dir / "build" / "bin" / "whisper-cli"
            quant_bin = wcpp_dir / "build" / "bin" / "whisper-quantize"
            cli_bin.parent.mkdir(parents=True)
            cli_bin.write_text("", encoding="utf-8")
            quant_bin.write_text("", encoding="utf-8")
            os.chmod(cli_bin, 0o755)
            os.chmod(quant_bin, 0o755)

            uploaded_folders: list[tuple[str, str, str]] = []
            uploaded_files: list[tuple[str, str, str]] = []

            class _FakeHfApi:
                def __init__(self, token=None) -> None:
                    self.token = token

                def upload_folder(self, *, folder_path: str, path_in_repo: str, repo_id: str, commit_message: str = "") -> None:
                    uploaded_folders.append((path_in_repo, repo_id, folder_path))

                def upload_file(self, *, path_or_fileobj: str, path_in_repo: str, repo_id: str, commit_message: str = "") -> None:
                    uploaded_files.append((path_in_repo, repo_id, str(path_or_fileobj)))

            hf_mod = types.ModuleType("huggingface_hub")
            hf_mod.HfApi = _FakeHfApi
            hf_mod.snapshot_download = lambda *a, **k: None

            def _fake_prepare_merged(*, hf_repo, base_model, mode, work_dir, hf_tok):
                mdir = work_dir / "merged"
                mdir.mkdir(parents=True, exist_ok=True)
                (mdir / "config.json").write_text("{}", encoding="utf-8")
                return mdir

            def _fake_convert(*, merged_dir, gguf_dir, prefix, whisper_cpp_dir, openai_whisper_dir):
                gguf_dir.mkdir(parents=True, exist_ok=True)
                p = gguf_dir / f"{prefix}-f16.bin"
                p.write_bytes(b"f16-ggml-weights")
                return p

            def _fake_run_cmd(cmd, *, cwd=None, check=True):
                if Path(cmd[0]).name == "whisper-quantize":
                    Path(cmd[2]).write_bytes(f"quant-{cmd[3]}".encode("utf-8"))
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                if Path(cmd[0]).name == "whisper-cli":
                    return subprocess.CompletedProcess(cmd, 0, stdout="আমি বাংলায় কথা বলি।\n", stderr="")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            def _fake_ct2(merged_dir, ct2_dir, verify_16k):
                ct2_dir.mkdir(parents=True, exist_ok=True)
                mb = ct2_dir / "model.bin"
                mb.write_bytes(b"ct2-int8-bin")
                return [mb], "আমি বাংলায় কথা বলি।"

            sample_wav = write_wav(root / "sample.wav", sample_rate=24000, n_frames=2400, amplitude=500)

            with (
                mock.patch.dict(sys.modules, {"huggingface_hub": hf_mod}),
                mock.patch.object(mod, "DEFAULT_WHISPER_CPP_DIR", wcpp_dir),
                mock.patch.object(mod, "DEFAULT_OPENAI_WHISPER_DIR", oai_dir),
                mock.patch.object(mod, "COLAB_EVAL_METRICS_PATH", colab_metrics),
                mock.patch.object(mod, "_ensure_dependencies", return_value={"onnx_ready": False}),
                mock.patch.object(mod, "_prepare_merged_checkpoint", side_effect=_fake_prepare_merged),
                mock.patch.object(mod, "_ensure_whisper_cpp_built", return_value=(cli_bin, quant_bin)),
                mock.patch.object(mod, "_convert_merged_to_f16_ggml", side_effect=_fake_convert),
                mock.patch.object(mod, "_run_cmd", side_effect=_fake_run_cmd),
                mock.patch.object(mod, "_locate_verify_wav", return_value=sample_wav),
                mock.patch.object(mod, "_export_and_verify_ct2", side_effect=_fake_ct2),
                mock.patch.object(mod, "_best_effort_export_onnx", return_value=({"status": "skipped", "error": "no onnx"}, [])),
            ):
                rc = mod.main([
                    "--hf-repo",
                    "muhib-karim/shobdo-v3-asr-mobile",
                    "--base-model",
                    "openai/whisper-small",
                    "--mode",
                    "full",
                    "--quant-types",
                    "q4_k,q5_0",
                    "--out-dir",
                    str(out_dir),
                ])
            self.assertEqual(rc, 0)
            self.assertTrue(colab_metrics.is_file())
            self.assertEqual([x[0] for x in uploaded_folders], ["gguf", "ct2-int8"])
            self.assertEqual([x[0] for x in uploaded_files], ["offline_exports.json"])
            manifest = strict_json_loads((out_dir / "offline_exports.json").read_text(encoding="utf-8"))
            self.assertFalse(manifest["dry_run"])
            self.assertEqual(manifest["onnx_status"]["status"], "skipped")
            self.assertEqual(
                [a["rel_path"] for a in manifest["artifacts"]],
                [
                    "gguf/ggml-shobdo-asr-v3-mobile-f16.bin",
                    "gguf/ggml-shobdo-asr-v3-mobile-q4_k.bin",
                    "gguf/ggml-shobdo-asr-v3-mobile-q5_0.bin",
                    "ct2-int8/model.bin",
                ],
            )

    def test_export_and_verify_ct2_decodes_wav_to_float32_bypassing_pyav(self) -> None:
        mod = load_script_module(EXPORT_SCRIPT, "shobdo_test_export_ct2_bypass_pyav")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            merged_dir = root / "merged"
            ct2_dir = root / "ct2-int8"
            merged_dir.mkdir(parents=True)
            (merged_dir / "config.json").write_text("{}", encoding="utf-8")
            wav_16k = write_wav(root / "verify_16k.wav", sample_rate=16000, n_frames=1600, amplitude=800)
            wav_24k = write_wav(root / "bad_24k.wav", sample_rate=24000, n_frames=2400, amplitude=800)

            captured_inputs: list[object] = []

            class _FakeWhisperModel:
                def __init__(self, model_dir: str, device: str = "cpu", compute_type: str = "int8") -> None:
                    self.model_dir = model_dir

                def transcribe(self, audio, language: str = "bn", task: str = "transcribe"):
                    if isinstance(audio, (str, Path)):
                        raise TypeError("open() got an unexpected keyword argument 'metadata_errors'")
                    captured_inputs.append(audio)
                    return [types.SimpleNamespace(text="আমি বাংলায় কথা বলি।")], None

            fw_mod = types.ModuleType("faster_whisper")
            fw_mod.WhisperModel = _FakeWhisperModel

            def _fake_run_cmd(cmd, *, cwd=None, check=True):
                (ct2_dir / "model.bin").write_bytes(b"ct2-int8-bin")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            has_real_numpy = False
            real_np = None
            try:
                import numpy as real_np  # type: ignore[import-not-found]
                has_real_numpy = True
            except ImportError:
                pass

            class _StubFloatArray:
                def __init__(self, values: list[float]) -> None:
                    self.values = values
                    self.dtype = "float32"
                    self.shape = (len(values),)

                def astype(self, _dtype) -> "_StubFloatArray":
                    return self

                def __truediv__(self, scale: float) -> "_StubFloatArray":
                    return _StubFloatArray([v / float(scale) for v in self.values])

                def reshape(self, *_shape) -> "_StubFloatArray":
                    return self

                def mean(self, axis: int = 1) -> "_StubFloatArray":
                    return self

            patch_mods: dict[str, object] = {"faster_whisper": fw_mod}
            if not has_real_numpy:
                import struct as _struct

                np_stub = types.ModuleType("numpy")
                np_stub.float32 = "float32"

                def _frombuffer(buf: bytes, dtype: str = "<i2") -> _StubFloatArray:
                    vals = _struct.unpack(f"<{len(buf) // 2}h", buf)
                    return _StubFloatArray([float(v) for v in vals])

                np_stub.frombuffer = _frombuffer
                patch_mods["numpy"] = np_stub

            with (
                mock.patch.dict(sys.modules, patch_mods),
                mock.patch.object(mod, "_run_cmd", side_effect=_fake_run_cmd),
            ):
                with self.assertRaises(ValueError):
                    mod._load_wav_16k_float32(wav_24k)
                files, text = mod._export_and_verify_ct2(merged_dir, ct2_dir, wav_16k)

            self.assertEqual(files, [ct2_dir / "model.bin"])
            self.assertEqual(text, unicodedata.normalize("NFC", "আমি বাংলায় কথা বলি।"))
            self.assertEqual(len(captured_inputs), 1)
            captured = captured_inputs[0]
            if has_real_numpy:
                assert real_np is not None
                self.assertIsInstance(captured, real_np.ndarray)
                self.assertEqual(captured.dtype, real_np.float32)
                self.assertEqual(captured.shape, (1600,))
            else:
                self.assertEqual(getattr(captured, "dtype", None), "float32")
                self.assertEqual(getattr(captured, "shape", None), (1600,))


class TestShobdoV3DictateRuntimeAndCli(unittest.TestCase):
    def test_engine_dictate_dry_run_and_validation(self) -> None:
        from shobdo_v3 import HF_REPOS, ShobdoV3Engine

        eng = ShobdoV3Engine()
        with tempfile.TemporaryDirectory() as tmp:
            wav_in = write_wav(Path(tmp) / "dictate.wav", sample_rate=16000, n_frames=1600, amplitude=600)

            res_flag = eng.dictate(wav_in, model_tier="flagship", dry_run=True)
            self.assertEqual(res_flag["status"], "ok")
            self.assertTrue(res_flag["dry_run"])
            self.assertEqual(res_flag["model_tier"], "flagship")
            self.assertEqual(res_flag["backend"], "auto")
            self.assertEqual(res_flag["hf_repo"], HF_REPOS["asr"])
            self.assertIsNotNone(BANGLA_RE.search(res_flag["text"]))

            res_mob = eng.dictate(wav_in, model_tier="mobile", backend="faster-whisper", dry_run=True)
            self.assertEqual(res_mob["status"], "ok")
            self.assertTrue(res_mob["dry_run"])
            self.assertEqual(res_mob["model_tier"], "mobile")
            self.assertEqual(res_mob["backend"], "faster-whisper")
            self.assertEqual(res_mob["hf_repo"], HF_REPOS["asr_mobile"])
            self.assertEqual(res_mob["base_model"], "openai/whisper-small")
            self.assertIsNotNone(BANGLA_RE.search(res_mob["text"]))

            with self.assertRaises(ValueError):
                eng.dictate(wav_in, model_tier="unknown", dry_run=True)
            with self.assertRaises(ValueError):
                eng.dictate(wav_in, backend="invalid_backend", dry_run=True)
            with self.assertRaises(FileNotFoundError):
                eng.dictate(Path(tmp) / "missing.wav", dry_run=False)

    def test_engine_dictate_live_faster_whisper_and_transformers_fallback(self) -> None:
        from shobdo_v3 import HF_REPOS, ShobdoV3Engine

        eng = ShobdoV3Engine()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            wav_in = write_wav(tmp_dir / "voice.wav", sample_rate=16000, n_frames=1600, amplitude=700)
            snap_dir = tmp_dir / "snap"
            (snap_dir / "ct2-int8").mkdir(parents=True)
            (snap_dir / "ct2-int8" / "model.bin").write_bytes(b"ct2")

            seen_calls: list[dict[str, object]] = []

            class _FakeWhisperModel:
                def __init__(self, model_path: str, device: str = "cpu", compute_type: str = "int8") -> None:
                    seen_calls.append({"init": (model_path, device, compute_type)})

                def transcribe(self, audio_path: str, language: str = "bn", task: str = "transcribe", max_new_tokens: int = 440):
                    seen_calls.append({"transcribe": (audio_path, language, task, max_new_tokens)})
                    return [types.SimpleNamespace(text="বাংলায় ডিক্টেশন"), types.SimpleNamespace(text="সফল হয়েছে।")], None

            fw_mod = types.ModuleType("faster_whisper")
            fw_mod.WhisperModel = _FakeWhisperModel
            hf_mod = types.ModuleType("huggingface_hub")
            hf_mod.snapshot_download = lambda repo, **_kw: str(snap_dir)

            with mock.patch.dict(sys.modules, {"faster_whisper": fw_mod, "huggingface_hub": hf_mod}):
                res_fw = eng.dictate(wav_in, model_tier="mobile", backend="auto", dry_run=False)
            self.assertEqual(res_fw["backend"], "faster-whisper")
            self.assertEqual(res_fw["hf_repo"], HF_REPOS["asr_mobile"])
            self.assertEqual(res_fw["text"], unicodedata.normalize("NFC", "বাংলায় ডিক্টেশন সফল হয়েছে।"))
            self.assertEqual(seen_calls[1]["transcribe"][3], 440)

            # Missing faster_whisper cleanly falls back to self.transcribe when backend="auto"
            with mock.patch.dict(sys.modules, {"faster_whisper": None}):
                with mock.patch.object(
                    eng,
                    "transcribe",
                    return_value={
                        "status": "ok",
                        "dry_run": False,
                        "task": "asr",
                        "hf_repo": HF_REPOS["asr"],
                        "text": "ট্রান্সফরমার ফলব্যাক।",
                    },
                ) as mock_tr:
                    res_fb = eng.dictate(wav_in, model_tier="flagship", backend="auto", dry_run=False)
            mock_tr.assert_called_once_with(wav_in, dry_run=False, hf_repo=HF_REPOS["asr"])
            self.assertEqual(res_fb["backend"], "transformers")
            self.assertEqual(res_fb["model_tier"], "flagship")
            self.assertEqual(res_fb["text"], "ট্রান্সফরমার ফলব্যাক।")

    def test_cli_v3_dictate_help_and_dry_run(self) -> None:
        from shobdo.cli import main

        help_buf = io.StringIO()
        with contextlib.redirect_stdout(help_buf), self.assertRaises(SystemExit) as ctx:
            main(["v3", "dictate", "--help"])
        self.assertEqual(ctx.exception.code, 0)
        help_txt = help_buf.getvalue()
        self.assertIn("--model", help_txt)
        self.assertIn("--backend", help_txt)

        with tempfile.TemporaryDirectory() as tmp:
            wav_in = write_wav(Path(tmp) / "cli.wav", sample_rate=16000, n_frames=1600, amplitude=700)

            buf_json = io.StringIO()
            with contextlib.redirect_stdout(buf_json):
                main(["v3", "dictate", str(wav_in), "--model", "mobile", "--backend", "faster-whisper", "--dry-run", "--json"])
            parsed = strict_json_loads(buf_json.getvalue())
            self.assertEqual(parsed["status"], "ok")
            self.assertTrue(parsed["dry_run"])
            self.assertEqual(parsed["model_tier"], "mobile")
            self.assertEqual(parsed["backend"], "faster-whisper")
            self.assertEqual(parsed["hf_repo"], "muhib-karim/shobdo-v3-asr-mobile")
            self.assertIsNotNone(BANGLA_RE.search(parsed["text"]))

            buf_txt = io.StringIO()
            with contextlib.redirect_stdout(buf_txt):
                main(["v3", "dictate", str(wav_in), "--model", "flagship", "--dry-run"])
            self.assertIsNotNone(BANGLA_RE.search(buf_txt.getvalue()))


if __name__ == "__main__":
    unittest.main()
