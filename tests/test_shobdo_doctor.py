"""Comprehensive tests for Shobdo CLI doctor, bench, and demo subcommands."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "web" / "models"


def _strict_json_loads(raw: str) -> dict:
    def _reject_non_finite(token: str) -> None:
        raise ValueError(f"Non-finite JSON constant not allowed: {token!r}")

    parsed = json.loads(raw, parse_constant=_reject_non_finite)
    if not isinstance(parsed, dict):
        raise AssertionError(f"Expected JSON object, got {type(parsed).__name__}")
    # Also ensure round-trip serialization succeeds with allow_nan=False
    json.dumps(parsed, allow_nan=False)
    return parsed


def _assert_all_numbers_finite(obj: object, path: str = "root") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise AssertionError(f"Non-finite float at {path}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_numbers_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_numbers_finite(v, f"{path}[{i}]")


def _mirror_models_dir_with_copy(dst: Path, copy_files: set[str]) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for src in MODELS_DIR.iterdir():
        if not src.is_file():
            continue
        target = dst / src.name
        if src.name in copy_files:
            shutil.copy2(src, target)
        else:
            os.symlink(src.resolve(), target)


class TestShobdoDoctor(unittest.TestCase):
    def test_run_doctor_live_web_models_full_integrity(self) -> None:
        from shobdo.doctor import V1_METADATA_FILES, V1_ONNX_SHARDS, format_doctor_report, run_doctor

        report = run_doctor(MODELS_DIR, verify_sha256=True, check_onnx_ops=True)
        _assert_all_numbers_finite(report)

        self.assertTrue(report["integrity_ok"])
        self.assertTrue(report["all_models_present"])
        self.assertIn(report["status"], ("healthy", "degraded"))
        self.assertEqual(report["shobdo_version"], "1.0.0")
        self.assertEqual(report["model_schema_version"], "2")
        self.assertTrue(report["python"]["supported"])
        self.assertGreaterEqual(report["system"]["cpu_count"], 1)

        # Manifest parity against shobdo/registry.v2.json
        self.assertTrue(report["manifest"]["present"])
        self.assertTrue(report["manifest"]["valid_json"])
        self.assertTrue(report["manifest"]["parity_ok"])
        self.assertEqual(report["manifest"]["drifts"], [])

        # All 7 v1.0.0 ONNX shards + 6 metadata JSONs must pass every gate
        summ = report["summary"]
        self.assertEqual(summ["onnx_total"], 7)
        self.assertEqual(summ["onnx_present"], 7)
        self.assertEqual(summ["onnx_passed"], 7)
        self.assertEqual(summ["onnx_sha256_passed"], 7)
        self.assertEqual(summ["onnx_under_30mb_passed"], 7)
        self.assertEqual(summ["onnx_zero_conv_integer_passed"], 7)
        self.assertEqual(summ["metadata_total"], 6)
        self.assertEqual(summ["metadata_present"], 6)
        self.assertEqual(summ["metadata_passed"], 6)
        self.assertGreater(summ["total_onnx_bytes"], 90_000_000)

        by_name = {a["file"]: a for a in report["artifacts"]}
        for fname in V1_ONNX_SHARDS:
            rec = by_name[fname]
            self.assertEqual(rec["status"], "pass", f"ONNX shard failed: {rec}")
            self.assertTrue(rec["exists"])
            self.assertTrue(rec["size_ok"])
            self.assertTrue(rec["under_30mb"])
            self.assertTrue(rec["sha256_ok"])
            self.assertEqual(rec["sha256_status"], "pass")
            self.assertEqual(rec["conv_integer_count"], 0)
            self.assertTrue(rec["zero_conv_integer"])
            self.assertGreater(rec["op_count"], 0)
            self.assertTrue(rec["onnx_ok"])

        for fname in V1_METADATA_FILES:
            rec = by_name[fname]
            self.assertEqual(rec["status"], "pass", f"Metadata file failed: {rec}")
            self.assertTrue(rec["exists"])
            self.assertTrue(rec["size_ok"])
            self.assertTrue(rec["sha256_ok"])
            self.assertTrue(rec["json_valid"])

        # All 5 zero-dep deterministic probes must pass
        self.assertEqual(summ["probes_total"], 5)
        self.assertEqual(summ["probes_passed"], 5)
        probe_names = [p["name"] for p in report["probes"]]
        self.assertEqual(
            probe_names,
            [
                "shobdo_norm.normalize_text",
                "shobdo_voice.text.word_to_phonemes",
                "shobdo_voice.ssml.parse_ssml",
                "CalibratedRepairGuard.for_asr",
                "CalibratedRepairGuard.for_ocr",
            ],
        )
        self.assertTrue(all(p["status"] == "pass" for p in report["probes"]))

        # Formatter produces clean ASCII table with zero em-dashes
        formatted = format_doctor_report(report)
        self.assertNotIn("\u2014", formatted)
        for fname in V1_ONNX_SHARDS:
            self.assertIn(fname, formatted)
        self.assertIn("ONNX 7/7 PASS", formatted)

    def test_run_doctor_skip_sha256_and_onnx_ops(self) -> None:
        from shobdo.doctor import run_doctor

        report = run_doctor(MODELS_DIR, verify_sha256=False, check_onnx_ops=False)
        self.assertTrue(report["integrity_ok"])
        self.assertFalse(report["verify_sha256"])
        self.assertFalse(report["check_onnx_ops"])
        onnx_recs = [a for a in report["artifacts"] if a["kind"] == "onnx"]
        self.assertEqual(len(onnx_recs), 7)
        self.assertTrue(all(a["sha256_status"] == "skipped" for a in onnx_recs))
        self.assertTrue(all(a["parser_backend"] == "skipped" for a in onnx_recs))
        self.assertTrue(all(a["status"] == "pass" for a in onnx_recs))

    def test_run_doctor_tamper_detection_one_byte_flip_fails_closed(self) -> None:
        from shobdo.cli import main
        from shobdo.doctor import run_doctor

        target_onnx = "shobdo-read-det-int8.onnx"
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "models"
            _mirror_models_dir_with_copy(tdir, {target_onnx})
            corrupt_path = tdir / target_onnx
            raw = bytearray(corrupt_path.read_bytes())
            # Flip 1 byte in the payload while preserving exact byte length
            raw[-1] ^= 0x01
            corrupt_path.write_bytes(bytes(raw))

            report = run_doctor(tdir, verify_sha256=True, check_onnx_ops=True)
            self.assertEqual(report["status"], "error")
            self.assertFalse(report["integrity_ok"])
            self.assertEqual(report["summary"]["onnx_sha256_passed"], 6)
            self.assertEqual(report["summary"]["onnx_passed"], 6)

            rec = next(a for a in report["artifacts"] if a["file"] == target_onnx)
            self.assertTrue(rec["size_ok"])
            self.assertFalse(rec["sha256_ok"])
            self.assertEqual(rec["sha256_status"], "fail")
            self.assertEqual(rec["status"], "fail")
            self.assertTrue(any(target_onnx in h for h in report["hints"]))

            # CLI must exit non-zero (fail closed) while still emitting valid JSON
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                with self.assertRaises(SystemExit) as ctx:
                    main(["doctor", "--models-dir", str(tdir), "--json"])
            self.assertEqual(ctx.exception.code, 1)
            cli_payload = _strict_json_loads(buf.getvalue())
            self.assertEqual(cli_payload["status"], "error")
            self.assertFalse(cli_payload["integrity_ok"])

    def test_run_doctor_tampered_metadata_missing_dir_and_empty_dir(self) -> None:
        from shobdo.doctor import run_doctor

        # 1. Corrupted metadata JSON fails closed even without SHA-256
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "models_meta"
            _mirror_models_dir_with_copy(tdir, {"shobdo-read-meta.json"})
            (tdir / "shobdo-read-meta.json").write_text("{not valid json", encoding="utf-8")

            rep_meta = run_doctor(tdir, verify_sha256=False, check_onnx_ops=False)
            self.assertEqual(rep_meta["status"], "error")
            self.assertFalse(rep_meta["integrity_ok"])
            meta_rec = next(a for a in rep_meta["artifacts"] if a["file"] == "shobdo-read-meta.json")
            self.assertFalse(meta_rec["json_valid"])
            self.assertEqual(meta_rec["status"], "fail")

            # 2. Explicit nonexistent models_dir fails closed with error status
            missing_dir = Path(tmp) / "does_not_exist"
            rep_missing = run_doctor(missing_dir)
            self.assertEqual(rep_missing["status"], "error")
            self.assertFalse(rep_missing["integrity_ok"])
            self.assertTrue(any("does not exist" in h for h in rep_missing["hints"]))

            # 3. Existing empty directory reports degraded (not crashed) with fetch hint
            empty_dir = Path(tmp) / "empty_models"
            empty_dir.mkdir()
            rep_empty = run_doctor(empty_dir)
            self.assertEqual(rep_empty["status"], "degraded")
            self.assertTrue(rep_empty["integrity_ok"])
            self.assertFalse(rep_empty["all_models_present"])
            self.assertEqual(rep_empty["summary"]["onnx_present"], 0)
            self.assertEqual(rep_empty["summary"]["probes_passed"], 5)
            self.assertTrue(any("shobdo models --fetch" in h for h in rep_empty["hints"]))


class TestShobdoBenchmarkAndDemo(unittest.TestCase):
    def test_run_benchmark_zero_fabricated_metrics_when_ort_absent(self) -> None:
        from shobdo.doctor import format_benchmark_report, run_benchmark

        # Always test the ORT-absent path deterministically (even if ORT is installed in some CI envs)
        fake_env = {
            "shobdo_version": "1.0.0",
            "model_schema_version": "2",
            "python": {"version": "3.12.3", "implementation": "CPython", "executable": sys.executable, "supported": True},
            "system": {"platform": "Linux", "os": "Linux", "arch": "x86_64", "cpu_count": 2},
            "runtimes": {
                "onnxruntime": {"installed": False, "version": None, "providers": []},
                "numpy": {"installed": False, "version": None},
                "pillow": {"installed": False, "version": None},
                "soundfile": {"installed": False, "version": None},
                "onnx": {"installed": False, "version": None},
            },
        }
        with mock.patch("shobdo.doctor._inspect_environment", return_value=fake_env):
            report = run_benchmark(MODELS_DIR, threads=1, repeats=2, modalities=("voice", "sense", "ear", "read"))

        _assert_all_numbers_finite(report)
        self.assertEqual(report["onnx_runtime"], "not_installed")
        self.assertEqual(report["threads"], 1)
        self.assertEqual(report["repeats"], 2)

        fe = report["frontends"]
        self.assertEqual(fe["shobdo_norm"]["status"], "ok")
        self.assertGreater(fe["shobdo_norm"]["chars_per_sec"], 0.0)
        self.assertEqual(len(fe["shobdo_norm"]["latencies_ms"]), 2)

        self.assertEqual(fe["phonology_v2"]["status"], "ok")
        self.assertGreater(fe["phonology_v2"]["words_per_sec"], 0.0)

        self.assertEqual(fe["repair_guard"]["status"], "ok")
        self.assertGreater(fe["repair_guard"]["checks_per_sec"], 0.0)

        self.assertEqual(fe["ear_mel_frontend"]["status"], "skipped")
        self.assertIsNone(fe["ear_mel_frontend"]["mean_ms"])
        self.assertIsNone(fe["ear_mel_frontend"]["rtf"])

        for mod in ("voice", "sense", "ear", "read"):
            entry = report["onnx_benchmarks"][mod]
            self.assertEqual(entry["status"], "skipped")
            self.assertEqual(entry["reason"], "onnxruntime_not_installed")
            self.assertIsNone(entry["mean_ms"])
            self.assertIsNone(entry["p50_ms"])
            self.assertIsNone(entry["rtf"])
            self.assertEqual(entry["latencies_ms"], [])

        formatted = format_benchmark_report(report)
        self.assertNotIn("\u2014", formatted)
        self.assertIn("onnxruntime_not_installed", formatted)

        # Unknown modality fails loudly
        with self.assertRaises(ValueError):
            run_benchmark(MODELS_DIR, repeats=1, modalities=("unknown_mod",))

    def test_run_benchmark_live_environment(self) -> None:
        from shobdo.doctor import run_benchmark

        report = run_benchmark(MODELS_DIR, threads=1, repeats=2)
        _assert_all_numbers_finite(report)
        if importlib.util.find_spec("onnxruntime") is None:
            self.assertEqual(report["onnx_runtime"], "not_installed")
            for mod in ("voice", "sense", "ear", "read"):
                self.assertIsNone(report["onnx_benchmarks"][mod]["mean_ms"])
                self.assertIsNone(report["onnx_benchmarks"][mod]["rtf"])

    def test_run_demo_end_to_end(self) -> None:
        from shobdo.doctor import DEFAULT_DEMO_TEXT, format_demo_report, run_demo

        report = run_demo(MODELS_DIR, text=DEFAULT_DEMO_TEXT)
        _assert_all_numbers_finite(report)
        self.assertEqual(report["input_text"], DEFAULT_DEMO_TEXT)
        self.assertTrue(report["normalization"]["changed"])
        self.assertIn("পঁচিশ হাজার", report["normalization"]["output"])
        self.assertIn("পঞ্চম", report["normalization"]["output"])

        ph = report["phonology_v2"]
        self.assertGreater(ph["symbol_count"], 10)
        self.assertGreaterEqual(ph["rules_triggered"], 1)
        self.assertEqual(ph["symbols"][0], "<bos>")
        self.assertEqual(ph["symbols"][-1], "<eos>")

        ssml = report["ssml_lite"]
        self.assertEqual(ssml["segment_count"], 4)
        self.assertEqual(ssml["segments"][1]["break_ms"], 250)
        self.assertEqual(ssml["segments"][3]["phonemes"], ["a", "f", "S", "o", "s"])

        modes = {r["input"]: r["mode"] for r in report["sense_routing"]}
        self.assertEqual(modes["kal amar office e meeting ache"], "<bn>")
        self.assertEqual(modes["আমার office-এ meeting আছে"], "<mix>")
        self.assertEqual(modes["আইজকা বাজারে যামু"], "<dialect>")
        self.assertEqual(modes["আমি বাংলায় গান গাই।"], "<fix>")

        rg = report["repair_guard"]
        self.assertTrue(rg["asr_accept"]["accepted"])
        self.assertFalse(rg["asr_reject_loop"]["accepted"])
        self.assertEqual(rg["asr_reject_loop"]["reason"], "degenerate_repetition")
        self.assertTrue(rg["ocr_accept"]["accepted"])
        self.assertFalse(rg["ocr_reject_script"]["accepted"])
        self.assertEqual(rg["ocr_reject_script"]["reason"], "spurious_script_switch")
        self.assertTrue(rg["ocr_bypass"]["bypassed"])
        self.assertEqual(rg["ocr_bypass"]["reason"], "high_confidence_bypass")

        formatted = format_demo_report(report)
        self.assertNotIn("\u2014", formatted)
        self.assertIn("[1. 10-Stage Bangla Normalization]", formatted)
        self.assertIn("[5. CalibratedRepairGuard Decisions]", formatted)


class TestShobdoCliIntegrationAndHygiene(unittest.TestCase):
    def test_cli_help_exits_zero_for_all_new_and_existing_subcommands(self) -> None:
        from shobdo import cli

        for argv in (
            ["--help"],
            ["doctor", "--help"],
            ["bench", "--help"],
            ["demo", "--help"],
        ):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                with self.assertRaises(SystemExit) as ctx:
                    cli.main(argv)
            self.assertEqual(ctx.exception.code, 0, f"Failed --help for argv={argv!r}")
            self.assertNotIn("\u2014", buf.getvalue())

    def test_cli_subprocess_strict_finite_json_outputs(self) -> None:
        def _run_cli(*cli_args: str) -> subprocess.CompletedProcess[str]:
            cmd = [
                sys.executable,
                "-c",
                "import sys; from shobdo.cli import main; main(sys.argv[1:])",
                *cli_args,
            ]
            return subprocess.run(
                cmd,
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )

        # 1. shobdo doctor --json
        p_doc = _run_cli("doctor", "--models-dir", str(MODELS_DIR), "--json")
        self.assertEqual(p_doc.returncode, 0, f"stderr={p_doc.stderr}")
        doc_json = _strict_json_loads(p_doc.stdout)
        _assert_all_numbers_finite(doc_json)
        self.assertTrue(doc_json["integrity_ok"])
        self.assertEqual(doc_json["summary"]["onnx_sha256_passed"], 7)
        self.assertEqual(doc_json["summary"]["onnx_zero_conv_integer_passed"], 7)

        # 2. shobdo bench --json
        p_bench = _run_cli("bench", "--models-dir", str(MODELS_DIR), "--threads", "1", "--repeats", "2", "--json")
        self.assertEqual(p_bench.returncode, 0, f"stderr={p_bench.stderr}")
        bench_json = _strict_json_loads(p_bench.stdout)
        _assert_all_numbers_finite(bench_json)
        self.assertGreater(bench_json["frontends"]["shobdo_norm"]["chars_per_sec"], 0.0)
        self.assertGreater(bench_json["frontends"]["phonology_v2"]["words_per_sec"], 0.0)

        # 3. shobdo demo --json --text ...
        custom_txt = "বাংলাদেশে ৫ম মেলা এবং ২৫,০০০ টাকা।"
        p_demo = _run_cli("demo", "--models-dir", str(MODELS_DIR), "--text", custom_txt, "--json")
        self.assertEqual(p_demo.returncode, 0, f"stderr={p_demo.stderr}")
        demo_json = _strict_json_loads(p_demo.stdout)
        _assert_all_numbers_finite(demo_json)
        self.assertEqual(demo_json["input_text"], custom_txt)
        self.assertIn("পঞ্চম", demo_json["normalization"]["output"])

        # 4. Backward-compatible pass-through: shobdo bench verify
        p_verify = _run_cli("bench", "verify")
        self.assertEqual(p_verify.returncode, 0, f"stderr={p_verify.stderr}")
        verify_json = _strict_json_loads(p_verify.stdout)
        self.assertTrue(verify_json.get("ok") or verify_json.get("verified") is not False)

    def test_zero_em_dashes_in_owned_files(self) -> None:
        for rel in ("shobdo/doctor.py", "shobdo/cli.py", "tests/test_shobdo_doctor.py"):
            content = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("\u2014", content, f"Found forbidden em-dash in {rel}")


if __name__ == "__main__":
    unittest.main()
