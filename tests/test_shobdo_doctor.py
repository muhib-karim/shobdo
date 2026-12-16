"""Comprehensive tests for Shobdo CLI doctor, bench, and demo subcommands."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests._helpers import MODELS_DIR, assert_all_numbers_finite, strict_json_loads  # noqa: E402


def _mirror_models_dir_with_copy(dst: Path, copy_files: set[str]) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for src in MODELS_DIR.iterdir():
        if not src.is_file():
            continue
        target = dst / src.name
        shutil.copy2(src, target) if src.name in copy_files else os.symlink(src.resolve(), target)


class TestShobdoDoctor(unittest.TestCase):
    def test_run_doctor_live_web_models_full_integrity(self) -> None:
        from shobdo.doctor import V1_METADATA_FILES, V1_ONNX_SHARDS, format_doctor_report, run_doctor

        report = run_doctor(MODELS_DIR, verify_sha256=True, check_onnx_ops=True)
        assert_all_numbers_finite(report)
        self.assertEqual((report["integrity_ok"], report["all_models_present"], report["shobdo_version"],
                          report["model_schema_version"], report["python"]["supported"],
                          report["manifest"]["present"], report["manifest"]["valid_json"],
                          report["manifest"]["parity_ok"], report["manifest"]["drifts"]),
                         (True, True, "1.0.0", "2", True, True, True, True, []))
        self.assertIn(report["status"], ("healthy", "degraded"))
        self.assertGreaterEqual(report["system"]["cpu_count"], 1)

        s = report["summary"]
        self.assertEqual((s["onnx_total"], s["onnx_present"], s["onnx_passed"], s["onnx_sha256_passed"],
                          s["onnx_under_30mb_passed"], s["onnx_zero_conv_integer_passed"], s["metadata_total"],
                          s["metadata_present"], s["metadata_passed"], s["probes_total"], s["probes_passed"]),
                         (7, 7, 7, 7, 7, 7, 6, 6, 6, 5, 5))
        self.assertGreater(s["total_onnx_bytes"], 90_000_000)

        by_name = {a["file"]: a for a in report["artifacts"]}
        for fn in V1_ONNX_SHARDS:
            rec = by_name[fn]
            self.assertEqual((rec["status"], rec["exists"], rec["size_ok"], rec["under_30mb"], rec["sha256_ok"],
                              rec["sha256_status"], rec["conv_integer_count"], rec["zero_conv_integer"], rec["onnx_ok"]),
                             ("pass", True, True, True, True, "pass", 0, True, True))
            self.assertGreater(rec["op_count"], 0)
        for fn in V1_METADATA_FILES:
            rec = by_name[fn]
            self.assertEqual((rec["status"], rec["exists"], rec["size_ok"], rec["sha256_ok"], rec["json_valid"]),
                             ("pass", True, True, True, True))

        self.assertEqual([p["name"] for p in report["probes"]],
                         ["shobdo_norm.normalize_text", "shobdo_voice.text.word_to_phonemes",
                          "shobdo_voice.ssml.parse_ssml", "CalibratedRepairGuard.for_asr", "CalibratedRepairGuard.for_ocr"])
        self.assertTrue(all(p["status"] == "pass" for p in report["probes"]))

        formatted = format_doctor_report(report)
        self.assertNotIn("\u2014", formatted)
        for fn in V1_ONNX_SHARDS:
            self.assertIn(fn, formatted)
        self.assertIn("ONNX 7/7 PASS", formatted)

    def test_run_doctor_skip_sha256_and_onnx_ops(self) -> None:
        from shobdo.doctor import run_doctor

        report = run_doctor(MODELS_DIR, verify_sha256=False, check_onnx_ops=False)
        self.assertEqual((report["integrity_ok"], report["verify_sha256"], report["check_onnx_ops"]), (True, False, False))
        onnx_recs = [a for a in report["artifacts"] if a["kind"] == "onnx"]
        self.assertEqual(len(onnx_recs), 7)
        self.assertTrue(all(a["sha256_status"] == "skipped" and a["parser_backend"] == "skipped" and a["status"] == "pass" for a in onnx_recs))

    def test_run_doctor_tamper_detection_one_byte_flip_fails_closed(self) -> None:
        from shobdo.cli import main
        from shobdo.doctor import run_doctor

        target_onnx = "shobdo-read-det-int8.onnx"
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "models"
            _mirror_models_dir_with_copy(tdir, {target_onnx})
            corrupt = tdir / target_onnx
            raw = bytearray(corrupt.read_bytes())
            raw[-1] ^= 0x01
            corrupt.write_bytes(bytes(raw))

            report = run_doctor(tdir, verify_sha256=True, check_onnx_ops=True)
            rec = next(a for a in report["artifacts"] if a["file"] == target_onnx)
            self.assertEqual((report["status"], report["integrity_ok"], report["summary"]["onnx_sha256_passed"],
                              report["summary"]["onnx_passed"], rec["size_ok"], rec["sha256_ok"], rec["sha256_status"], rec["status"]),
                             ("error", False, 6, 6, True, False, "fail", "fail"))
            self.assertTrue(any(target_onnx in h for h in report["hints"]))

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), self.assertRaises(SystemExit) as ctx:
                main(["doctor", "--models-dir", str(tdir), "--json"])
            self.assertEqual(ctx.exception.code, 1)
            cli_payload = strict_json_loads(buf.getvalue())
            self.assertEqual((cli_payload["status"], cli_payload["integrity_ok"]), ("error", False))

    def test_run_doctor_tampered_metadata_missing_dir_and_empty_dir(self) -> None:
        from shobdo.doctor import run_doctor

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "models_meta"
            _mirror_models_dir_with_copy(tdir, {"shobdo-read-meta.json"})
            (tdir / "shobdo-read-meta.json").write_text("{not valid json", encoding="utf-8")
            rep_meta = run_doctor(tdir, verify_sha256=False, check_onnx_ops=False)
            mrec = next(a for a in rep_meta["artifacts"] if a["file"] == "shobdo-read-meta.json")
            self.assertEqual((rep_meta["status"], rep_meta["integrity_ok"], mrec["json_valid"], mrec["status"]), ("error", False, False, "fail"))

            rep_miss = run_doctor(Path(tmp) / "does_not_exist")
            self.assertEqual((rep_miss["status"], rep_miss["integrity_ok"]), ("error", False))
            self.assertTrue(any("does not exist" in h for h in rep_miss["hints"]))

            empty_dir = Path(tmp) / "empty_models"
            empty_dir.mkdir()
            rep_empty = run_doctor(empty_dir)
            self.assertEqual((rep_empty["status"], rep_empty["integrity_ok"], rep_empty["all_models_present"],
                              rep_empty["summary"]["onnx_present"], rep_empty["summary"]["probes_passed"]),
                             ("degraded", True, False, 0, 5))
            self.assertTrue(any("shobdo models --fetch" in h for h in rep_empty["hints"]))


class TestShobdoBenchmarkAndDemo(unittest.TestCase):
    def test_run_benchmark_zero_fabricated_metrics_when_ort_absent(self) -> None:
        from shobdo.doctor import format_benchmark_report, run_benchmark

        fake_env = {
            "shobdo_version": "1.0.0", "model_schema_version": "2",
            "python": {"version": "3.12.3", "implementation": "CPython", "executable": sys.executable, "supported": True},
            "system": {"platform": "Linux", "os": "Linux", "arch": "x86_64", "cpu_count": 2},
            "runtimes": {k: {"installed": False, "version": None, **({"providers": []} if k == "onnxruntime" else {})}
                         for k in ("onnxruntime", "numpy", "pillow", "soundfile", "onnx")},
        }
        with mock.patch("shobdo.doctor._inspect_environment", return_value=fake_env):
            report = run_benchmark(MODELS_DIR, threads=1, repeats=2, modalities=("voice", "sense", "ear", "read"))

        assert_all_numbers_finite(report)
        self.assertEqual((report["onnx_runtime"], report["threads"], report["repeats"]), ("not_installed", 1, 2))
        fe = report["frontends"]
        self.assertEqual((fe["shobdo_norm"]["status"], len(fe["shobdo_norm"]["latencies_ms"]),
                          fe["phonology_v2"]["status"], fe["repair_guard"]["status"], fe["ear_mel_frontend"]["status"],
                          fe["ear_mel_frontend"]["mean_ms"], fe["ear_mel_frontend"]["rtf"]),
                         ("ok", 2, "ok", "ok", "skipped", None, None))
        for k, rate_k in (("shobdo_norm", "chars_per_sec"), ("phonology_v2", "words_per_sec"), ("repair_guard", "checks_per_sec")):
            self.assertGreater(fe[k][rate_k], 0.0)
        for mod in ("voice", "sense", "ear", "read"):
            e = report["onnx_benchmarks"][mod]
            self.assertEqual((e["status"], e["reason"], e["mean_ms"], e["p50_ms"], e["rtf"], e["latencies_ms"]),
                             ("skipped", "onnxruntime_not_installed", None, None, None, []))

        formatted = format_benchmark_report(report)
        self.assertTrue("\u2014" not in formatted and "onnxruntime_not_installed" in formatted)
        with self.assertRaises(ValueError):
            run_benchmark(MODELS_DIR, repeats=1, modalities=("unknown_mod",))

    def test_run_benchmark_live_environment(self) -> None:
        from shobdo.doctor import run_benchmark

        report = run_benchmark(MODELS_DIR, threads=1, repeats=2)
        assert_all_numbers_finite(report)
        if importlib.util.find_spec("onnxruntime") is None:
            self.assertEqual(report["onnx_runtime"], "not_installed")
            for mod in ("voice", "sense", "ear", "read"):
                self.assertEqual((report["onnx_benchmarks"][mod]["mean_ms"], report["onnx_benchmarks"][mod]["rtf"]), (None, None))

    def test_run_demo_end_to_end(self) -> None:
        from shobdo.doctor import DEFAULT_DEMO_TEXT, format_demo_report, run_demo

        report = run_demo(MODELS_DIR, text=DEFAULT_DEMO_TEXT)
        assert_all_numbers_finite(report)
        self.assertEqual((report["input_text"], report["normalization"]["changed"]), (DEFAULT_DEMO_TEXT, True))
        self.assertTrue("পঁচিশ হাজার" in report["normalization"]["output"] and "পঞ্চম" in report["normalization"]["output"])

        ph, ssml = report["phonology_v2"], report["ssml_lite"]
        self.assertTrue(ph["symbol_count"] > 10 and ph["rules_triggered"] >= 1)
        self.assertEqual((ph["symbols"][0], ph["symbols"][-1], ssml["segment_count"],
                          ssml["segments"][1]["break_ms"], ssml["segments"][3]["phonemes"]),
                         ("<bos>", "<eos>", 4, 250, ["a", "f", "S", "o", "s"]))

        modes = {r["input"]: r["mode"] for r in report["sense_routing"]}
        for k, v in {"kal amar office e meeting ache": "<bn>", "আমার office-এ meeting আছে": "<mix>",
                     "আইজকা বাজারে যামু": "<dialect>", "আমি বাংলায় গান গাই।": "<fix>"}.items():
            self.assertEqual(modes[k], v)
        rg = report["repair_guard"]
        self.assertEqual((rg["asr_accept"]["accepted"], rg["asr_reject_loop"]["accepted"], rg["asr_reject_loop"]["reason"],
                          rg["ocr_accept"]["accepted"], rg["ocr_reject_script"]["accepted"], rg["ocr_reject_script"]["reason"],
                          rg["ocr_bypass"]["bypassed"], rg["ocr_bypass"]["reason"]),
                         (True, False, "degenerate_repetition", True, False, "spurious_script_switch", True, "high_confidence_bypass"))

        formatted = format_demo_report(report)
        self.assertNotIn("\u2014", formatted)
        self.assertTrue("[1. 10-Stage Bangla Normalization]" in formatted and "[5. CalibratedRepairGuard Decisions]" in formatted)


class TestShobdoCliIntegrationAndHygiene(unittest.TestCase):
    def test_cli_help_exits_zero_for_all_new_and_existing_subcommands(self) -> None:
        from shobdo import cli

        for argv in (["--help"], ["doctor", "--help"], ["bench", "--help"], ["demo", "--help"]):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), self.assertRaises(SystemExit) as ctx:
                cli.main(argv)
            self.assertEqual(ctx.exception.code, 0)
            self.assertNotIn("\u2014", buf.getvalue())

    def test_cli_subprocess_strict_finite_json_outputs(self) -> None:
        def _run_cli(*cli_args: str):
            return subprocess.run([sys.executable, "-c", "import sys; from shobdo.cli import main; main(sys.argv[1:])", *cli_args],
                                  cwd=str(REPO_ROOT), capture_output=True, text=True, check=False, timeout=30)

        p_doc = _run_cli("doctor", "--models-dir", str(MODELS_DIR), "--json")
        self.assertEqual(p_doc.returncode, 0, p_doc.stderr)
        doc_json = strict_json_loads(p_doc.stdout)
        assert_all_numbers_finite(doc_json)
        self.assertEqual((doc_json["integrity_ok"], doc_json["summary"]["onnx_sha256_passed"], doc_json["summary"]["onnx_zero_conv_integer_passed"]),
                         (True, 7, 7))

        p_bench = _run_cli("bench", "--models-dir", str(MODELS_DIR), "--threads", "1", "--repeats", "2", "--json")
        self.assertEqual(p_bench.returncode, 0, p_bench.stderr)
        b_json = strict_json_loads(p_bench.stdout)
        assert_all_numbers_finite(b_json)
        self.assertGreater(b_json["frontends"]["shobdo_norm"]["chars_per_sec"], 0.0)
        self.assertGreater(b_json["frontends"]["phonology_v2"]["words_per_sec"], 0.0)

        custom_txt = "বাংলাদেশে ৫ম মেলা এবং ২৫,০০০ টাকা।"
        p_demo = _run_cli("demo", "--models-dir", str(MODELS_DIR), "--text", custom_txt, "--json")
        self.assertEqual(p_demo.returncode, 0, p_demo.stderr)
        d_json = strict_json_loads(p_demo.stdout)
        assert_all_numbers_finite(d_json)
        self.assertEqual(d_json["input_text"], custom_txt)
        self.assertIn("পঞ্চম", d_json["normalization"]["output"])

        p_ver = _run_cli("bench", "verify")
        self.assertEqual(p_ver.returncode, 0, p_ver.stderr)
        v_json = strict_json_loads(p_ver.stdout)
        self.assertTrue(v_json.get("ok") or v_json.get("verified") is not False)

    def test_zero_em_dashes_in_owned_files(self) -> None:
        for rel in ("shobdo/doctor.py", "shobdo/cli.py", "tests/test_shobdo_doctor.py"):
            self.assertNotIn("\u2014", (REPO_ROOT / rel).read_text(encoding="utf-8"), rel)


if __name__ == "__main__":
    unittest.main()
