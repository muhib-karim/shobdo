"""Comprehensive unit tests for EXP-SOTA-001 (scripts/colab_exp_sota_baselines.py) and eval_only provenance."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import colab_exp_sota_baselines as sota  # noqa: E402
from scripts.verify_provenance import verify_registry_and_ast  # noqa: E402

SCRIPT_PATH = REPO_ROOT / "scripts" / "colab_exp_sota_baselines.py"
REGISTRY_PATH = REPO_ROOT / "data" / "provenance_registry.json"
TEST_PATH = Path(__file__).resolve()


def _strict_json_load(path: Path) -> dict:
    def _reject(token: str) -> None:
        raise ValueError(f"Non-finite JSON constant in {path}: {token!r}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject)


class TestProvenanceAndGovernance(unittest.TestCase):
    def test_verify_provenance_zero_violations(self) -> None:
        res = verify_registry_and_ast(REPO_ROOT)
        self.assertEqual(res["violations"], [], f"Provenance violations: {res['violations']}")
        self.assertGreaterEqual(res["entries"], 38)
        self.assertGreaterEqual(res["blocked_count"], 20)

    def test_eval_only_baselines_registered_and_blocked_sources_intact(self) -> None:
        reg = _strict_json_load(REGISTRY_PATH)
        blocked = set(reg["blocked_sources"])
        for must_block in ("csebuetnlp/banglat5", "openslr.org/53", "facebook/nllb-200"):
            self.assertIn(must_block, blocked)

        by_id = {e["id"]: e for e in reg["entries"]}
        expected_eval_only = {
            "openai/whisper-tiny": "Apache-2.0",
            "openai/whisper-base": "Apache-2.0",
            "openai/whisper-small": "Apache-2.0",
            "facebook/mms-tts-ben": "CC-BY-NC-4.0",
        }
        for mid, expected_spdx in expected_eval_only.items():
            self.assertIn(mid, by_id, f"Missing eval_only entry {mid!r}")
            ent = by_id[mid]
            self.assertEqual(ent["kind"], "eval_only")
            self.assertEqual(ent["spdx"], expected_spdx)
            self.assertFalse(ent["distillation_ok"])

        report = sota.verify_sota_provenance(REGISTRY_PATH)
        self.assertTrue(report["ok"])
        self.assertEqual(report["violations"], [])
        self.assertEqual(report["verified_count"], len(sota.REQUIRED_PROVENANCE_SOURCES))

    def test_verify_sota_provenance_fails_closed_on_tampering(self) -> None:
        reg = _strict_json_load(REGISTRY_PATH)
        with tempfile.TemporaryDirectory() as tmp:
            bad_reg = json.loads(json.dumps(reg))
            for ent in bad_reg["entries"]:
                if ent["id"] == "facebook/mms-tts-ben":
                    ent["distillation_ok"] = True
            p = Path(tmp) / "bad_prov.json"
            p.write_text(json.dumps(bad_reg), encoding="utf-8")
            with self.assertRaises(ValueError):
                sota.verify_sota_provenance(p)

            missing_reg = json.loads(json.dumps(reg))
            missing_reg["entries"] = [e for e in missing_reg["entries"] if e["id"] != "openai/whisper-small"]
            p2 = Path(tmp) / "missing_prov.json"
            p2.write_text(json.dumps(missing_reg), encoding="utf-8")
            with self.assertRaises(ValueError):
                sota.verify_sota_provenance(p2)

    def test_zero_em_dashes_in_owned_files(self) -> None:
        em_dash = chr(0x2014)
        for p in (REGISTRY_PATH, SCRIPT_PATH, TEST_PATH):
            raw = p.read_text(encoding="utf-8")
            self.assertNotIn(em_dash, raw, f"Unexpected Unicode em-dash found in {p}")

    def test_zero_top_level_heavy_imports(self) -> None:
        heavy = {
            "torch",
            "onnxruntime",
            "numpy",
            "scipy",
            "transformers",
            "easyocr",
            "pyarrow",
            "soundfile",
            "PIL",
            "huggingface_hub",
        }
        tree = ast.parse(SCRIPT_PATH.read_text(encoding="utf-8"), filename=str(SCRIPT_PATH))
        top_imports: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_imports.add(node.module.split(".")[0])
        self.assertEqual(top_imports & heavy, set(), f"Found heavy top-level imports: {top_imports & heavy}")


class TestSNRNoiseInjection(unittest.TestCase):
    def _sine_wave(self, n: int = 3200, freq_hz: float = 440.0, sr: int = 16000) -> list[float]:
        return [0.45 * math.sin(2.0 * math.pi * freq_hz * i / float(sr)) for i in range(n)]

    def test_clean_passthrough_and_non_mutation(self) -> None:
        wav = self._sine_wave(400)
        orig = list(wav)
        for tag in ("clean", "CLEAN", None):
            out = sota.add_noise_at_snr_db(wav, tag, seed=123)
            self.assertEqual(out, orig)
            self.assertIsNot(out, wav)
        self.assertEqual(wav, orig)

    def test_exact_snr_accuracy_pure_python_pink_and_white(self) -> None:
        wav = self._sine_wave(4000)
        for noise_type in ("pink", "white"):
            for target_db in (20, 10, 5, 0, -5):
                noisy = sota.add_noise_at_snr_db(wav, target_db, seed=20261209, noise_type=noise_type)
                self.assertEqual(len(noisy), len(wav))
                self.assertTrue(all(math.isfinite(x) for x in noisy))
                measured = sota.measure_snr_db(wav, noisy)
                self.assertAlmostEqual(
                    measured,
                    float(target_db),
                    places=4,
                    msg=f"SNR mismatch for noise_type={noise_type}, target={target_db} dB",
                )

    def test_determinism_and_seed_sensitivity(self) -> None:
        wav = self._sine_wave(1000)
        a = sota.add_noise_at_snr_db(wav, 10, seed=42, noise_type="pink")
        b = sota.add_noise_at_snr_db(wav, 10, seed=42, noise_type="pink")
        c = sota.add_noise_at_snr_db(wav, 10, seed=43, noise_type="pink")
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertAlmostEqual(sota.measure_snr_db(wav, c), 10.0, places=4)

    def test_edge_cases_and_validation(self) -> None:
        self.assertEqual(sota.add_noise_at_snr_db([], 10, seed=1), [])
        zeros = [0.0] * 128
        self.assertEqual(sota.add_noise_at_snr_db(zeros, 10, seed=1), zeros)
        with self.assertRaises(ValueError):
            sota.add_noise_at_snr_db([0.1, -0.1], 10, seed=1, noise_type="brown")
        with self.assertRaises(ValueError):
            sota.add_noise_at_snr_db([0.1, -0.1], float("nan"), seed=1)
        with self.assertRaises(ValueError):
            sota.add_noise_at_snr_db([0.1, -0.1], float("inf"), seed=1)

    def test_numpy_fast_path_if_installed(self) -> None:
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed in environment")
        wav = np.asarray(self._sine_wave(4000), dtype=np.float32)
        for noise_type in ("pink", "white"):
            for target_db in (20, 10, 5, 0):
                noisy = sota.add_noise_at_snr_db(wav, target_db, seed=777, noise_type=noise_type)
                self.assertEqual(noisy.dtype, np.float32)
                self.assertEqual(noisy.shape, wav.shape)
                measured = sota.measure_snr_db(wav, noisy)
                self.assertAlmostEqual(measured, float(target_db), places=3)


class TestMetricsStatsAndPareto(unittest.TestCase):
    def test_bengali_normalization_and_scoring(self) -> None:
        # Decomposed nukta collapses cleanly to canonical precomposed Bengali letters (U+09DC/U+09DD/U+09DF)
        self.assertEqual(sota.normalize_bn_nfc("বা\u09a1\u09bcি"), "বা\u09dcি")
        self.assertEqual(sota.normalize_bn_nfc("আষা\u09a2\u09bc"), "আষা\u09dd")
        self.assertEqual(sota.normalize_bn_nfc("বাংলা\u09af\u09bc"), "বাংলা\u09df")
        self.assertEqual(sota.normalize_asr_text("আমি বাংলায় গান গাই।"), "আমি বাংলা\u09df গান গাই")

        refs = ["আমি বাংলায় গান গাই।", "আজ সকালে ট্রেন ছেড়েছে।"]
        hyps = ["আমি বাংলায় গান গাই", "আজ সকালে ট্রেন ছেড়েছে"]
        asr_sc = sota.score_text_predictions(refs, hyps, mode="asr")
        self.assertEqual(asr_sc["cer_pct"], 0.0)
        self.assertEqual(asr_sc["wer_pct"], 0.0)
        self.assertEqual(asr_sc["exact_pct"], 100.0)

        # OCR preserves punctuation, so missing danda is counted
        ocr_sc = sota.score_text_predictions(refs, hyps, mode="ocr")
        self.assertGreater(ocr_sc["cer_pct"], 0.0)
        self.assertEqual(ocr_sc["exact_pct"], 0.0)

        # TTS computes PER using shobdo_voice.text.phonemize
        tts_sc = sota.score_text_predictions(refs, hyps, mode="tts", compute_per=True)
        self.assertEqual(tts_sc["per_pct"], 0.0)
        self.assertEqual(len(tts_sc["per_item_per_pct"]), 2)

    def test_paired_bootstrap_and_permutation_significance(self) -> None:
        shobdo_items = {"per_item_cer_pct": [2.0, 3.0, 2.5, 4.0, 3.5, 2.0, 3.0, 2.5, 3.0, 2.0]}
        weak_base = {"per_item_cer_pct": [25.0, 30.0, 28.0, 35.0, 29.0, 26.0, 31.0, 27.0, 33.0, 24.0]}
        cmp_res = sota.compute_paired_comparison(shobdo_items, weak_base, metrics=("cer",), n_resamples=1000, seed=42)
        cer_st = cmp_res["cer"]
        self.assertEqual(cer_st["n"], 10)
        self.assertEqual(cer_st["n_resamples"], 1000)
        self.assertLess(cer_st["diff_mean"], -20.0)
        self.assertLess(cer_st["ci_high"], 0.0)
        self.assertLessEqual(cer_st["ci_low"], cer_st["ci_high"])
        self.assertLess(cer_st["p_value"], 0.01)

        tie = sota.compute_paired_comparison(shobdo_items, shobdo_items, metrics=("cer",), n_resamples=1000, seed=42)
        self.assertEqual(tie["cer"]["diff_mean"], 0.0)
        self.assertEqual(tie["cer"]["p_value"], 1.0)

    def test_pareto_efficiency_and_dominance(self) -> None:
        # Shobdo Ear (23.31 MB, RTF 0.03, CER 8.5%) vs Whisper-Small (967 MB, RTF 0.90, CER 25.0%)
        dom = sota.compute_pareto_efficiency(
            shobdo_disk_mb=23.31,
            shobdo_speed_metric=0.03,
            shobdo_err_pct=8.5,
            baseline_disk_mb=967.0,
            baseline_speed_metric=0.90,
            baseline_err_pct=25.0,
        )
        self.assertAlmostEqual(dom["size_ratio_vs_shobdo"], 41.48, places=2)
        self.assertAlmostEqual(dom["cpu_speedup_vs_shobdo"], 30.0, places=2)
        self.assertTrue(dom["pareto_dominated_by_shobdo"])

        # Teacher ceiling with LOWER CER is NOT dominated by Shobdo
        ceiling = sota.compute_pareto_efficiency(
            shobdo_disk_mb=23.31,
            shobdo_speed_metric=0.03,
            shobdo_err_pct=8.5,
            baseline_disk_mb=1620.0,
            baseline_speed_metric=2.40,
            baseline_err_pct=4.0,
        )
        self.assertFalse(ceiling["pareto_dominated_by_shobdo"])

        # Anchor row itself is never dominated by itself
        anc = sota.compute_pareto_efficiency(
            shobdo_disk_mb=23.31,
            shobdo_speed_metric=0.03,
            shobdo_err_pct=8.5,
            baseline_disk_mb=23.31,
            baseline_speed_metric=0.03,
            baseline_err_pct=8.5,
            is_anchor=True,
        )
        self.assertEqual(anc["size_ratio_vs_shobdo"], 1.0)
        self.assertEqual(anc["cpu_speedup_vs_shobdo"], 1.0)
        self.assertFalse(anc["pareto_dominated_by_shobdo"])

        # 3D Pareto frontier excludes skipped entries
        pf = sota.compute_split_pareto_frontier(
            {
                "shobdo": {"status": "ok", "disk_mb": 23.31, "cpu_1t_rtf": 0.03, "cer_pct": 8.5},
                "whisper_small": {"status": "ok", "disk_mb": 967.0, "cpu_1t_rtf": 0.90, "cer_pct": 25.0},
                "whisper_turbo": {"status": "ok", "disk_mb": 1620.0, "cpu_1t_rtf": 2.40, "cer_pct": 4.0},
                "missing_mod": {"status": "skipped"},
            },
            speed_key="cpu_1t_rtf",
            error_key="cer_pct",
        )
        self.assertEqual(set(pf["frontier_ids"]), {"shobdo", "whisper_turbo"})
        self.assertEqual(pf["dominated_ids"], ["whisper_small"])

    def test_sanitize_json_finite_and_validator_rejects_bad_payloads(self) -> None:
        cleaned = sota.sanitize_json_finite({"a": float("nan"), "b": float("inf"), "c": -0.0, "d": Path("/tmp/x")})
        self.assertIsNone(cleaned["a"])
        self.assertIsNone(cleaned["b"])
        self.assertEqual(cleaned["c"], 0.0)
        self.assertEqual(cleaned["d"], "/tmp/x")
        json.dumps(cleaned, allow_nan=False)

        errs = sota.validate_sota_baselines_payload({"experiment_id": "WRONG", "dry_run": True, "data_provenance": "live_measured_head_to_head"})
        self.assertTrue(len(errs) >= 3)


class TestCLIDryRunEndToEnd(unittest.TestCase):
    def test_cli_defaults_and_task_parser(self) -> None:
        args = sota.build_parser().parse_args([])
        self.assertEqual(args.models_dir, Path("web/models"))
        self.assertEqual(args.out_dir, Path("/content/shobdo/out"))
        self.assertEqual(args.work_dir, Path("/content/shobdo/sota_work"))
        self.assertEqual(args.tasks, "asr,snr,ocr,tts")
        self.assertEqual(args.n_asr, 100)
        self.assertEqual(args.n_snr, 40)
        self.assertEqual(args.n_ocr, 100)
        self.assertEqual(args.n_tts, 40)
        self.assertEqual(args.seed, 20261209)
        self.assertFalse(args.dry_run)

        self.assertEqual(sota.parse_tasks_arg("asr, tts, asr"), ["asr", "tts"])
        with self.assertRaises(ValueError):
            sota.parse_tasks_arg("asr,invalid_task")

    def test_dry_run_full_schema_and_determinism(self) -> None:
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            rc1 = sota.main(["--dry-run", "--out-dir", tmp1, "--seed", "20261209"])
            rc2 = sota.main(["--dry-run", "--out-dir", tmp2, "--seed", "20261209"])
            self.assertEqual(rc1, 0)
            self.assertEqual(rc2, 0)

            p1 = Path(tmp1) / "sota_baselines_v1.json"
            p2 = Path(tmp2) / "sota_baselines_v1.json"
            self.assertTrue(p1.is_file())
            d1 = _strict_json_load(p1)
            d2 = _strict_json_load(p2)

            self.assertEqual(sota.validate_sota_baselines_payload(d1), [])
            self.assertTrue(d1["dry_run"])
            self.assertEqual(d1["data_provenance"], "synthetic_dry_run_not_live_results")
            self.assertEqual(d1["tasks_requested"], ["asr", "snr", "ocr", "tts"])

            # Task 1 ASR: all 3 splits & all 7 models present
            asr_splits = d1["tasks"]["asr"]["splits"]
            self.assertEqual(set(asr_splits.keys()), {"subakko_bd_test", "indictts_in_test", "fleurs_bn_test"})
            expected_asr_models = {
                "shobdo_ear_v14_beam8",
                "shobdo_ear_v14_greedy",
                "whisper_tiny",
                "whisper_base",
                "whisper_small",
                "bangla_asr",
                "whisper_large_v3_turbo",
            }
            for sp, rep in asr_splits.items():
                self.assertEqual(set(rep["models"].keys()), expected_asr_models)
                self.assertTrue(rep["models"]["shobdo_ear_v14_beam8"]["is_streaming"])
                self.assertIsNotNone(rep["models"]["shobdo_ear_v14_beam8"]["streaming_chunk_ms"])
                self.assertFalse(rep["models"]["whisper_small"]["is_streaming"])
                self.assertIsNone(rep["models"]["whisper_small"]["streaming_chunk_ms"])
                self.assertIn("cer", rep["models"]["whisper_small"]["paired_vs_shobdo_beam8"])
                self.assertIn("wer", rep["models"]["whisper_small"]["paired_vs_shobdo_beam8"])

            # Task 2 SNR: all 5 levels & exact SNR achieved
            snr = d1["tasks"]["snr"]
            self.assertEqual(set(snr["models"].keys()), {"shobdo_ear_v14_beam8", "whisper_tiny", "whisper_base"})
            for db_val in (20, 10, 5, 0):
                self.assertAlmostEqual(snr["achieved_mean_snr_db"][f"{db_val}db"], float(db_val), places=3)

            # Task 3 OCR: all 3 splits & 3 models
            ocr_splits = d1["tasks"]["ocr"]["splits"]
            self.assertEqual(set(ocr_splits.keys()), {"printed_multifont", "wild_camera_printed", "bn_htrd_handwritten"})
            for rep in ocr_splits.values():
                self.assertEqual(set(rep["models"].keys()), {"shobdo_read_v21_int8", "tesseract_5_ben", "easyocr_bn"})

            # Task 4 TTS: all 3 models + BanglaASR evaluator + paired PER/CER/WER
            tts = d1["tasks"]["tts"]
            self.assertEqual(tts["evaluator_asr"], "bangla-speech-processing/BanglaASR")
            self.assertEqual(set(tts["models"].keys()), {"shobdo_voice_v2_pro_int8", "shobdo_voice_v2_lite_int8", "mms_tts_ben"})
            self.assertIn("per", tts["models"]["mms_tts_ben"]["paired_vs_shobdo_pro"])
            self.assertIn("cer", tts["models"]["mms_tts_ben"]["paired_vs_shobdo_pro"])

            # Deterministic metrics across identical seeds (ignoring live process peak_rss_mb jitter)
            def _strip_rss(obj):
                if isinstance(obj, dict):
                    return {k: _strip_rss(v) for k, v in obj.items() if k != "peak_rss_mb"}
                if isinstance(obj, list):
                    return [_strip_rss(v) for v in obj]
                return obj

            self.assertEqual(_strip_rss(d1["tasks"]), _strip_rss(d2["tasks"]))

    def test_dry_run_subprocess_subset_tasks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--dry-run",
                    "--tasks",
                    "asr,tts",
                    "--out-dir",
                    tmp,
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"Subprocess failed: {proc.stderr}\n{proc.stdout}")
            data = _strict_json_load(Path(tmp) / "sota_baselines_v1.json")
            self.assertEqual(set(data["tasks"].keys()), {"asr", "tts"})
            self.assertEqual(sota.validate_sota_baselines_payload(data), [])


if __name__ == "__main__":
    unittest.main()
