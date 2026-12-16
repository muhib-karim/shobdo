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
from tests._helpers import read_strict_json  # noqa: E402

SCRIPT_PATH = REPO_ROOT / "scripts" / "colab_exp_sota_baselines.py"
REGISTRY_PATH = REPO_ROOT / "data" / "provenance_registry.json"
TEST_PATH = Path(__file__).resolve()


class TestProvenanceAndGovernance(unittest.TestCase):
    def test_verify_provenance_zero_violations(self) -> None:
        res = verify_registry_and_ast(REPO_ROOT)
        self.assertEqual(res["violations"], [])
        self.assertGreaterEqual(res["entries"], 38)
        self.assertGreaterEqual(res["blocked_count"], 20)

    def test_eval_only_baselines_registered_and_blocked_sources_intact(self) -> None:
        reg = read_strict_json(REGISTRY_PATH)
        blocked = set(reg["blocked_sources"])
        for b in ("csebuetnlp/banglat5", "openslr.org/53", "facebook/nllb-200"):
            self.assertIn(b, blocked)
        by_id = {e["id"]: e for e in reg["entries"]}
        for mid, spdx in (("openai/whisper-tiny", "Apache-2.0"), ("openai/whisper-base", "Apache-2.0"),
                          ("openai/whisper-small", "Apache-2.0"), ("facebook/mms-tts-ben", "CC-BY-NC-4.0")):
            ent = by_id[mid]
            self.assertEqual((ent["kind"], ent["spdx"], ent["distillation_ok"]), ("eval_only", spdx, False))
        rep = sota.verify_sota_provenance(REGISTRY_PATH)
        self.assertEqual((rep["ok"], rep["violations"], rep["verified_count"]), (True, [], len(sota.REQUIRED_PROVENANCE_SOURCES)))

    def test_verify_sota_provenance_fails_closed_on_tampering(self) -> None:
        reg = read_strict_json(REGISTRY_PATH)
        with tempfile.TemporaryDirectory() as tmp:
            bad = json.loads(json.dumps(reg))
            for ent in bad["entries"]:
                if ent["id"] == "facebook/mms-tts-ben":
                    ent["distillation_ok"] = True
            p = Path(tmp) / "bad_prov.json"
            p.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                sota.verify_sota_provenance(p)

            miss = json.loads(json.dumps(reg))
            miss["entries"] = [e for e in miss["entries"] if e["id"] != "openai/whisper-small"]
            p2 = Path(tmp) / "missing_prov.json"
            p2.write_text(json.dumps(miss), encoding="utf-8")
            with self.assertRaises(ValueError):
                sota.verify_sota_provenance(p2)

    def test_zero_em_dashes_in_owned_files(self) -> None:
        for p in (REGISTRY_PATH, SCRIPT_PATH, TEST_PATH):
            self.assertNotIn(chr(0x2014), p.read_text(encoding="utf-8"), str(p))

    def test_zero_top_level_heavy_imports(self) -> None:
        heavy = {"torch", "onnxruntime", "numpy", "scipy", "transformers", "easyocr", "pyarrow", "soundfile", "PIL", "huggingface_hub"}
        tree = ast.parse(SCRIPT_PATH.read_text(encoding="utf-8"), filename=str(SCRIPT_PATH))
        top_imports: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                top_imports.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_imports.add(node.module.split(".")[0])
        self.assertEqual(top_imports & heavy, set())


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
        for nt in ("pink", "white"):
            for db in (20, 10, 5, 0, -5):
                noisy = sota.add_noise_at_snr_db(wav, db, seed=20261209, noise_type=nt)
                self.assertEqual(len(noisy), len(wav))
                self.assertTrue(all(math.isfinite(x) for x in noisy))
                self.assertAlmostEqual(sota.measure_snr_db(wav, noisy), float(db), places=4)

    def test_determinism_and_seed_sensitivity(self) -> None:
        wav = self._sine_wave(1000)
        a, b, c = (sota.add_noise_at_snr_db(wav, 10, seed=sd, noise_type="pink") for sd in (42, 42, 43))
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertAlmostEqual(sota.measure_snr_db(wav, c), 10.0, places=4)

    def test_edge_cases_and_validation(self) -> None:
        self.assertEqual(sota.add_noise_at_snr_db([], 10, seed=1), [])
        self.assertEqual(sota.add_noise_at_snr_db([0.0] * 128, 10, seed=1), [0.0] * 128)
        for db, nt in ((10, "brown"), (float("nan"), "white"), (float("inf"), "white")):
            with self.assertRaises(ValueError):
                sota.add_noise_at_snr_db([0.1, -0.1], db, seed=1, noise_type=nt)

    def test_numpy_fast_path_if_installed(self) -> None:
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed in environment")
        wav = np.asarray(self._sine_wave(4000), dtype=np.float32)
        for nt in ("pink", "white"):
            for db in (20, 10, 5, 0):
                noisy = sota.add_noise_at_snr_db(wav, db, seed=777, noise_type=nt)
                self.assertEqual((noisy.dtype, noisy.shape), (np.float32, wav.shape))
                self.assertAlmostEqual(sota.measure_snr_db(wav, noisy), float(db), places=3)


class TestMetricsStatsAndPareto(unittest.TestCase):
    def test_bengali_normalization_and_scoring(self) -> None:
        self.assertEqual((sota.normalize_bn_nfc("বা\u09a1\u09bcি"), sota.normalize_bn_nfc("আষা\u09a2\u09bc"),
                          sota.normalize_bn_nfc("বাংলা\u09af\u09bc"), sota.normalize_asr_text("আমি বাংলায় গান গাই।")),
                         ("বা\u09dcি", "আষা\u09dd", "বাংলা\u09df", "আমি বাংলা\u09df গান গাই"))

        refs, hyps = ["আমি বাংলায় গান গাই।", "আজ সকালে ট্রেন ছেড়েছে।"], ["আমি বাংলায় গান গাই", "আজ সকালে ট্রেন ছেড়েছে"]
        asr_sc = sota.score_text_predictions(refs, hyps, mode="asr")
        ocr_sc = sota.score_text_predictions(refs, hyps, mode="ocr")
        tts_sc = sota.score_text_predictions(refs, hyps, mode="tts", compute_per=True)
        self.assertEqual((asr_sc["cer_pct"], asr_sc["wer_pct"], asr_sc["exact_pct"], ocr_sc["exact_pct"],
                          tts_sc["per_pct"], len(tts_sc["per_item_per_pct"])), (0.0, 0.0, 100.0, 0.0, 0.0, 2))
        self.assertGreater(ocr_sc["cer_pct"], 0.0)

    def test_paired_bootstrap_and_permutation_significance(self) -> None:
        shobdo_items = {"per_item_cer_pct": [2.0, 3.0, 2.5, 4.0, 3.5, 2.0, 3.0, 2.5, 3.0, 2.0]}
        weak_base = {"per_item_cer_pct": [25.0, 30.0, 28.0, 35.0, 29.0, 26.0, 31.0, 27.0, 33.0, 24.0]}
        cer_st = sota.compute_paired_comparison(shobdo_items, weak_base, metrics=("cer",), n_resamples=1000, seed=42)["cer"]
        self.assertEqual((cer_st["n"], cer_st["n_resamples"]), (10, 1000))
        self.assertTrue(cer_st["diff_mean"] < -20.0 and cer_st["ci_high"] < 0.0 and cer_st["ci_low"] <= cer_st["ci_high"] and cer_st["p_value"] < 0.01)

        tie = sota.compute_paired_comparison(shobdo_items, shobdo_items, metrics=("cer",), n_resamples=1000, seed=42)
        self.assertEqual((tie["cer"]["diff_mean"], tie["cer"]["p_value"]), (0.0, 1.0))

    def test_pareto_efficiency_and_dominance(self) -> None:
        dom = sota.compute_pareto_efficiency(shobdo_disk_mb=23.31, shobdo_speed_metric=0.03, shobdo_err_pct=8.5,
                                            baseline_disk_mb=967.0, baseline_speed_metric=0.90, baseline_err_pct=25.0)
        self.assertAlmostEqual(dom["size_ratio_vs_shobdo"], 41.48, places=2)
        self.assertAlmostEqual(dom["cpu_speedup_vs_shobdo"], 30.0, places=2)
        self.assertTrue(dom["pareto_dominated_by_shobdo"])

        self.assertFalse(sota.compute_pareto_efficiency(shobdo_disk_mb=23.31, shobdo_speed_metric=0.03, shobdo_err_pct=8.5,
                                                      baseline_disk_mb=1620.0, baseline_speed_metric=2.40, baseline_err_pct=4.0)["pareto_dominated_by_shobdo"])
        anc = sota.compute_pareto_efficiency(shobdo_disk_mb=23.31, shobdo_speed_metric=0.03, shobdo_err_pct=8.5,
                                            baseline_disk_mb=23.31, baseline_speed_metric=0.03, baseline_err_pct=8.5, is_anchor=True)
        self.assertEqual((anc["size_ratio_vs_shobdo"], anc["cpu_speedup_vs_shobdo"], anc["pareto_dominated_by_shobdo"]), (1.0, 1.0, False))

        pf = sota.compute_split_pareto_frontier({
            "shobdo": {"status": "ok", "disk_mb": 23.31, "cpu_1t_rtf": 0.03, "cer_pct": 8.5},
            "whisper_small": {"status": "ok", "disk_mb": 967.0, "cpu_1t_rtf": 0.90, "cer_pct": 25.0},
            "whisper_turbo": {"status": "ok", "disk_mb": 1620.0, "cpu_1t_rtf": 2.40, "cer_pct": 4.0},
            "missing_mod": {"status": "skipped"},
        }, speed_key="cpu_1t_rtf", error_key="cer_pct")
        self.assertEqual((set(pf["frontier_ids"]), pf["dominated_ids"]), ({"shobdo", "whisper_turbo"}, ["whisper_small"]))

    def test_sanitize_json_finite_and_validator_rejects_bad_payloads(self) -> None:
        cleaned = sota.sanitize_json_finite({"a": float("nan"), "b": float("inf"), "c": -0.0, "d": Path("/tmp/x")})
        self.assertEqual((cleaned["a"], cleaned["b"], cleaned["c"], cleaned["d"]), (None, None, 0.0, "/tmp/x"))
        json.dumps(cleaned, allow_nan=False)
        self.assertGreaterEqual(len(sota.validate_sota_baselines_payload({"experiment_id": "WRONG", "dry_run": True, "data_provenance": "live_measured_head_to_head"})), 3)


class TestCLIDryRunEndToEnd(unittest.TestCase):
    def test_cli_defaults_and_task_parser(self) -> None:
        a = sota.build_parser().parse_args([])
        self.assertEqual((a.models_dir, a.out_dir, a.work_dir, a.tasks, a.n_asr, a.n_snr, a.n_ocr, a.n_tts, a.seed, a.dry_run),
                         (Path("web/models"), Path("/content/shobdo/out"), Path("/content/shobdo/sota_work"),
                          "asr,snr,ocr,tts", 100, 40, 100, 40, 20261209, False))
        self.assertEqual(sota.parse_tasks_arg("asr, tts, asr"), ["asr", "tts"])
        with self.assertRaises(ValueError):
            sota.parse_tasks_arg("asr,invalid_task")

    def test_dry_run_full_schema_and_determinism(self) -> None:
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            self.assertEqual((sota.main(["--dry-run", "--out-dir", tmp1, "--seed", "20261209"]),
                              sota.main(["--dry-run", "--out-dir", tmp2, "--seed", "20261209"])), (0, 0))
            d1, d2 = read_strict_json(Path(tmp1) / "sota_baselines_v1.json"), read_strict_json(Path(tmp2) / "sota_baselines_v1.json")
            self.assertEqual((sota.validate_sota_baselines_payload(d1), d1["dry_run"], d1["data_provenance"], d1["tasks_requested"]),
                             ([], True, "synthetic_dry_run_not_live_results", ["asr", "snr", "ocr", "tts"]))

            asr_splits = d1["tasks"]["asr"]["splits"]
            self.assertEqual(set(asr_splits.keys()), {"subakko_bd_test", "indictts_in_test", "fleurs_bn_test"})
            exp_asr = {"shobdo_ear_v14_beam8", "shobdo_ear_v14_greedy", "whisper_tiny", "whisper_base", "whisper_small", "bangla_asr", "whisper_large_v3_turbo"}
            for rep in asr_splits.values():
                self.assertEqual((set(rep["models"].keys()), rep["models"]["shobdo_ear_v14_beam8"]["is_streaming"],
                                  rep["models"]["whisper_small"]["is_streaming"], rep["models"]["whisper_small"]["streaming_chunk_ms"]),
                                 (exp_asr, True, False, None))
                self.assertIsNotNone(rep["models"]["shobdo_ear_v14_beam8"]["streaming_chunk_ms"])
                self.assertTrue("cer" in rep["models"]["whisper_small"]["paired_vs_shobdo_beam8"] and "wer" in rep["models"]["whisper_small"]["paired_vs_shobdo_beam8"])

            snr = d1["tasks"]["snr"]
            self.assertEqual(set(snr["models"].keys()), {"shobdo_ear_v14_beam8", "whisper_tiny", "whisper_base"})
            for db_val in (20, 10, 5, 0):
                self.assertAlmostEqual(snr["achieved_mean_snr_db"][f"{db_val}db"], float(db_val), places=3)

            ocr_splits = d1["tasks"]["ocr"]["splits"]
            self.assertEqual(set(ocr_splits.keys()), {"printed_multifont", "wild_camera_printed", "bn_htrd_handwritten"})
            for rep in ocr_splits.values():
                self.assertEqual(set(rep["models"].keys()), {"shobdo_read_v21_int8", "tesseract_5_ben", "easyocr_bn"})

            tts = d1["tasks"]["tts"]
            self.assertEqual((tts["evaluator_asr"], set(tts["models"].keys())),
                             ("bangla-speech-processing/BanglaASR", {"shobdo_voice_v2_pro_int8", "shobdo_voice_v2_lite_int8", "mms_tts_ben"}))
            self.assertTrue("per" in tts["models"]["mms_tts_ben"]["paired_vs_shobdo_pro"] and "cer" in tts["models"]["mms_tts_ben"]["paired_vs_shobdo_pro"])

            _strip = lambda o: {k: _strip(v) for k, v in o.items() if k != "peak_rss_mb"} if isinstance(o, dict) else ([_strip(v) for v in o] if isinstance(o, list) else o)
            self.assertEqual(_strip(d1["tasks"]), _strip(d2["tasks"]))

    def test_dry_run_subprocess_subset_tasks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run([sys.executable, str(SCRIPT_PATH), "--dry-run", "--tasks", "asr,tts", "--out-dir", tmp],
                                  cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"{proc.stderr}\n{proc.stdout}")
            data = read_strict_json(Path(tmp) / "sota_baselines_v1.json")
            self.assertEqual((set(data["tasks"].keys()), sota.validate_sota_baselines_payload(data)), ({"asr", "tts"}, []))


if __name__ == "__main__":
    unittest.main()
