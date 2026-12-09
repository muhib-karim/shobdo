"""Unit tests for Sense v2.1 mining speedup, EXP-SENSE-003 preset, env resolution, and strict JSON sanitization."""

from __future__ import annotations

import ast
import inspect
import json
import os
from pathlib import Path
import py_compile
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SENSE_V21_SCRIPT = REPO_ROOT / "scripts" / "autoresearch_sense_v21.py"
SENSE_TRAIN_SCRIPT = REPO_ROOT / "shobdo_sense" / "train.py"


class _FakeScalar:
    def __init__(self, val):
        self._val = val

    def item(self):
        return self._val


class TestSenseV21SpeedupAndExp003(unittest.TestCase):
    def test_exp_sense_003_preset_parameters_and_budget_split(self) -> None:
        from scripts.autoresearch_sense_v21 import EXPERIMENTS

        self.assertIn("EXP-SENSE-003", EXPERIMENTS)
        cfg = EXPERIMENTS["EXP-SENSE-003"]
        self.assertEqual(cfg["exp_id"], "EXP-SENSE-003")
        self.assertEqual(cfg["track"], "sense")
        self.assertEqual(cfg["stage1_rdrop_alpha"], 0.0)
        self.assertEqual(cfg["rdrop_alpha"], 0.25)
        self.assertEqual(cfg["max_minutes"], 150.0)
        self.assertEqual(cfg["polish_max_minutes"], 35.0)
        self.assertEqual(cfg["cold_steps_l4"], 16000)
        self.assertEqual(cfg["cold_steps_a100"], 20000)
        self.assertEqual(cfg["polish_steps"], 3500)
        self.assertEqual(cfg["ear_mine_limit"], 2400)
        self.assertEqual(cfg["ear_fix_upsample"], 4)
        self.assertEqual(cfg["swa_points"], 5)
        self.assertIs(cfg["run_ablations"], True)

        # Region upsampling prioritizes Sylhet, Noakhali, and Chittagong over Barishal/Mymensingh
        up = cfg["region_extra_upsample"]
        self.assertGreater(up["Sylhet"][0], up["Barishal"][0])
        self.assertGreater(up["Noakhali"][0], up["Mymensingh"][0])
        self.assertGreater(up["Chittagong"][0], up["Barishal"][0])

        # Verify Stage 1 (~115m) + Stage 2 (~35m) wall-clock split matches main() formula
        pol_mins = min(float(cfg["polish_max_minutes"]), max(10.0, float(cfg["max_minutes"]) * 0.30))
        stage1_mins = max(15.0, float(cfg["max_minutes"]) - pol_mins)
        self.assertAlmostEqual(pol_mins, 35.0)
        self.assertAlmostEqual(stage1_mins, 115.0)

    def test_sense_v21_exp_id_env_var_and_cli_resolution(self) -> None:
        from scripts.autoresearch_sense_v21 import DEFAULT_EXP_ID, build_parser, resolve_exp_id

        self.assertEqual(DEFAULT_EXP_ID, "EXP-SENSE-001")

        # Default falls back to EXP-SENSE-001 when neither CLI nor env is set
        args_default = build_parser().parse_args([])
        self.assertIsNone(args_default.exp_id)
        self.assertEqual(resolve_exp_id(args_default.exp_id, env={}), "EXP-SENSE-001")

        # SENSE_V21_EXP_ID resolves when CLI --exp-id is omitted (run_wave_slot.sh path)
        self.assertEqual(
            resolve_exp_id(args_default.exp_id, env={"SENSE_V21_EXP_ID": "EXP-SENSE-003"}),
            "EXP-SENSE-003",
        )

        # Explicit CLI --exp-id takes precedence over SENSE_V21_EXP_ID
        args_cli = build_parser().parse_args(["--exp-id", "EXP-SENSE-002"])
        self.assertEqual(
            resolve_exp_id(args_cli.exp_id, env={"SENSE_V21_EXP_ID": "EXP-SENSE-003"}),
            "EXP-SENSE-002",
        )

        # Invalid SENSE_V21_EXP_ID fails closed
        with self.assertRaises(ValueError):
            resolve_exp_id(None, env={"SENSE_V21_EXP_ID": "EXP-SENSE-999"})

    def test_recursive_strict_json_sanitizer_and_payload_writer(self) -> None:
        from scripts.autoresearch_sense_v21 import (
            EXPERIMENTS,
            build_sense_v21_payload,
            sanitize_json_value,
            write_strict_json,
        )

        raw = {
            "best_val_nll": float("inf"),
            "neg_inf": float("-inf"),
            "nan_val": float("nan"),
            "finite": 1.25,
            "flag_true": True,
            "flag_false": False,
            "count": 42,
            "scalar_inf": _FakeScalar(float("inf")),
            "scalar_ok": _FakeScalar(3.5),
            "nested": [
                {"a": float("nan"), "b": (float("-inf"), 2.0, "ok")},
                [float("inf"), None],
            ],
        }
        cleaned = sanitize_json_value(raw)
        self.assertIsNone(cleaned["best_val_nll"])
        self.assertIsNone(cleaned["neg_inf"])
        self.assertIsNone(cleaned["nan_val"])
        self.assertEqual(cleaned["finite"], 1.25)
        self.assertIs(cleaned["flag_true"], True)
        self.assertIs(cleaned["flag_false"], False)
        self.assertEqual(cleaned["count"], 42)
        self.assertIsNone(cleaned["scalar_inf"])
        self.assertEqual(cleaned["scalar_ok"], 3.5)
        self.assertIsNone(cleaned["nested"][0]["a"])
        self.assertEqual(cleaned["nested"][0]["b"], [None, 2.0, "ok"])
        self.assertEqual(cleaned["nested"][1], [None, None])

        # Strict JSON serialization (allow_nan=False) must succeed
        dumped = json.dumps(cleaned, ensure_ascii=False, allow_nan=False)
        self.assertEqual(json.loads(dumped), cleaned)

        # End-to-end build_sense_v21_payload + write_strict_json with Infinity/NaN in pol_summary
        payload = build_sense_v21_payload(
            exp_cfg=EXPERIMENTS["EXP-SENSE-003"],
            gpu_name="Tesla T4",
            elapsed_s=9000.0,
            warm_started_from=None,
            ds_info={"totals": {"train": 1000, "validation": 100, "test": 100}, "leakage_violations": 0},
            pol_summary={
                "params": 45_257_734,
                "config": {"enc_layers": 6, "enc_loops": 4},
                "best_val_nll": float("inf"),
                "soup_val_nll": float("nan"),
                "benchmarks": {
                    "vashantor_dialect_bn": {"cer_pct": 11.4, "region_acc_pct": 88.5},
                    "banglatlit_bn": {"cer_pct": 10.2},
                },
            },
            new_mode_bench={"<norm>": {"cer_pct": 3.1}, "<register>": {"cer_pct": 4.2}},
            loop2_acc=88.2,
            loop2_per_reg={"Sylhet": 87.5, "Noakhali": 86.1},
            enc_bytes=20_100_000,
            dec_bytes=26_500_000,
            bundle_gate={"ok": True, "total_bytes": 46_600_000},
            loop_interp={"linear_cka": [1.0, float("nan")]},
            rambler_eval={"after_cer_pct": 2.4},
            ledger_decision="KEEP",
        )
        self.assertIsNone(payload["best_val_nll"])
        self.assertIsNone(payload["soup_val_nll"])
        self.assertEqual(payload["interpretability"]["linear_cka"], [1.0, None])

        with tempfile.TemporaryDirectory() as tmp:
            out_p = Path(tmp) / "sense_v2.json"
            write_strict_json(out_p, payload)
            text = out_p.read_text(encoding="utf-8")
            self.assertNotIn("Infinity", text)
            self.assertNotIn("NaN", text)
            parsed = json.loads(text)
            self.assertIsNone(parsed["best_val_nll"])
            self.assertEqual(parsed["exp_id"], "EXP-SENSE-003")

    def test_mining_threads_and_session_options_keep_1t_benchmark_untouched(self) -> None:
        from scripts.autoresearch_sense_v21 import _EarMiningEngine, _resolve_ear_mining_threads
        from shobdo.ear import EarONNX

        # Verify EarONNX default threads for 1T latency benchmarking remains 1
        sig = inspect.signature(EarONNX.__init__)
        self.assertEqual(sig.parameters["threads"].default, 1)

        # Verify _resolve_ear_mining_threads follows min(4, os.cpu_count() or 2)
        for cpu_val, expected in ((1, 1), (2, 2), (4, 4), (12, 4), (None, 2)):
            with patch.object(os, "cpu_count", return_value=cpu_val):
                self.assertEqual(_resolve_ear_mining_threads(), expected)
        with patch.object(os, "cpu_count", return_value=2):
            self.assertEqual(_resolve_ear_mining_threads(4), 2)
        with patch.object(os, "cpu_count", return_value=8):
            self.assertEqual(_resolve_ear_mining_threads(1), 1)

        # Verify _EarMiningEngine configures ORT SessionOptions with min(4, cpu_count) intra-op threads
        captured: dict = {}

        class _FakeSessionOptions:
            def __init__(self) -> None:
                self.intra_op_num_threads = 0
                self.inter_op_num_threads = 0
                self.graph_optimization_level = None
                self.execution_mode = None
                self.enable_mem_pattern = False
                self.enable_cpu_mem_arena = False

        class _FakeNode:
            def __init__(self, name: str) -> None:
                self.name = name

        class _FakeInferenceSession:
            def __init__(self, path: str, opts: _FakeSessionOptions, providers: list[str]) -> None:
                captured["path"] = path
                captured["opts"] = opts
                captured["providers"] = providers

            def get_inputs(self):
                return [_FakeNode("mel"), _FakeNode("cache_len")]

            def get_outputs(self):
                return [_FakeNode("log_probs"), _FakeNode("next_cache_len")]

        fake_ort = types.SimpleNamespace(
            SessionOptions=_FakeSessionOptions,
            InferenceSession=_FakeInferenceSession,
            GraphOptimizationLevel=types.SimpleNamespace(ORT_ENABLE_ALL="ALL"),
            ExecutionMode=types.SimpleNamespace(ORT_SEQUENTIAL="SEQ"),
        )
        fake_np = types.SimpleNamespace(
            float32="float32",
            asarray=lambda v, dtype=None: v,
            full=lambda shape, fill, dtype=None: [fill] * shape[0],
            zeros=lambda shape, dtype=None: [0.0],
        )

        with tempfile.TemporaryDirectory() as tmp:
            fake_model = Path(tmp) / "shobdo-ear-fc22-int8.onnx"
            fake_model.write_bytes(b"fake")
            with patch.object(os, "cpu_count", return_value=8), patch.dict(
                sys.modules, {"onnxruntime": fake_ort, "numpy": fake_np}
            ):
                eng = _EarMiningEngine(fake_model)
            self.assertEqual(eng.threads, 4)
            self.assertEqual(captured["opts"].intra_op_num_threads, 4)
            self.assertEqual(captured["opts"].inter_op_num_threads, 1)
            self.assertEqual(captured["opts"].graph_optimization_level, "ALL")
            self.assertEqual(captured["opts"].execution_mode, "SEQ")
            self.assertTrue(captured["opts"].enable_mem_pattern)
            self.assertTrue(captured["opts"].enable_cpu_mem_arena)
            self.assertEqual(captured["providers"], ["CPUExecutionProvider"])

    def test_mined_ear_cache_resolution_validation_and_skip_remining(self) -> None:
        from scripts.autoresearch_sense_v21 import (
            load_mined_ear_cache,
            main,
            mine_ear_onnx_fix_pairs,
            resolve_mined_ear_cache_path,
        )

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "work"
            work.mkdir()
            env_cache = Path(tmp) / "env_cache.jsonl"
            cli_cache = Path(tmp) / "cli_cache.jsonl"

            self.assertEqual(resolve_mined_ear_cache_path(work, env={}), work / "ear_mined_fix.jsonl")
            self.assertEqual(
                resolve_mined_ear_cache_path(work, env={"SENSE_V21_MINED_EAR_CACHE": str(env_cache)}),
                env_cache,
            )
            self.assertEqual(
                resolve_mined_ear_cache_path(work, cli_cache, env={"SENSE_V21_MINED_EAR_CACHE": str(env_cache)}),
                cli_cache,
            )

            # Reject missing, empty, malformed, and wrong-schema caches
            self.assertIsNone(load_mined_ear_cache(work / "missing.jsonl"))
            empty_p = work / "empty.jsonl"
            empty_p.write_text("", encoding="utf-8")
            self.assertIsNone(load_mined_ear_cache(empty_p))

            bad_json_p = work / "bad.jsonl"
            bad_json_p.write_text("{not-json\n", encoding="utf-8")
            self.assertIsNone(load_mined_ear_cache(bad_json_p))

            bad_mode_p = work / "bad_mode.jsonl"
            bad_mode_p.write_text(
                json.dumps({"mode": "<bn>", "src": "a", "tgt": "b", "source": "real_ear_onnx_fix"}) + "\n",
                encoding="utf-8",
            )
            self.assertIsNone(load_mined_ear_cache(bad_mode_p))

            # Valid non-empty cache is loaded and skips re-mining completely (no HF / ORT required)
            valid_p = work / "ear_mined_fix.jsonl"
            sample_rows = [
                {"mode": "<fix>", "src": "আমি বাড়ি জাচ্ছি", "tgt": "আমি বাড়ি যাচ্ছি।", "source": "real_ear_onnx_fix"},
                {"mode": "<fix>", "src": "আজ বৃষ্টি হচ্ছে।", "tgt": "আজ বৃষ্টি হচ্ছে।", "source": "real_ear_onnx_identity"},
            ]
            valid_p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sample_rows), encoding="utf-8")

            loaded = load_mined_ear_cache(valid_p)
            self.assertEqual(loaded, sample_rows)

            mined = mine_ear_onnx_fix_pairs(work / "nonexistent.onnx", limit_clips=2400, cache_path=valid_p)
            self.assertEqual(mined, sample_rows)

            # Subprocess helper mode --mine-ear-out also skips re-mining when cache is already valid
            rc = main(["--mine-ear-out", str(valid_p)])
            self.assertEqual(rc, 0)

    def test_py_compile_cli_help_and_train_flag_compatibility(self) -> None:
        src = SENSE_V21_SCRIPT.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", src)
        ast.parse(src, filename=str(SENSE_V21_SCRIPT))

        with tempfile.TemporaryDirectory() as tmp:
            py_compile.compile(str(SENSE_V21_SCRIPT), cfile=str(Path(tmp) / "sense_v21.pyc"), doraise=True)
            py_compile.compile(str(SENSE_TRAIN_SCRIPT), cfile=str(Path(tmp) / "train.pyc"), doraise=True)

        res = subprocess.run(
            [sys.executable, str(SENSE_V21_SCRIPT), "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("EXP-SENSE-003", res.stdout)
        self.assertIn("SENSE_V21_EXP_ID", res.stdout)
        self.assertIn("--mined-ear-cache", res.stdout)

        # Verify shobdo_sense/train.py supports every CLI flag passed by autoresearch_sense_v21.py
        train_src = SENSE_TRAIN_SCRIPT.read_text(encoding="utf-8")
        for flag in (
            "--data-dir",
            "--output",
            "--v2-preset",
            "--batch-size",
            "--grad-accum",
            "--rdrop-alpha",
            "--region-loss-weight",
            "--swa-points",
            "--max-minutes",
            "--seed",
            "--resume-from",
            "--tokenizer",
            "--steps",
            "--lr",
            "--warmup",
            "--eval-scale",
            "--run-ablations",
            "--skip-final-eval",
        ):
            self.assertIn(f'"{flag}"', train_src, f"Missing flag {flag} in shobdo_sense/train.py")


if __name__ == "__main__":
    unittest.main()
