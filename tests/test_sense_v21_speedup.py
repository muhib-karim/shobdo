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

        cfg = EXPERIMENTS["EXP-SENSE-003"]
        self.assertEqual((cfg["exp_id"], cfg["track"], cfg["stage1_rdrop_alpha"], cfg["rdrop_alpha"], cfg["max_minutes"],
                          cfg["polish_max_minutes"], cfg["cold_steps_l4"], cfg["cold_steps_a100"], cfg["polish_steps"],
                          cfg["ear_mine_limit"], cfg["ear_fix_upsample"], cfg["swa_points"], cfg["run_ablations"]),
                         ("EXP-SENSE-003", "sense", 0.0, 0.25, 150.0, 35.0, 16000, 20000, 3500, 2400, 4, 5, True))
        up = cfg["region_extra_upsample"]
        self.assertTrue(up["Sylhet"][0] > up["Barishal"][0] and up["Noakhali"][0] > up["Mymensingh"][0] and up["Chittagong"][0] > up["Barishal"][0])
        pol_mins = min(float(cfg["polish_max_minutes"]), max(10.0, float(cfg["max_minutes"]) * 0.30))
        self.assertAlmostEqual(pol_mins, 35.0)
        self.assertAlmostEqual(max(15.0, float(cfg["max_minutes"]) - pol_mins), 115.0)

    def test_sense_v21_exp_id_env_var_and_cli_resolution(self) -> None:
        from scripts.autoresearch_sense_v21 import DEFAULT_EXP_ID, build_parser, resolve_exp_id

        self.assertEqual(DEFAULT_EXP_ID, "EXP-SENSE-001")
        args_def = build_parser().parse_args([])
        self.assertEqual((args_def.exp_id, resolve_exp_id(args_def.exp_id, env={}),
                          resolve_exp_id(args_def.exp_id, env={"SENSE_V21_EXP_ID": "EXP-SENSE-003"}),
                          resolve_exp_id(build_parser().parse_args(["--exp-id", "EXP-SENSE-002"]).exp_id, env={"SENSE_V21_EXP_ID": "EXP-SENSE-003"})),
                         (None, "EXP-SENSE-001", "EXP-SENSE-003", "EXP-SENSE-002"))
        with self.assertRaises(ValueError):
            resolve_exp_id(None, env={"SENSE_V21_EXP_ID": "EXP-SENSE-999"})

    def test_recursive_strict_json_sanitizer_and_payload_writer(self) -> None:
        from scripts.autoresearch_sense_v21 import EXPERIMENTS, build_sense_v21_payload, sanitize_json_value, write_strict_json

        cleaned = sanitize_json_value({
            "best_val_nll": float("inf"), "neg_inf": float("-inf"), "nan_val": float("nan"), "finite": 1.25,
            "flag_true": True, "flag_false": False, "count": 42, "scalar_inf": _FakeScalar(float("inf")), "scalar_ok": _FakeScalar(3.5),
            "nested": [{"a": float("nan"), "b": (float("-inf"), 2.0, "ok")}, [float("inf"), None]],
        })
        self.assertEqual((cleaned["best_val_nll"], cleaned["neg_inf"], cleaned["nan_val"], cleaned["finite"],
                          cleaned["flag_true"], cleaned["flag_false"], cleaned["count"], cleaned["scalar_inf"],
                          cleaned["scalar_ok"], cleaned["nested"][0]["a"], cleaned["nested"][0]["b"], cleaned["nested"][1]),
                         (None, None, None, 1.25, True, False, 42, None, 3.5, None, [None, 2.0, "ok"], [None, None]))
        self.assertEqual(json.loads(json.dumps(cleaned, ensure_ascii=False, allow_nan=False)), cleaned)

        payload = build_sense_v21_payload(
            exp_cfg=EXPERIMENTS["EXP-SENSE-003"], gpu_name="Tesla T4", elapsed_s=9000.0, warm_started_from=None,
            ds_info={"totals": {"train": 1000, "validation": 100, "test": 100}, "leakage_violations": 0},
            pol_summary={"params": 45_257_734, "config": {"enc_layers": 6, "enc_loops": 4}, "best_val_nll": float("inf"),
                         "soup_val_nll": float("nan"), "benchmarks": {"vashantor_dialect_bn": {"cer_pct": 11.4, "region_acc_pct": 88.5}, "banglatlit_bn": {"cer_pct": 10.2}}},
            new_mode_bench={"<norm>": {"cer_pct": 3.1}, "<register>": {"cer_pct": 4.2}}, loop2_acc=88.2,
            loop2_per_reg={"Sylhet": 87.5, "Noakhali": 86.1}, enc_bytes=20_100_000, dec_bytes=26_500_000,
            bundle_gate={"ok": True, "total_bytes": 46_600_000}, loop_interp={"linear_cka": [1.0, float("nan")]},
            rambler_eval={"after_cer_pct": 2.4}, ledger_decision="KEEP",
        )
        self.assertEqual((payload["best_val_nll"], payload["soup_val_nll"], payload["interpretability"]["linear_cka"]), (None, None, [1.0, None]))
        with tempfile.TemporaryDirectory() as tmp:
            out_p = Path(tmp) / "sense_v2.json"
            write_strict_json(out_p, payload)
            txt = out_p.read_text(encoding="utf-8")
            self.assertTrue("Infinity" not in txt and "NaN" not in txt)
            parsed = json.loads(txt)
            self.assertEqual((parsed["best_val_nll"], parsed["exp_id"]), (None, "EXP-SENSE-003"))

    def test_mining_threads_and_session_options_keep_1t_benchmark_untouched(self) -> None:
        from scripts.autoresearch_sense_v21 import _EarMiningEngine, _resolve_ear_mining_threads
        from shobdo.ear import EarONNX

        self.assertEqual(inspect.signature(EarONNX.__init__).parameters["threads"].default, 1)
        for cpu_val, expected in ((1, 1), (2, 2), (4, 4), (12, 4), (None, 2)):
            with patch.object(os, "cpu_count", return_value=cpu_val):
                self.assertEqual(_resolve_ear_mining_threads(), expected)
        with patch.object(os, "cpu_count", return_value=2):
            self.assertEqual(_resolve_ear_mining_threads(4), 2)
        with patch.object(os, "cpu_count", return_value=8):
            self.assertEqual(_resolve_ear_mining_threads(1), 1)

        captured: dict = {}

        class _SO:
            def __init__(self) -> None:
                self.intra_op_num_threads = self.inter_op_num_threads = 0
                self.graph_optimization_level = self.execution_mode = None
                self.enable_mem_pattern = self.enable_cpu_mem_arena = False

        class _IS:
            def __init__(self, path: str, opts: _SO, providers: list[str]) -> None:
                captured.update({"path": path, "opts": opts, "providers": providers})

            def get_inputs(self):
                return [types.SimpleNamespace(name=x) for x in ("mel", "cache_len")]

            def get_outputs(self):
                return [types.SimpleNamespace(name=x) for x in ("log_probs", "next_cache_len")]

        fake_ort = types.SimpleNamespace(SessionOptions=_SO, InferenceSession=_IS,
                                         GraphOptimizationLevel=types.SimpleNamespace(ORT_ENABLE_ALL="ALL"),
                                         ExecutionMode=types.SimpleNamespace(ORT_SEQUENTIAL="SEQ"))
        fake_np = types.SimpleNamespace(float32="float32", asarray=lambda v, dtype=None: v,
                                        full=lambda shape, fill, dtype=None: [fill] * shape[0], zeros=lambda shape, dtype=None: [0.0])
        with tempfile.TemporaryDirectory() as tmp:
            fm = Path(tmp) / "shobdo-ear-fc22-int8.onnx"
            fm.write_bytes(b"fake")
            with patch.object(os, "cpu_count", return_value=8), patch.dict(sys.modules, {"onnxruntime": fake_ort, "numpy": fake_np}):
                eng = _EarMiningEngine(fm)
            o = captured["opts"]
            self.assertEqual((eng.threads, o.intra_op_num_threads, o.inter_op_num_threads, o.graph_optimization_level,
                              o.execution_mode, o.enable_mem_pattern, o.enable_cpu_mem_arena, captured["providers"]),
                             (4, 4, 1, "ALL", "SEQ", True, True, ["CPUExecutionProvider"]))

    def test_mined_ear_cache_resolution_validation_and_skip_remining(self) -> None:
        from scripts.autoresearch_sense_v21 import load_mined_ear_cache, main, mine_ear_onnx_fix_pairs, resolve_mined_ear_cache_path

        with tempfile.TemporaryDirectory() as tmp:
            work, env_c, cli_c = Path(tmp) / "work", Path(tmp) / "env_cache.jsonl", Path(tmp) / "cli_cache.jsonl"
            work.mkdir()
            self.assertEqual(resolve_mined_ear_cache_path(work, env={}), work / "ear_mined_fix.jsonl")
            self.assertEqual(resolve_mined_ear_cache_path(work, env={"SENSE_V21_MINED_EAR_CACHE": str(env_c)}), env_c)
            self.assertEqual(resolve_mined_ear_cache_path(work, cli_c, env={"SENSE_V21_MINED_EAR_CACHE": str(env_c)}), cli_c)

            self.assertIsNone(load_mined_ear_cache(work / "missing.jsonl"))
            for fn, content in (("empty.jsonl", ""), ("bad.jsonl", "{not-json\n"),
                                ("bad_mode.jsonl", json.dumps({"mode": "<bn>", "src": "a", "tgt": "b", "source": "real_ear_onnx_fix"}) + "\n")):
                (work / fn).write_text(content, encoding="utf-8")
                self.assertIsNone(load_mined_ear_cache(work / fn))

            valid_p = work / "ear_mined_fix.jsonl"
            rows = [{"mode": "<fix>", "src": "আমি বাড়ি জাচ্ছি", "tgt": "আমি বাড়ি যাচ্ছি।", "source": "real_ear_onnx_fix"},
                    {"mode": "<fix>", "src": "আজ বৃষ্টি হচ্ছে।", "tgt": "আজ বৃষ্টি হচ্ছে।", "source": "real_ear_onnx_identity"}]
            valid_p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
            self.assertEqual((load_mined_ear_cache(valid_p), mine_ear_onnx_fix_pairs(work / "nonexistent.onnx", limit_clips=2400, cache_path=valid_p),
                              main(["--mine-ear-out", str(valid_p)])), (rows, rows, 0))

    def test_py_compile_cli_help_and_train_flag_compatibility(self) -> None:
        src = SENSE_V21_SCRIPT.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", src)
        ast.parse(src, filename=str(SENSE_V21_SCRIPT))
        with tempfile.TemporaryDirectory() as tmp:
            for sc in (SENSE_V21_SCRIPT, SENSE_TRAIN_SCRIPT):
                py_compile.compile(str(sc), cfile=str(Path(tmp) / (sc.stem + ".pyc")), doraise=True)

        res = subprocess.run([sys.executable, str(SENSE_V21_SCRIPT), "--help"], cwd=str(REPO_ROOT), capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        for tok in ("EXP-SENSE-003", "SENSE_V21_EXP_ID", "--mined-ear-cache"):
            self.assertIn(tok, res.stdout)

        train_src = SENSE_TRAIN_SCRIPT.read_text(encoding="utf-8")
        for flag in ("--data-dir", "--output", "--v2-preset", "--batch-size", "--grad-accum", "--rdrop-alpha",
                     "--region-loss-weight", "--swa-points", "--max-minutes", "--seed", "--resume-from",
                     "--tokenizer", "--steps", "--lr", "--warmup", "--eval-scale", "--run-ablations", "--skip-final-eval"):
            self.assertIn(f'"{flag}"', train_src)


if __name__ == "__main__":
    unittest.main()
