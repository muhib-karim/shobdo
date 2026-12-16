"""Unit tests for Sense ACT early-exit slicer (scripts/export_sense_early_exit.py) and JS runtime (web/src/sense_act_runtime.js)."""
from __future__ import annotations

import json
from pathlib import Path
import py_compile
import re
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests._helpers import EM_DASH, REPO_ROOT, assert_pure_stdlib, make_synthetic_4loop_model, run_node_check, run_node_json, serialize_mock_onnx_model, sha256_file, strict_json_loads

SLICER_SCRIPT = REPO_ROOT / "scripts" / "export_sense_early_exit.py"
RUNTIME_JS = REPO_ROOT / "web" / "src" / "sense_act_runtime.js"
TEST_FILE = Path(__file__).resolve()
TELEMETRY_JSON = REPO_ROOT / "results" / "telemetry" / "causal_interp_v2.json"
SHIPPED_ENCODER = REPO_ROOT / "web" / "models" / "shobdo-sense-encoder-int8.onnx"


class TestSenseActSlicerAndRuntime(unittest.TestCase):
    def test_static_hygiene_stdlib_imports_loc_budget_and_provenance(self) -> None:
        from scripts.verify_provenance import verify_registry_and_ast

        for path in (SLICER_SCRIPT, RUNTIME_JS, TEST_FILE):
            self.assertTrue(path.is_file() and EM_DASH not in path.read_text(encoding="utf-8"), f"Missing or em-dash in {path}")
        assert_pure_stdlib(self, SLICER_SCRIPT, top_level_only=True)
        with tempfile.TemporaryDirectory() as tmp:
            py_compile.compile(str(SLICER_SCRIPT), cfile=str(Path(tmp) / "slicer.pyc"), doraise=True)
        js_src = RUNTIME_JS.read_text(encoding="utf-8")
        self.assertTrue(len(js_src.splitlines()) < 160 and re.search(r"^\s*import\s+", js_src, flags=re.MULTILINE) is None and re.search(r"shobdo-[a-z0-9_.-]+\.(?:onnx|json(?:\.gz)?)", js_src) is None and run_node_check(RUNTIME_JS).returncode == 0)
        self.assertEqual(verify_registry_and_ast(REPO_ROOT)["violations"], [])

    def test_cli_dry_run_manifest_schema_and_exp_interp_002_parity(self) -> None:
        from scripts.export_sense_early_exit import MAX_EDGE_MODEL_BYTES, SENSE_10_MODES, SENSE_ACT_MODE_POLICY

        self.assertEqual(subprocess.run([sys.executable, str(SLICER_SCRIPT), "--help"], cwd=REPO_ROOT, capture_output=True, text=True).returncode, 0)
        for bad_args in (["--dry-run", "--loops", "0,2"], ["--dry-run", "--loops", "2,4"], ["--dry-run", "--loops", "bad"], ["--dry-run", "--encoder-onnx", "/nonexistent/sense.onnx"]):
            self.assertEqual(subprocess.run([sys.executable, str(SLICER_SCRIPT), *bad_args], cwd=REPO_ROOT, capture_output=True, text=True).returncode, 2)
        dry = subprocess.run([sys.executable, str(SLICER_SCRIPT), "--dry-run"], cwd=REPO_ROOT, capture_output=True, text=True)
        self.assertTrue(dry.returncode == 0 and EM_DASH not in dry.stdout and all(tok in dry.stdout for tok in ("mean_saved=20.0%", "speedup=1.35x", "verified=True")), dry.stderr)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "act_out"
            res = subprocess.run([sys.executable, str(SLICER_SCRIPT), "--dry-run", "--verify", "--loops", "2,3", "--out-dir", str(out_dir)], cwd=REPO_ROOT, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            mf = strict_json_loads((out_dir / "sense_act_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual((mf["source_experiment"], mf["dry_run"], mf["max_file_bytes"], mf["sliced_loops"]), ("EXP-INTERP-002", True, MAX_EDGE_MODEL_BYTES, [2, 3]))
            src = mf["source_encoder"]
            self.assertRegex(src["sha256"], r"^[0-9a-f]{64}$")
            self.assertTrue(src["under_30mb"] and src["bytes"] < MAX_EDGE_MODEL_BYTES and (src["conv_integer_ops"], src["num_loops"], src["cross_kv_outputs_count"]) == (0, 4, 16))
            if SHIPPED_ENCODER.is_file(): self.assertEqual(src["sha256"], sha256_file(SHIPPED_ENCODER))

            shards = mf["shards"]; self.assertEqual(set(shards.keys()), {"loop_2", "loop_3", "loop_4"})
            for lk, saved, modes, mm, conv in (("loop_2", 50.0, ["<g2p>", "<roman>"], 68, 24), ("loop_3", 25.0, ["<norm>", "<fix>", "<register>", "<en>"], 92, 36), ("loop_4", 0.0, ["<dialect>", "<bn>", "<mix>", "<punct>"], 116, 48)):
                self.assertEqual((shards[lk]["encoder_flops_saved_pct"], shards[lk]["modes_served"], shards[lk]["matmul_integer_ops"], shards[lk]["conv_ops"], shards[lk]["conv_integer_ops"], shards[lk]["under_30mb"]), (saved, modes, mm, conv, 0, True))
            ps = mf["pareto_summary"]; self.assertEqual(ps["modes_evaluated"], 10)
            for k, v in (("mean_optimal_exit_loop", 3.2), ("mean_relative_encoder_flops", 0.8), ("mean_encoder_flops_saved_pct", 20.0), ("mean_encoder_speedup_vs_loop4", 1.35)): self.assertAlmostEqual(ps[k], v, places=6)
            ver = mf["verification"]
            self.assertTrue(all(ver[k] for k in ("passed", "all_under_30mb", "zero_conv_integer", "monotonic_pruning", "io_contract_preserved")) and ver["telemetry_parity"]["checked"] and ver["telemetry_parity"]["parity_ok"] and ver["telemetry_parity"]["mismatches"] == [])

            ref_pareto = json.loads(TELEMETRY_JSON.read_text(encoding="utf-8"))["experiments"]["act"]["pareto_summary"]
            self.assertEqual((ps["mean_encoder_flops_saved_pct"], ps["mean_encoder_speedup_vs_loop4"]), (ref_pareto["mean_encoder_flops_saved_pct"], ref_pareto["mean_encoder_speedup_vs_loop4"]))
            for mode in SENSE_10_MODES:
                ref_m = ref_pareto["per_mode_optimal"][mode]
                self.assertEqual((mf["routing_table"][mode], SENSE_ACT_MODE_POLICY[mode]["target_loop"]), (ref_m["optimal_exit_loop"], ref_m["optimal_exit_loop"]))
                self.assertAlmostEqual(mf["mode_policy"][mode]["encoder_flops_saved_pct"], ref_m["encoder_flops_saved_pct"], places=6)
                self.assertAlmostEqual(mf["mode_policy"][mode]["expected_speedup_vs_loop4"], ref_m["encoder_speedup_vs_loop4"], places=6)

    def test_mocked_live_onnx_slicing_sha256_and_guard_rejections(self) -> None:
        from scripts.export_sense_early_exit import export_sense_early_exit, verify_onnx_shard_file

        fake_onnx = types.ModuleType("onnx")
        fake_onnx.load = lambda _p: make_synthetic_4loop_model(include_conv_integer=False)
        fake_onnx.save = lambda m, p: Path(p).write_bytes(serialize_mock_onnx_model(m))

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp); src_path, out_dir = td / "sense_4loop.onnx", td / "sliced"
            src_path.write_bytes(serialize_mock_onnx_model(make_synthetic_4loop_model(False)))
            with patch.dict(sys.modules, {"onnx": fake_onnx}), patch("scripts.export_sense_early_exit._run_ort_smoke_verify", return_value={"ran": False, "passed": True, "reason": "mocked_unit_test"}):
                mf = export_sense_early_exit(encoder_onnx=src_path, out_dir=out_dir, loops=[2, 3], dry_run=False, verify=True)
            self.assertTrue(not mf["dry_run"] and mf["verification"]["passed"] and (out_dir / "sense_act_manifest.json").is_file())
            for lnum, expected_mm in ((2, 3), (3, 4)):
                sh = mf["shards"][f"loop_{lnum}"]; shard_file = out_dir / sh["filename"]
                self.assertTrue(shard_file.is_file() and (sh["status"], sh["sha256"], sh["bytes"], sh["matmul_integer_ops"], sh["conv_integer_ops"], sh["under_30mb"]) == ("exported", sha256_file(shard_file), shard_file.stat().st_size, expected_mm, 0, True))
            bad_ci = td / "bad_conv_int.onnx"; bad_ci.write_bytes(serialize_mock_onnx_model(make_synthetic_4loop_model(include_conv_integer=True)))
            ci_audit = verify_onnx_shard_file(bad_ci)
            self.assertEqual((ci_audit["conv_integer_ops"], ci_audit["zero_conv_integer"], ci_audit["passed"]), (1, False, False))
            cap_audit = verify_onnx_shard_file(src_path, max_bytes=10)
            self.assertFalse(cap_audit["under_30mb"] or cap_audit["passed"])

    def test_node_esm_sense_act_runtime_all_modes_fallback_dispatch_and_parity(self) -> None:
        from scripts.export_sense_early_exit import SENSE_10_MODES, SENSE_ACT_MODE_POLICY, compute_policy_pareto_summary

        out = run_node_json("""import fs from 'node:fs';
import { SENSE_ACT_EXPECTED_SUMMARY, SENSE_ACT_MODE_POLICY, SenseActRouter, estimateActFlopsSavedPct, selectActExitLoop } from './web/src/sense_act_runtime.js';
import { SENSE_ACT_EXIT_LOOP } from './web/src/onnx_sense.js';
const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const mkEngine = (tag, extra = {}) => ({ calls: [], ...extra, async run(text, mode, opts) { this.calls.push({ text, mode, opts }); if (this.shouldThrow) throw new Error('simulated_shard_failure'); return { output: `${tag}:${mode}:${text}`, tokens: 4, engineTag: tag }; } });
const l4Only = mkEngine('L4'), fallbackRouter = new SenseActRouter({ loop4Engine: l4Only }), fallbackResults = {};
for (const m of req.modes) fallbackResults[m] = await fallbackRouter.run('shobdo', m, { beamSize: 1 });
const l4 = mkEngine('L4'), l3 = mkEngine('L3'), l2 = mkEngine('L2'), fullRouter = new SenseActRouter({ loop4Engine: l4, loop3Engine: l3, loop2Engine: l2 }), fullResults = {};
for (const m of req.modes) fullResults[m] = await fullRouter.run('shobdo', m, { beamSize: 1 });
const u4 = mkEngine('L4'), u3 = mkEngine('L3'), u2Unloaded = mkEngine('L2', { ready: false }), partialRouter = new SenseActRouter({ loop4Engine: u4, loop3Engine: u3, loop2Engine: u2Unloaded });
const escalatedG2p = await partialRouter.run('bangla', '<g2p>');
partialRouter.registerEngine(2, mkEngine('L2_READY', { ready: true }));
const hotLoadedG2p = await partialRouter.run('bangla', '<g2p>');
const err4 = mkEngine('L4'), errRouter = new SenseActRouter({ loop4Engine: err4, loop2Engine: mkEngine('L2_ERR', { shouldThrow: true }) }), recoveredG2p = await errRouter.run('bangla', '<g2p>');
console.log(JSON.stringify({
  policy: SENSE_ACT_MODE_POLICY, summary: SENSE_ACT_EXPECTED_SUMMARY, onnxSenseExitLoop: SENSE_ACT_EXIT_LOOP,
  fallbackResults, fallbackCalls: { l4: l4Only.calls.length, stats: fallbackRouter.stats },
  fullResults, fullCalls: { l2: l2.calls.length, l3: l3.calls.length, l4: l4.calls.length, stats: fullRouter.stats },
  escalatedG2p, hotLoadedG2p, recoveredG2p, errRouterStats: errRouter.stats,
  edgeChecks: { unknownMode: selectActExitLoop('<unknown>'), forceFullDepth: selectActExitLoop('<g2p>', { forceFullDepth: true }), minLoop3: selectActExitLoop('<g2p>', { minLoop: 3 }), forceLoop2: selectActExitLoop('<bn>', { forceLoop: 2 }), avail34ForG2p: selectActExitLoop('<g2p>', { availableLoops: [3, 4] }), flops1of4: estimateActFlopsSavedPct(1, 4), flops2of4: estimateActFlopsSavedPct(2, 4), flops3of4: estimateActFlopsSavedPct(3, 4), flops4of4: estimateActFlopsSavedPct(4, 4), flops2of3: estimateActFlopsSavedPct(2, 3) },
}));""", {"modes": list(SENSE_10_MODES)})

        py_sum = compute_policy_pareto_summary()
        self.assertEqual((out["summary"]["sourceExperiment"], out["summary"]["modesEvaluated"]), ("EXP-INTERP-002", py_sum["modes_evaluated"]))
        for jkey, pkey in (("meanOptimalExitLoop", "mean_optimal_exit_loop"), ("meanRelativeEncoderFlops", "mean_relative_encoder_flops"), ("meanEncoderFlopsSavedPct", "mean_encoder_flops_saved_pct"), ("meanEncoderSpeedupVsLoop4", "mean_encoder_speedup_vs_loop4")):
            self.assertAlmostEqual(out["summary"][jkey], py_sum[pkey], places=6)
        self.assertEqual(set(out["policy"].keys()), set(SENSE_10_MODES))
        for mode in SENSE_10_MODES:
            py_p, js_p = SENSE_ACT_MODE_POLICY[mode], out["policy"][mode]
            self.assertEqual((js_p["targetLoop"], out["onnxSenseExitLoop"][mode], js_p["regime"]), (py_p["target_loop"], py_p["target_loop"], py_p["regime"]))
            for jk, pk in (("flopsSavedPct", "encoder_flops_saved_pct"), ("relativeFlops", "relative_encoder_flops"), ("expectedSpeedup", "expected_speedup_vs_loop4"), ("deltaCerPp", "delta_cer_vs_loop4_pp")):
                self.assertAlmostEqual(js_p[jk], py_p[pk], places=6)

        self.assertEqual((out["fallbackCalls"]["l4"], out["fallbackCalls"]["stats"]["earlyExits"]), (10, 0))
        for mode in SENSE_10_MODES:
            res = out["fallbackResults"][mode]; ap = res["actPolicy"]
            self.assertTrue((res["engineTag"], ap["mode"], ap["targetLoop"], ap["executedLoops"], ap["earlyExited"], ap["flopsSavedPct"]) == ("L4", mode, SENSE_ACT_MODE_POLICY[mode]["target_loop"], 4, False, 0.0) and ap["wallMs"] >= 0.0)
        self.assertEqual((out["fullCalls"]["l2"], out["fullCalls"]["l3"], out["fullCalls"]["l4"], out["fullCalls"]["stats"]["calls"], out["fullCalls"]["stats"]["earlyExits"]), (2, 4, 4, 10, 6))
        realized = []
        for mode in SENSE_10_MODES:
            exp_l, exp_s = SENSE_ACT_MODE_POLICY[mode]["target_loop"], SENSE_ACT_MODE_POLICY[mode]["encoder_flops_saved_pct"]
            res = out["fullResults"][mode]; ap = res["actPolicy"]
            self.assertEqual((res["engineTag"], res["output"], ap["mode"], ap["targetLoop"], ap["executedLoops"], ap["earlyExited"]), (f"L{exp_l}", f"L{exp_l}:{mode}:shobdo", mode, exp_l, exp_l, exp_l < 4))
            self.assertAlmostEqual(ap["flopsSavedPct"], exp_s, places=6); self.assertGreaterEqual(ap["wallMs"], 0.0); realized.append(ap["flopsSavedPct"])
        self.assertAlmostEqual(sum(realized) / len(realized), 20.0, places=6)
        self.assertEqual((out["escalatedG2p"]["engineTag"], out["escalatedG2p"]["actPolicy"]["targetLoop"], out["escalatedG2p"]["actPolicy"]["executedLoops"], out["escalatedG2p"]["actPolicy"]["earlyExited"], out["escalatedG2p"]["actPolicy"]["flopsSavedPct"]), ("L3", 2, 3, True, 25.0))
        self.assertEqual((out["hotLoadedG2p"]["engineTag"], out["hotLoadedG2p"]["actPolicy"]["executedLoops"], out["hotLoadedG2p"]["actPolicy"]["flopsSavedPct"]), ("L2_READY", 2, 50.0))
        self.assertEqual((out["recoveredG2p"]["engineTag"], out["recoveredG2p"]["actPolicy"]["targetLoop"], out["recoveredG2p"]["actPolicy"]["executedLoops"], out["recoveredG2p"]["actPolicy"]["earlyExited"], out["recoveredG2p"]["actPolicy"]["flopsSavedPct"], out["errRouterStats"]["fallbacks"]), ("L4", 2, 4, False, 0.0, 1))
        self.assertEqual(out["edgeChecks"], {"unknownMode": 4, "forceFullDepth": 4, "minLoop3": 3, "forceLoop2": 2, "avail34ForG2p": 3, "flops1of4": 75.0, "flops2of4": 50.0, "flops3of4": 25.0, "flops4of4": 0.0, "flops2of3": 33.3})


if __name__ == "__main__":
    unittest.main()
