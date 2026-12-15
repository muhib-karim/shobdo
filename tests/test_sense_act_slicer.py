"""Unit tests for Sense ACT early-exit slicer (scripts/export_sense_early_exit.py) and JS runtime (web/src/sense_act_runtime.js)."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import py_compile
import re
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SLICER_SCRIPT = REPO_ROOT / "scripts" / "export_sense_early_exit.py"
RUNTIME_JS = REPO_ROOT / "web" / "src" / "sense_act_runtime.js"
TEST_FILE = Path(__file__).resolve()
TELEMETRY_JSON = REPO_ROOT / "results" / "telemetry" / "causal_interp_v2.json"
SHIPPED_ENCODER = REPO_ROOT / "web" / "models" / "shobdo-sense-encoder-int8.onnx"


# Minimal protobuf wire helpers for synthetic ONNX unit testing (zero third-party deps)
def _pb_varint(v: int) -> bytes:
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _pb_tag(field_num: int, wire_type: int) -> bytes:
    return _pb_varint((field_num << 3) | wire_type)


def _pb_bytes(field_num: int, payload: bytes) -> bytes:
    return _pb_tag(field_num, 2) + _pb_varint(len(payload)) + payload


def _pb_str(field_num: int, text: str) -> bytes:
    return _pb_bytes(field_num, text.encode("utf-8"))


def _pb_int(field_num: int, val: int) -> bytes:
    return _pb_tag(field_num, 0) + _pb_varint(val)


def _pb_node(op_type: str, name: str, inputs: list[str], outputs: list[str]) -> bytes:
    body = bytearray()
    for inp in inputs:
        body.extend(_pb_str(1, inp))
    for out in outputs:
        body.extend(_pb_str(2, out))
    body.extend(_pb_str(3, name))
    body.extend(_pb_str(4, op_type))
    return bytes(body)


def _pb_tensor(name: str, dtype: int, dims: list[int], raw_data: bytes) -> bytes:
    body = bytearray()
    for d in dims:
        body.extend(_pb_int(1, d))
    body.extend(_pb_int(2, dtype))
    body.extend(_pb_str(8, name))
    body.extend(_pb_bytes(9, raw_data))
    return bytes(body)


def _serialize_mock_onnx_model(model: types.SimpleNamespace) -> bytes:
    graph = bytearray()
    for n in model.graph.node:
        graph.extend(_pb_bytes(1, _pb_node(n.op_type, n.name, list(n.input), list(n.output))))
    graph.extend(_pb_str(2, "mock_sense_encoder"))
    for t in model.graph.initializer:
        graph.extend(_pb_bytes(5, _pb_tensor(t.name, 1, [4], struct.pack("<4f", 1.0, 1.0, 1.0, 1.0))))
    for vi in model.graph.input:
        graph.extend(_pb_bytes(11, _pb_str(1, vi.name)))
    for vo in model.graph.output:
        graph.extend(_pb_bytes(12, _pb_str(1, vo.name)))
    opset = _pb_str(1, "") + _pb_int(2, 17)
    return _pb_int(1, 9) + _pb_bytes(7, bytes(graph)) + _pb_bytes(8, opset)


def _make_synthetic_4loop_model(include_conv_integer: bool = False) -> types.SimpleNamespace:
    nodes = [
        types.SimpleNamespace(op_type="Add", name="/encoder/embed", input=["src_ids", "src_feats"], output=["inp"]),
        types.SimpleNamespace(op_type="MatMulInteger", name="/loop_0/mm", input=["inp", "w0"], output=["loop_0_hidden"]),
        types.SimpleNamespace(op_type="MatMulInteger", name="/loop_1/mm", input=["loop_0_hidden", "w1"], output=["loop_1_hidden"]),
        types.SimpleNamespace(op_type="MatMulInteger", name="/loop_2/mm", input=["loop_1_hidden", "w2"], output=["loop_2_hidden"]),
        types.SimpleNamespace(op_type="MatMulInteger", name="/loop_3/mm", input=["loop_2_hidden", "w3"], output=["loop_3_hidden"]),
        types.SimpleNamespace(op_type="Pow", name="/encoder/final_norm/Pow", input=["loop_3_hidden", "c_two"], output=["fn_pow"]),
        types.SimpleNamespace(
            op_type="Mul",
            name="/encoder/final_norm/Mul_1",
            input=["fn_pow", "model.encoder.final_norm.weight"],
            output=["fn_scaled"],
        ),
        types.SimpleNamespace(op_type="Mul", name="/encoder/Mul_5", input=["fn_scaled", "src_mask"], output=["enc_out"]),
        types.SimpleNamespace(
            op_type="ConvInteger" if include_conv_integer else "MatMulInteger",
            name="/cross_k_0/proj",
            input=["enc_out", "w_ck"],
            output=["cross_k_0"],
        ),
    ]
    inits = [
        types.SimpleNamespace(name=nm)
        for nm in ("w0", "w1", "w2", "w3", "c_two", "model.encoder.final_norm.weight", "w_ck")
    ]
    inputs = [types.SimpleNamespace(name=nm) for nm in ("src_ids", "src_feats", "src_mask")]
    outputs = [types.SimpleNamespace(name="cross_k_0")]
    vis = [types.SimpleNamespace(name="loop_0_hidden"), types.SimpleNamespace(name="loop_3_hidden")]
    return types.SimpleNamespace(
        graph=types.SimpleNamespace(node=nodes, initializer=inits, input=inputs, output=outputs, value_info=vis)
    )


def _run_node_json(js_code: str, payload: dict) -> dict:
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", js_code],
        input=json.dumps(payload),
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise AssertionError(f"Node ESM failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return json.loads(proc.stdout)


class TestSenseActSlicerAndRuntime(unittest.TestCase):
    def test_static_hygiene_stdlib_imports_loc_budget_and_provenance(self) -> None:
        from scripts.verify_provenance import verify_registry_and_ast

        emdash = chr(0x2014)
        for path in (SLICER_SCRIPT, RUNTIME_JS, TEST_FILE):
            self.assertTrue(path.is_file(), f"Missing owned file: {path}")
            raw = path.read_text(encoding="utf-8")
            self.assertNotIn(emdash, raw, f"Disallowed Unicode em-dash found in {path}")

        # Python slicer: compiles cleanly and strictly stdlib top-level imports
        py_src = SLICER_SCRIPT.read_text(encoding="utf-8")
        tree = ast.parse(py_src, filename=str(SLICER_SCRIPT))
        stdlib_names = set(sys.stdlib_module_names)
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertIn(alias.name.split(".")[0], stdlib_names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertIn(node.module.split(".")[0], stdlib_names)
        with tempfile.TemporaryDirectory() as tmp:
            py_compile.compile(str(SLICER_SCRIPT), cfile=str(Path(tmp) / "slicer.pyc"), doraise=True)

        # JS runtime: <160 LOC, zero external imports, no shobdo-*.onnx/json literals, node --check passes
        js_src = RUNTIME_JS.read_text(encoding="utf-8")
        js_lines = js_src.splitlines()
        self.assertLess(len(js_lines), 160, f"sense_act_runtime.js must be <160 LOC, got {len(js_lines)}")
        self.assertIsNone(re.search(r"^\s*import\s+", js_src, flags=re.MULTILINE), "sense_act_runtime.js must be zero-dep")
        self.assertIsNone(
            re.search(r"shobdo-[a-z0-9_.-]+\.(?:onnx|json(?:\.gz)?)", js_src),
            "sense_act_runtime.js must not hardcode shobdo-*.onnx/json asset literals",
        )
        chk = subprocess.run(["node", "--check", str(RUNTIME_JS)], capture_output=True, text=True)
        self.assertEqual(chk.returncode, 0, chk.stderr)

        prov = verify_registry_and_ast(REPO_ROOT)
        self.assertEqual(prov["violations"], [], f"Provenance violations: {prov['violations']}")

    def test_cli_dry_run_manifest_schema_and_exp_interp_002_parity(self) -> None:
        from scripts.export_sense_early_exit import MAX_EDGE_MODEL_BYTES, SENSE_10_MODES, SENSE_ACT_MODE_POLICY

        # 1. --help exits 0
        hres = subprocess.run([sys.executable, str(SLICER_SCRIPT), "--help"], cwd=str(REPO_ROOT), capture_output=True, text=True)
        self.assertEqual(hres.returncode, 0, hres.stderr)

        # 2. Invalid --loops and missing encoder fail cleanly with exit code 2
        for bad_args in (["--dry-run", "--loops", "0,2"], ["--dry-run", "--loops", "2,4"], ["--dry-run", "--loops", "bad"]):
            bad = subprocess.run([sys.executable, str(SLICER_SCRIPT), *bad_args], cwd=str(REPO_ROOT), capture_output=True, text=True)
            self.assertEqual(bad.returncode, 2, f"Expected rc=2 for {bad_args}, got {bad.returncode}")
        missing = subprocess.run(
            [sys.executable, str(SLICER_SCRIPT), "--dry-run", "--encoder-onnx", "/nonexistent/sense.onnx"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(missing.returncode, 2)

        # 3. Default --dry-run runs cleanly with zero third-party packages and leaves no stray files
        dry = subprocess.run([sys.executable, str(SLICER_SCRIPT), "--dry-run"], cwd=str(REPO_ROOT), capture_output=True, text=True)
        self.assertEqual(dry.returncode, 0, f"stdout={dry.stdout}\nstderr={dry.stderr}")
        self.assertNotIn("\u2014", dry.stdout)
        self.assertIn("mean_saved=20.0%", dry.stdout)
        self.assertIn("speedup=1.35x", dry.stdout)
        self.assertIn("verified=True", dry.stdout)

        # 4. --dry-run --verify --out-dir emits strict finite sense_act_manifest.json
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "act_out"
            res = subprocess.run(
                [sys.executable, str(SLICER_SCRIPT), "--dry-run", "--verify", "--loops", "2,3", "--out-dir", str(out_dir)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, f"stdout={res.stdout}\nstderr={res.stderr}")
            mf_path = out_dir / "sense_act_manifest.json"
            self.assertTrue(mf_path.is_file())
            mf = json.loads(mf_path.read_text(encoding="utf-8"))
            json.dumps(mf, allow_nan=False)

            self.assertEqual(mf["source_experiment"], "EXP-INTERP-002")
            self.assertTrue(mf["dry_run"])
            self.assertEqual(mf["max_file_bytes"], MAX_EDGE_MODEL_BYTES)
            self.assertEqual(mf["sliced_loops"], [2, 3])

            src = mf["source_encoder"]
            self.assertRegex(src["sha256"], r"^[0-9a-f]{64}$")
            self.assertTrue(src["under_30mb"])
            self.assertLess(src["bytes"], MAX_EDGE_MODEL_BYTES)
            self.assertEqual(src["conv_integer_ops"], 0)
            self.assertEqual(src["num_loops"], 4)
            self.assertEqual(src["cross_kv_outputs_count"], 16)
            if SHIPPED_ENCODER.is_file():
                self.assertEqual(src["sha256"], hashlib.sha256(SHIPPED_ENCODER.read_bytes()).hexdigest())

            shards = mf["shards"]
            self.assertEqual(set(shards.keys()), {"loop_2", "loop_3", "loop_4"})
            self.assertEqual(shards["loop_2"]["encoder_flops_saved_pct"], 50.0)
            self.assertEqual(shards["loop_3"]["encoder_flops_saved_pct"], 25.0)
            self.assertEqual(shards["loop_4"]["encoder_flops_saved_pct"], 0.0)
            self.assertEqual(shards["loop_2"]["modes_served"], ["<g2p>", "<roman>"])
            self.assertEqual(shards["loop_3"]["modes_served"], ["<norm>", "<fix>", "<register>", "<en>"])
            self.assertEqual(shards["loop_4"]["modes_served"], ["<dialect>", "<bn>", "<mix>", "<punct>"])
            self.assertEqual(shards["loop_2"]["matmul_integer_ops"], 68)
            self.assertEqual(shards["loop_3"]["matmul_integer_ops"], 92)
            self.assertEqual(shards["loop_4"]["matmul_integer_ops"], 116)
            self.assertEqual(shards["loop_2"]["conv_ops"], 24)
            self.assertEqual(shards["loop_3"]["conv_ops"], 36)
            self.assertEqual(shards["loop_4"]["conv_ops"], 48)
            for lk in ("loop_2", "loop_3", "loop_4"):
                self.assertEqual(shards[lk]["conv_integer_ops"], 0)
                self.assertTrue(shards[lk]["under_30mb"])

            ps = mf["pareto_summary"]
            self.assertEqual(ps["modes_evaluated"], 10)
            self.assertAlmostEqual(ps["mean_optimal_exit_loop"], 3.2, places=6)
            self.assertAlmostEqual(ps["mean_relative_encoder_flops"], 0.8, places=6)
            self.assertAlmostEqual(ps["mean_encoder_flops_saved_pct"], 20.0, places=6)
            self.assertAlmostEqual(ps["mean_encoder_speedup_vs_loop4"], 1.35, places=6)

            ver = mf["verification"]
            self.assertTrue(ver["passed"])
            self.assertTrue(ver["all_under_30mb"])
            self.assertTrue(ver["zero_conv_integer"])
            self.assertTrue(ver["monotonic_pruning"])
            self.assertTrue(ver["io_contract_preserved"])
            self.assertTrue(ver["telemetry_parity"]["checked"])
            self.assertTrue(ver["telemetry_parity"]["parity_ok"])
            self.assertEqual(ver["telemetry_parity"]["mismatches"], [])

            # Independent cross-check against EXP-INTERP-002 telemetry JSON
            tel = json.loads(TELEMETRY_JSON.read_text(encoding="utf-8"))
            ref_pareto = tel["experiments"]["act"]["pareto_summary"]
            self.assertEqual(ps["mean_encoder_flops_saved_pct"], ref_pareto["mean_encoder_flops_saved_pct"])
            self.assertEqual(ps["mean_encoder_speedup_vs_loop4"], ref_pareto["mean_encoder_speedup_vs_loop4"])
            for mode in SENSE_10_MODES:
                ref_m = ref_pareto["per_mode_optimal"][mode]
                self.assertEqual(mf["routing_table"][mode], ref_m["optimal_exit_loop"])
                self.assertEqual(SENSE_ACT_MODE_POLICY[mode]["target_loop"], ref_m["optimal_exit_loop"])
                self.assertAlmostEqual(
                    mf["mode_policy"][mode]["encoder_flops_saved_pct"],
                    ref_m["encoder_flops_saved_pct"],
                    places=6,
                )
                self.assertAlmostEqual(
                    mf["mode_policy"][mode]["expected_speedup_vs_loop4"],
                    ref_m["encoder_speedup_vs_loop4"],
                    places=6,
                )

    def test_mocked_live_onnx_slicing_sha256_and_guard_rejections(self) -> None:
        from scripts.export_sense_early_exit import export_sense_early_exit, verify_onnx_shard_file

        fake_onnx = types.ModuleType("onnx")
        fake_onnx.load = lambda _p: _make_synthetic_4loop_model(include_conv_integer=False)
        fake_onnx.save = lambda m, p: Path(p).write_bytes(_serialize_mock_onnx_model(m))

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            src_path = td / "sense_4loop.onnx"
            src_path.write_bytes(_serialize_mock_onnx_model(_make_synthetic_4loop_model(False)))
            out_dir = td / "sliced"

            # 1. Live export via mocked onnx slices real pruned protobuf files + SHA-256 checksums
            with (
                patch.dict(sys.modules, {"onnx": fake_onnx}),
                patch(
                    "scripts.export_sense_early_exit._run_ort_smoke_verify",
                    return_value={"ran": False, "passed": True, "reason": "mocked_unit_test"},
                ),
            ):
                mf = export_sense_early_exit(
                    encoder_onnx=src_path,
                    out_dir=out_dir,
                    loops=[2, 3],
                    dry_run=False,
                    verify=True,
                )

            self.assertFalse(mf["dry_run"])
            self.assertTrue(mf["verification"]["passed"])
            for lnum, expected_mm in ((2, 3), (3, 4)):
                sh = mf["shards"][f"loop_{lnum}"]
                self.assertEqual(sh["status"], "exported")
                shard_file = out_dir / sh["filename"]
                self.assertTrue(shard_file.is_file())
                self.assertEqual(sh["sha256"], hashlib.sha256(shard_file.read_bytes()).hexdigest())
                self.assertEqual(sh["bytes"], shard_file.stat().st_size)
                self.assertEqual(sh["matmul_integer_ops"], expected_mm)
                self.assertEqual(sh["conv_integer_ops"], 0)
                self.assertTrue(sh["under_30mb"])
            self.assertTrue((out_dir / "sense_act_manifest.json").is_file())

            # 2. Negative guard: ConvInteger op is caught and fails audit
            bad_ci = td / "bad_conv_int.onnx"
            bad_ci.write_bytes(_serialize_mock_onnx_model(_make_synthetic_4loop_model(include_conv_integer=True)))
            ci_audit = verify_onnx_shard_file(bad_ci)
            self.assertEqual(ci_audit["conv_integer_ops"], 1)
            self.assertFalse(ci_audit["zero_conv_integer"])
            self.assertFalse(ci_audit["passed"])

            # 3. Negative guard: Oversized shard fails < 30 MB cap check
            cap_audit = verify_onnx_shard_file(src_path, max_bytes=10)
            self.assertFalse(cap_audit["under_30mb"])
            self.assertFalse(cap_audit["passed"])

    def test_node_esm_sense_act_runtime_all_modes_fallback_dispatch_and_parity(self) -> None:
        from scripts.export_sense_early_exit import SENSE_10_MODES, SENSE_ACT_MODE_POLICY, compute_policy_pareto_summary

        js_script = """
import fs from 'node:fs';
import {
  SENSE_ACT_EXPECTED_SUMMARY,
  SENSE_ACT_MODE_POLICY,
  SenseActRouter,
  estimateActFlopsSavedPct,
  selectActExitLoop,
} from './web/src/sense_act_runtime.js';
import { SENSE_ACT_EXIT_LOOP } from './web/src/onnx_sense.js';

const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const mkEngine = (tag, extra = {}) => ({
  calls: [],
  ...extra,
  async run(text, mode, opts) {
    this.calls.push({ text, mode, opts });
    if (this.shouldThrow) throw new Error('simulated_shard_failure');
    return { output: `${tag}:${mode}:${text}`, tokens: 4, engineTag: tag };
  },
});

// 1. Loop-4 only fallback across all 10 modes
const l4Only = mkEngine('L4');
const fallbackRouter = new SenseActRouter({ loop4Engine: l4Only });
const fallbackResults = {};
for (const m of req.modes) {
  fallbackResults[m] = await fallbackRouter.run('shobdo', m, { beamSize: 1 });
}

// 2. Full Loop-2/3/4 early-exit dispatch across all 10 modes
const l4 = mkEngine('L4'), l3 = mkEngine('L3'), l2 = mkEngine('L2');
const fullRouter = new SenseActRouter({ loop4Engine: l4, loop3Engine: l3, loop2Engine: l2 });
const fullResults = {};
for (const m of req.modes) {
  fullResults[m] = await fullRouter.run('shobdo', m, { beamSize: 1 });
}

// 3. Unloaded Loop-2 escalates to Loop-3, then hot-registering ready Loop-2 restores Loop-2
const u4 = mkEngine('L4'), u3 = mkEngine('L3'), u2Unloaded = mkEngine('L2', { ready: false });
const partialRouter = new SenseActRouter({ loop4Engine: u4, loop3Engine: u3, loop2Engine: u2Unloaded });
const escalatedG2p = await partialRouter.run('bangla', '<g2p>');
partialRouter.registerEngine(2, mkEngine('L2_READY', { ready: true }));
const hotLoadedG2p = await partialRouter.run('bangla', '<g2p>');

// 4. Runtime failure in Loop-2 falls back cleanly to Loop-4
const err4 = mkEngine('L4'), err2 = mkEngine('L2_ERR', { shouldThrow: true });
const errRouter = new SenseActRouter({ loop4Engine: err4, loop2Engine: err2 });
const recoveredG2p = await errRouter.run('bangla', '<g2p>');

// 5. selectActExitLoop & estimateActFlopsSavedPct edge cases
const edgeChecks = {
  unknownMode: selectActExitLoop('<unknown>'),
  forceFullDepth: selectActExitLoop('<g2p>', { forceFullDepth: true }),
  minLoop3: selectActExitLoop('<g2p>', { minLoop: 3 }),
  forceLoop2: selectActExitLoop('<bn>', { forceLoop: 2 }),
  avail34ForG2p: selectActExitLoop('<g2p>', { availableLoops: [3, 4] }),
  flops1of4: estimateActFlopsSavedPct(1, 4),
  flops2of4: estimateActFlopsSavedPct(2, 4),
  flops3of4: estimateActFlopsSavedPct(3, 4),
  flops4of4: estimateActFlopsSavedPct(4, 4),
  flops2of3: estimateActFlopsSavedPct(2, 3),
};

console.log(JSON.stringify({
  policy: SENSE_ACT_MODE_POLICY,
  summary: SENSE_ACT_EXPECTED_SUMMARY,
  onnxSenseExitLoop: SENSE_ACT_EXIT_LOOP,
  fallbackResults,
  fallbackCalls: { l4: l4Only.calls.length, stats: fallbackRouter.stats },
  fullResults,
  fullCalls: { l2: l2.calls.length, l3: l3.calls.length, l4: l4.calls.length, stats: fullRouter.stats },
  escalatedG2p,
  hotLoadedG2p,
  recoveredG2p,
  errRouterStats: errRouter.stats,
  edgeChecks,
}));
"""
        out = _run_node_json(js_script, {"modes": list(SENSE_10_MODES)})

        # Exact Python <-> JS policy & summary parity across all 10 modes
        py_summary = compute_policy_pareto_summary()
        self.assertEqual(out["summary"]["sourceExperiment"], "EXP-INTERP-002")
        self.assertEqual(out["summary"]["modesEvaluated"], py_summary["modes_evaluated"])
        self.assertAlmostEqual(out["summary"]["meanOptimalExitLoop"], py_summary["mean_optimal_exit_loop"], places=6)
        self.assertAlmostEqual(out["summary"]["meanRelativeEncoderFlops"], py_summary["mean_relative_encoder_flops"], places=6)
        self.assertAlmostEqual(out["summary"]["meanEncoderFlopsSavedPct"], py_summary["mean_encoder_flops_saved_pct"], places=6)
        self.assertAlmostEqual(out["summary"]["meanEncoderSpeedupVsLoop4"], py_summary["mean_encoder_speedup_vs_loop4"], places=6)

        self.assertEqual(set(out["policy"].keys()), set(SENSE_10_MODES))
        for mode in SENSE_10_MODES:
            py_p = SENSE_ACT_MODE_POLICY[mode]
            js_p = out["policy"][mode]
            self.assertEqual(js_p["targetLoop"], py_p["target_loop"])
            self.assertEqual(out["onnxSenseExitLoop"][mode], py_p["target_loop"])
            self.assertAlmostEqual(js_p["flopsSavedPct"], py_p["encoder_flops_saved_pct"], places=6)
            self.assertAlmostEqual(js_p["relativeFlops"], py_p["relative_encoder_flops"], places=6)
            self.assertAlmostEqual(js_p["expectedSpeedup"], py_p["expected_speedup_vs_loop4"], places=6)
            self.assertAlmostEqual(js_p["deltaCerPp"], py_p["delta_cer_vs_loop4_pp"], places=6)
            self.assertEqual(js_p["regime"], py_p["regime"])

        # Loop-4 only fallback checks across all 10 modes
        self.assertEqual(out["fallbackCalls"]["l4"], 10)
        self.assertEqual(out["fallbackCalls"]["stats"]["earlyExits"], 0)
        for mode in SENSE_10_MODES:
            res = out["fallbackResults"][mode]
            ap = res["actPolicy"]
            self.assertEqual(res["engineTag"], "L4")
            self.assertEqual(ap["mode"], mode)
            self.assertEqual(ap["targetLoop"], SENSE_ACT_MODE_POLICY[mode]["target_loop"])
            self.assertEqual(ap["executedLoops"], 4)
            self.assertFalse(ap["earlyExited"])
            self.assertEqual(ap["flopsSavedPct"], 0.0)
            self.assertGreaterEqual(ap["wallMs"], 0.0)

        # Full Loop-2/3/4 early-exit dispatch checks across all 10 modes
        self.assertEqual(out["fullCalls"]["l2"], 2)
        self.assertEqual(out["fullCalls"]["l3"], 4)
        self.assertEqual(out["fullCalls"]["l4"], 4)
        self.assertEqual(out["fullCalls"]["stats"]["calls"], 10)
        self.assertEqual(out["fullCalls"]["stats"]["earlyExits"], 6)
        realized_saved: list[float] = []
        for mode in SENSE_10_MODES:
            expected_loop = SENSE_ACT_MODE_POLICY[mode]["target_loop"]
            expected_saved = SENSE_ACT_MODE_POLICY[mode]["encoder_flops_saved_pct"]
            res = out["fullResults"][mode]
            ap = res["actPolicy"]
            self.assertEqual(res["engineTag"], f"L{expected_loop}")
            self.assertEqual(res["output"], f"L{expected_loop}:{mode}:shobdo")
            self.assertEqual(ap["mode"], mode)
            self.assertEqual(ap["targetLoop"], expected_loop)
            self.assertEqual(ap["executedLoops"], expected_loop)
            self.assertEqual(ap["earlyExited"], expected_loop < 4)
            self.assertAlmostEqual(ap["flopsSavedPct"], expected_saved, places=6)
            self.assertGreaterEqual(ap["wallMs"], 0.0)
            realized_saved.append(ap["flopsSavedPct"])
        self.assertAlmostEqual(sum(realized_saved) / len(realized_saved), 20.0, places=6)

        # Partial unloaded escalation, hot registration, and error fallback
        self.assertEqual(out["escalatedG2p"]["engineTag"], "L3")
        self.assertEqual(out["escalatedG2p"]["actPolicy"]["targetLoop"], 2)
        self.assertEqual(out["escalatedG2p"]["actPolicy"]["executedLoops"], 3)
        self.assertTrue(out["escalatedG2p"]["actPolicy"]["earlyExited"])
        self.assertEqual(out["escalatedG2p"]["actPolicy"]["flopsSavedPct"], 25.0)

        self.assertEqual(out["hotLoadedG2p"]["engineTag"], "L2_READY")
        self.assertEqual(out["hotLoadedG2p"]["actPolicy"]["executedLoops"], 2)
        self.assertEqual(out["hotLoadedG2p"]["actPolicy"]["flopsSavedPct"], 50.0)

        self.assertEqual(out["recoveredG2p"]["engineTag"], "L4")
        self.assertEqual(out["recoveredG2p"]["actPolicy"]["targetLoop"], 2)
        self.assertEqual(out["recoveredG2p"]["actPolicy"]["executedLoops"], 4)
        self.assertFalse(out["recoveredG2p"]["actPolicy"]["earlyExited"])
        self.assertEqual(out["recoveredG2p"]["actPolicy"]["flopsSavedPct"], 0.0)
        self.assertEqual(out["errRouterStats"]["fallbacks"], 1)

        # Edge cases
        ec = out["edgeChecks"]
        self.assertEqual(ec["unknownMode"], 4)
        self.assertEqual(ec["forceFullDepth"], 4)
        self.assertEqual(ec["minLoop3"], 3)
        self.assertEqual(ec["forceLoop2"], 2)
        self.assertEqual(ec["avail34ForG2p"], 3)
        self.assertEqual(ec["flops1of4"], 75.0)
        self.assertEqual(ec["flops2of4"], 50.0)
        self.assertEqual(ec["flops3of4"], 25.0)
        self.assertEqual(ec["flops4of4"], 0.0)
        self.assertEqual(ec["flops2of3"], 33.3)


if __name__ == "__main__":
    unittest.main()
