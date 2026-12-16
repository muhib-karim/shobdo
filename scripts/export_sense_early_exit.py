#!/usr/bin/env python3
"""Shobdo Sense v2.0 ACT Early-Exit ONNX Slicer and Manifest Emitter.

Top-level imports are strictly Python standard library only.
License: Apache-2.0
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SCHEMA_VERSION = 1
SOURCE_EXPERIMENT_ID = "EXP-INTERP-002"
MANIFEST_FILENAME = "sense_act_manifest.json"
MAX_EDGE_MODEL_BYTES = 30_000_000
DEFAULT_MAX_LOOPS = 4
DEFAULT_SLICED_LOOPS: tuple[int, ...] = (2, 3)
DEFAULT_ENCODER_ONNX = REPO_ROOT / "web" / "models" / "shobdo-sense-encoder-int8.onnx"
DEFAULT_TELEMETRY_JSON = REPO_ROOT / "results" / "telemetry" / "causal_interp_v2.json"

SENSE_10_MODES: tuple[str, ...] = ("<g2p>", "<roman>", "<norm>", "<fix>", "<register>", "<en>", "<dialect>", "<bn>", "<mix>", "<punct>")

_POLICY_ROWS: tuple[tuple[str, int, float, float, float, float, str], ...] = (
    ("<g2p>", 2, 0.5, 50.0, 1.913, -6.93, "early_converging"),
    ("<roman>", 2, 0.5, 50.0, 1.983, -1.23, "early_converging"),
    ("<norm>", 3, 0.75, 25.0, 1.291, -5.31, "deep_reasoning"),
    ("<fix>", 3, 0.75, 25.0, 1.198, 0.0, "deep_reasoning"),
    ("<register>", 3, 0.75, 25.0, 1.725, -0.99, "deep_reasoning"),
    ("<en>", 3, 0.75, 25.0, 1.385, -0.9, "deep_reasoning"),
    ("<dialect>", 4, 1.0, 0.0, 1.0, 0.0, "deep_reasoning"),
    ("<bn>", 4, 1.0, 0.0, 1.0, 0.0, "deep_reasoning"),
    ("<mix>", 4, 1.0, 0.0, 1.0, 0.0, "deep_reasoning"),
    ("<punct>", 4, 1.0, 0.0, 1.0, 0.0, "deep_reasoning"),
)
SENSE_ACT_MODE_POLICY: dict[str, dict[str, Any]] = {
    m: {"target_loop": tl, "relative_encoder_flops": rf, "encoder_flops_saved_pct": fs, "expected_speedup_vs_loop4": sp, "delta_cer_vs_loop4_pp": dc, "regime": rg}
    for m, tl, rf, fs, sp, dc, rg in _POLICY_ROWS
}


def _load_interp_helpers() -> tuple[Any, Any, Any]:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from scripts.colab_exp_causal_interp import build_early_exit_encoder_onnx, discover_sense_encoder_loops, parse_onnx_graph_topology_py
    return discover_sense_encoder_loops, build_early_exit_encoder_onnx, parse_onnx_graph_topology_py


def _assert_finite(obj: Any, path: str = "$") -> None:
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError(f"Non-finite float {obj!r} at {path}")
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_finite(v, f"{path}[{i}]")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_loops_csv(raw: str, max_loops: int = DEFAULT_MAX_LOOPS) -> list[int]:
    """Parse and validate comma-separated early-exit loop indices (1..max_loops-1)."""
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]
    if not parts:
        raise ValueError("--loops must specify at least one exit loop (e.g. 2,3)")
    loops: list[int] = []
    for part in parts:
        try:
            val = int(part)
        except ValueError as exc:
            raise ValueError(f"Invalid integer in --loops: {part!r}") from exc
        if not (1 <= val < max_loops):
            raise ValueError(f"Early-exit loop must be in 1..{max_loops - 1} for a {max_loops}-loop encoder, got {val}")
        if val not in loops:
            loops.append(val)
    return sorted(loops)


def estimate_flops_saved_pct(executed_loops: int, max_loops: int = DEFAULT_MAX_LOOPS) -> float:
    max_l = max(1, int(max_loops))
    return round(100.0 * (max_l - min(max_l, max(1, int(executed_loops)))) / float(max_l), 1)


def compute_policy_pareto_summary(policy: dict[str, dict[str, Any]] = SENSE_ACT_MODE_POLICY) -> dict[str, Any]:
    """Compute exact aggregate ACT Pareto savings across the 10 Sense v2.0 modes."""
    modes = [m for m in SENSE_10_MODES if m in policy]
    n = max(len(modes), 1)
    mean_rel = sum(float(policy[m]["relative_encoder_flops"]) for m in modes) / n
    return {
        "cer_tolerance_pp": 1.0, "modes_evaluated": len(modes),
        "mean_optimal_exit_loop": round(sum(int(policy[m]["target_loop"]) for m in modes) / n, 2),
        "mean_relative_encoder_flops": round(mean_rel, 4),
        "mean_encoder_flops_saved_pct": round(100.0 * (1.0 - mean_rel), 2),
        "mean_encoder_speedup_vs_loop4": round(sum(float(policy[m]["expected_speedup_vs_loop4"]) for m in modes) / n, 3),
        "early_converging_modes": [m for m in modes if int(policy[m]["target_loop"]) <= 2],
        "mid_exit_modes": [m for m in modes if int(policy[m]["target_loop"]) == 3],
        "full_depth_modes": [m for m in modes if int(policy[m]["target_loop"]) >= 4],
    }


def verify_onnx_shard_file(onnx_path: Path, *, max_bytes: int = MAX_EDGE_MODEL_BYTES, expected_outputs: list[str] | None = None) -> dict[str, Any]:
    """Pure-Python ONNX binary audit: SHA-256, < 30 MB cap, 0 ConvInteger, op counts, IO contract."""
    _, _, parse_onnx_graph_topology_py = _load_interp_helpers()
    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX file not found: {onnx_path}")
    file_bytes, topo = onnx_path.stat().st_size, parse_onnx_graph_topology_py(onnx_path, extract_raw=False)
    nodes = topo["nodes"]
    conv_int = sum(1 for n in nodes if n["op"] == "ConvInteger")
    under_cap, zero_ci = (0 < file_bytes < max_bytes), (conv_int == 0)
    outputs_match = True if expected_outputs is None else (list(topo["outputs"]) == list(expected_outputs))
    return {
        "filename": onnx_path.name, "bytes": file_bytes, "mb": round(file_bytes / 1_000_000.0, 2), "sha256": sha256_file(onnx_path),
        "under_30mb": under_cap, "total_nodes": len(nodes), "total_initializers": len(topo["initializers"]),
        "matmul_integer_ops": sum(1 for n in nodes if n["op"] == "MatMulInteger"), "conv_ops": sum(1 for n in nodes if n["op"] == "Conv"),
        "conv_integer_ops": conv_int, "zero_conv_integer": zero_ci, "inputs": list(topo["inputs"]), "outputs": list(topo["outputs"]),
        "cross_kv_outputs_count": len(topo["outputs"]), "outputs_match": outputs_match, "passed": bool(under_cap and zero_ci and outputs_match),
    }


def verify_policy_against_telemetry(telemetry_path: Path) -> dict[str, Any]:
    """Cross-check SENSE_ACT_MODE_POLICY and summary against EXP-INTERP-002 telemetry JSON."""
    if not telemetry_path.is_file():
        return {"checked": False, "path": str(telemetry_path), "parity_ok": False, "mismatches": ["missing_file"]}
    data = json.loads(telemetry_path.read_text(encoding="utf-8"))
    pareto = data["experiments"]["act"]["pareto_summary"]
    per_mode, mismatches = pareto["per_mode_optimal"], []
    field_map = (
        ("target_loop", "optimal_exit_loop", int), ("relative_encoder_flops", "relative_encoder_flops", float),
        ("encoder_flops_saved_pct", "encoder_flops_saved_pct", float), ("expected_speedup_vs_loop4", "encoder_speedup_vs_loop4", float),
        ("delta_cer_vs_loop4_pp", "delta_cer_vs_loop4_pp", float), ("regime", "regime", str),
    )
    for mode in SENSE_10_MODES:
        if mode not in per_mode:
            mismatches.append(f"missing mode {mode} in telemetry")
            continue
        ref, pol = per_mode[mode], SENSE_ACT_MODE_POLICY[mode]
        for pk, rk, cast in field_map:
            got, exp = cast(pol[pk]), cast(ref[rk])
            if (isinstance(got, float) and abs(got - exp) > 1e-6) or (not isinstance(got, float) and got != exp):
                mismatches.append(f"{mode}.{pk}: policy={got!r} telemetry={exp!r}")
    agg = compute_policy_pareto_summary()
    for key in ("modes_evaluated", "mean_optimal_exit_loop", "mean_relative_encoder_flops", "mean_encoder_flops_saved_pct", "mean_encoder_speedup_vs_loop4"):
        if abs(float(agg[key]) - float(pareto[key])) > 1e-6:
            mismatches.append(f"summary.{key}: policy={agg[key]} telemetry={pareto[key]}")
    return {"checked": True, "path": str(telemetry_path), "experiment_id": data.get("experiment_id"), "parity_ok": len(mismatches) == 0, "mismatches": mismatches}


def _run_ort_smoke_verify(shard_onnx: Path, expected_outputs: list[str], seq_len: int = 8) -> dict[str, Any]:
    """Optional ORT CPU forward-pass smoke verification when numpy + onnxruntime are installed."""
    if not (("numpy" in sys.modules or importlib.util.find_spec("numpy") is not None) and ("onnxruntime" in sys.modules or importlib.util.find_spec("onnxruntime") is not None)):
        return {"ran": False, "passed": True, "reason": "onnxruntime_or_numpy_not_installed"}
    import numpy as np, onnxruntime as ort
    sess = ort.InferenceSession(str(shard_onnx), providers=["CPUExecutionProvider"])
    outs = sess.run(None, {"src_ids": np.zeros((1, seq_len), dtype=np.int64), "src_feats": np.zeros((1, seq_len, 20), dtype=np.float32), "src_mask": np.ones((1, seq_len), dtype=np.float32)})
    all_fin, match = all(bool(np.isfinite(a).all()) for a in outs), ([o.name for o in sess.get_outputs()] == list(expected_outputs))
    return {"ran": True, "passed": bool(all_fin and match), "outputs_count": len(outs), "all_finite": all_fin, "names_match": match}


def _shard_filename(encoder_onnx: Path, exit_loop: int) -> str:
    return f"{encoder_onnx.stem}-loop{exit_loop}.onnx"


def _has_onnx_module() -> bool:
    return "onnx" in sys.modules or importlib.util.find_spec("onnx") is not None


def export_sense_early_exit(
    *, encoder_onnx: Path = DEFAULT_ENCODER_ONNX, out_dir: Path | None = None, loops: list[int] | tuple[int, ...] = DEFAULT_SLICED_LOOPS,
    max_loops: int = DEFAULT_MAX_LOOPS, dry_run: bool = False, verify: bool = False, telemetry_json: Path | None = None, max_bytes: int = MAX_EDGE_MODEL_BYTES,
) -> dict[str, Any]:
    """Inspect a 4-loop Sense encoder, optionally slice early-exit ONNX shards, and emit manifest."""
    discover_sense_encoder_loops, build_early_exit_encoder_onnx, _ = _load_interp_helpers()
    encoder_onnx = Path(encoder_onnx)
    if not encoder_onnx.is_file():
        raise FileNotFoundError(f"Sense encoder ONNX not found: {encoder_onnx}")
    sorted_loops = sorted(set(int(l) for l in loops))
    for lnum in sorted_loops:
        if not (1 <= lnum < max_loops):
            raise ValueError(f"Exit loop must be in 1..{max_loops - 1}, got {lnum}")
    src_audit = verify_onnx_shard_file(encoder_onnx, max_bytes=max_bytes)
    discovery = discover_sense_encoder_loops(encoder_onnx, expected_loops=max_loops)
    expected_outputs, expected_inputs_sorted, ee_plan = list(discovery["cross_kv_outputs"]), sorted(discovery["graph_inputs"]), discovery["early_exit_plan"]
    if not dry_run and not _has_onnx_module():
        raise RuntimeError("Python package 'onnx' is required for live ONNX graph surgery. Run with --dry-run locally or install onnx in Colab/dev.")
    effective_out_dir = Path(out_dir) if out_dir is not None else (None if dry_run else encoder_onnx.parent / "sense_act_shards")
    if effective_out_dir is not None:
        effective_out_dir.mkdir(parents=True, exist_ok=True)
    modes_by_loop: dict[int, list[str]] = {lnum: [] for lnum in (*sorted_loops, max_loops)}
    for mode in SENSE_10_MODES:
        modes_by_loop[next((l for l in (*sorted_loops, max_loops) if l >= int(SENSE_ACT_MODE_POLICY[mode]["target_loop"])), max_loops)].append(mode)

    shards: dict[str, dict[str, Any]] = {}
    ort_checked_any, ort_all_passed = False, True
    for lnum in sorted_loops:
        lkey, plan, fname, flops_saved = f"loop_{lnum}", ee_plan[f"loop_{lnum}"], _shard_filename(encoder_onnx, lnum), estimate_flops_saved_pct(lnum, max_loops)
        if dry_run:
            shards[lkey] = {
                "exit_loop": lnum, "filename": fname, "status": "planned_dry_run", "h_tensor": plan["tensor_name"], "modes_served": modes_by_loop[lnum],
                "relative_encoder_flops": plan["relative_encoder_flops"], "encoder_flops_saved_pct": flops_saved, "kept_nodes": int(plan["kept_nodes"]),
                "matmul_integer_ops": int(plan["matmul_integer_ops"]), "conv_ops": int(plan["conv_ops"]), "conv_integer_ops": src_audit["conv_integer_ops"],
                "actual_matmul_ratio": float(plan["actual_matmul_ratio"]), "boundary_inputs": list(plan["boundary_inputs"]),
                "cross_kv_outputs_count": len(expected_outputs), "bytes": None, "mb": None, "sha256": None,
                "estimated_max_bytes": src_audit["bytes"], "under_30mb": bool(src_audit["under_30mb"]),
            }
        else:
            assert effective_out_dir is not None
            dst_onnx = effective_out_dir / fname
            surgery = build_early_exit_encoder_onnx(encoder_onnx, dst_onnx, discovery, exit_loop=lnum)
            audit = verify_onnx_shard_file(dst_onnx, max_bytes=max_bytes, expected_outputs=expected_outputs)
            ort_info: dict[str, Any] = _run_ort_smoke_verify(dst_onnx, expected_outputs) if verify else {"ran": False, "passed": True}
            if verify and ort_info["ran"]:
                ort_checked_any, ort_all_passed = True, ort_all_passed and bool(ort_info["passed"])
            shards[lkey] = {
                "exit_loop": lnum, "filename": fname, "status": "exported", "h_tensor": surgery["h_tensor"], "modes_served": modes_by_loop[lnum],
                "relative_encoder_flops": plan["relative_encoder_flops"], "encoder_flops_saved_pct": flops_saved,
                "kept_nodes": int(audit["total_nodes"]), "kept_initializers": int(audit["total_initializers"]),
                "matmul_integer_ops": int(audit["matmul_integer_ops"]), "conv_ops": int(audit["conv_ops"]), "conv_integer_ops": int(audit["conv_integer_ops"]),
                "actual_matmul_ratio": round(audit["matmul_integer_ops"] / max(src_audit["matmul_integer_ops"], 1), 4),
                "boundary_inputs": sorted(audit["inputs"]), "cross_kv_outputs_count": int(audit["cross_kv_outputs_count"]),
                "bytes": int(audit["bytes"]), "mb": float(audit["mb"]), "sha256": str(audit["sha256"]),
                "under_30mb": bool(audit["under_30mb"]), "ort_verify": ort_info,
            }

    full_key = f"loop_{max_loops}"
    shards[full_key] = {
        "exit_loop": max_loops, "filename": encoder_onnx.name, "status": "source_full", "h_tensor": ee_plan[full_key]["tensor_name"],
        "modes_served": modes_by_loop[max_loops], "relative_encoder_flops": 1.0, "encoder_flops_saved_pct": 0.0,
        "kept_nodes": int(src_audit["total_nodes"]), "kept_initializers": int(src_audit["total_initializers"]),
        "matmul_integer_ops": int(src_audit["matmul_integer_ops"]), "conv_ops": int(src_audit["conv_ops"]), "conv_integer_ops": int(src_audit["conv_integer_ops"]),
        "actual_matmul_ratio": 1.0, "boundary_inputs": sorted(src_audit["inputs"]), "cross_kv_outputs_count": int(src_audit["cross_kv_outputs_count"]),
        "bytes": int(src_audit["bytes"]), "mb": float(src_audit["mb"]), "sha256": str(src_audit["sha256"]), "under_30mb": bool(src_audit["under_30mb"]),
    }

    ok_keys = [f"loop_{l}" for l in (*sorted_loops, max_loops)]
    all_under_30mb = bool(src_audit["under_30mb"]) and all(bool(shards[k]["under_30mb"]) for k in ok_keys)
    zero_ci = (src_audit["conv_integer_ops"] == 0) and all(int(shards[k]["conv_integer_ops"]) == 0 for k in ok_keys)
    monotonic = all(shards[ok_keys[i]]["kept_nodes"] < shards[ok_keys[i + 1]]["kept_nodes"] and shards[ok_keys[i]]["matmul_integer_ops"] <= shards[ok_keys[i + 1]]["matmul_integer_ops"] for i in range(len(ok_keys) - 1))
    io_ok = all(int(shards[k]["cross_kv_outputs_count"]) == len(expected_outputs) and set(shards[k]["boundary_inputs"]).issubset(set(expected_inputs_sorted)) and len(shards[k]["boundary_inputs"]) > 0 for k in ok_keys)
    tel_path = Path(telemetry_json) if telemetry_json is not None else DEFAULT_TELEMETRY_JSON
    telemetry_parity = verify_policy_against_telemetry(tel_path) if (verify and tel_path.is_file()) else {"checked": False, "parity_ok": True, "mismatches": []}
    all_passed = bool(all_under_30mb and zero_ci and monotonic and io_ok and ort_all_passed and telemetry_parity["parity_ok"])

    mode_policy_out, routing_table = {}, {}
    for mode in SENSE_10_MODES:
        pol = SENSE_ACT_MODE_POLICY[mode]
        tloop = int(pol["target_loop"])
        routed = next((l for l in (*sorted_loops, max_loops) if l >= tloop), max_loops)
        routing_table[mode], mode_policy_out[mode] = tloop, {**pol, "shard_key": f"loop_{routed}"}

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "artifact": "sense_act_manifest", "source_experiment": SOURCE_EXPERIMENT_ID,
        "dry_run": bool(dry_run), "max_file_bytes": int(max_bytes), "max_loops": int(max_loops), "sliced_loops": sorted_loops,
        "source_encoder": {**{k: src_audit[k] for k in ("filename", "bytes", "mb", "sha256", "under_30mb", "total_nodes", "total_initializers", "matmul_integer_ops", "conv_ops", "conv_integer_ops")}, "num_loops": int(discovery["num_loops"]), "discovery_method": str(discovery["discovery_method"]), "loop_tensor_map": dict(discovery["loop_tensor_map"]), "graph_inputs": list(discovery["graph_inputs"]), "cross_kv_outputs_count": len(expected_outputs)},
        "pareto_summary": compute_policy_pareto_summary(), "mode_policy": mode_policy_out, "routing_table": routing_table, "shards": shards,
        "verification": {"passed": all_passed, "all_under_30mb": all_under_30mb, "zero_conv_integer": zero_ci, "monotonic_pruning": monotonic, "io_contract_preserved": io_ok, "onnx_runtime_checked": ort_checked_any, "onnx_runtime_passed": ort_all_passed, "telemetry_parity": telemetry_parity},
    }
    _assert_finite(manifest)
    if not all_passed:
        raise RuntimeError(f"Sense ACT early-exit verification failed: {json.dumps(manifest['verification'])}")
    if effective_out_dir is not None:
        mpath = effective_out_dir / MANIFEST_FILENAME
        mpath.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        manifest["manifest_path"] = str(mpath)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Slice a 4-loop INT8 Shobdo Sense encoder into Loop-2/Loop-3 ACT early-exit ONNX shards and emit sense_act_manifest.json.")
    p.add_argument("--encoder-onnx", type=Path, default=DEFAULT_ENCODER_ONNX)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--loops", type=str, default="2,3")
    p.add_argument("--max-loops", type=int, default=DEFAULT_MAX_LOOPS)
    p.add_argument("--telemetry-json", type=Path, default=None)
    for flag in ("--dry-run", "--verify", "--json"):
        p.add_argument(flag, action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        loops = parse_loops_csv(args.loops, max_loops=args.max_loops)
    except ValueError as exc:
        parser.error(str(exc))
    if not args.encoder_onnx.is_file():
        print(f"ERROR: encoder ONNX file not found: {args.encoder_onnx}", file=sys.stderr)
        return 2
    try:
        manifest = export_sense_early_exit(encoder_onnx=args.encoder_onnx, out_dir=args.out_dir, loops=loops, max_loops=args.max_loops, dry_run=args.dry_run, verify=args.verify, telemetry_json=args.telemetry_json)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        src, ps, ver = manifest["source_encoder"], manifest["pareto_summary"], manifest["verification"]
        shard_desc = ", ".join(f"loop_{l}({manifest['shards'][f'loop_{l}']['kept_nodes']}n/{manifest['shards'][f'loop_{l}']['matmul_integer_ops']}mm/-{manifest['shards'][f'loop_{l}']['encoder_flops_saved_pct']:.0f}%)" for l in manifest["sliced_loops"])
        print(f"[Sense ACT {'DRY-RUN' if manifest['dry_run'] else 'EXPORTED'}] src={src['filename']} ({src['mb']:.2f} MB, sha256={src['sha256'][:12]}, ConvInteger={src['conv_integer_ops']}) | shards: {shard_desc} | mean_saved={ps['mean_encoder_flops_saved_pct']:.1f}% speedup={ps['mean_encoder_speedup_vs_loop4']:.2f}x | verified={ver['passed']}")
        if "manifest_path" in manifest:
            print(f"Wrote manifest: {manifest['manifest_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
