#!/usr/bin/env python3
"""Shobdo Sense v2.0 ACT Early-Exit ONNX Slicer and Manifest Emitter.

Slices any 4-loop INT8 Shobdo Sense encoder ONNX graph into verified Loop-2 (-50% FLOPs,
for <g2p>/<roman>) and Loop-3 (-25% FLOPs, for <norm>/<fix>/<register>/<en>) early-exit
ONNX shards via graph surgery (build_early_exit_encoder_onnx), and emits
sense_act_manifest.json with EXP-INTERP-002 routing policy, SHA-256 checksums,
< 30 MB cap verification, and 0 ConvInteger enforcement.

Top-level imports are strictly Python standard library only. Supports --dry-run locally
with zero third-party packages installed.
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

SENSE_10_MODES: tuple[str, ...] = (
    "<g2p>",
    "<roman>",
    "<norm>",
    "<fix>",
    "<register>",
    "<en>",
    "<dialect>",
    "<bn>",
    "<mix>",
    "<punct>",
)

# Exact EXP-INTERP-002 ACT Pareto policy (<1.0 pp CER tolerance vs Loop-4).
# Mean across 10 modes: optimal loop 3.2, relative FLOPs 0.80 (20.0% saved), 1.35x speedup.
SENSE_ACT_MODE_POLICY: dict[str, dict[str, Any]] = {
    "<g2p>": {
        "target_loop": 2,
        "relative_encoder_flops": 0.5,
        "encoder_flops_saved_pct": 50.0,
        "expected_speedup_vs_loop4": 1.913,
        "delta_cer_vs_loop4_pp": -6.93,
        "regime": "early_converging",
    },
    "<roman>": {
        "target_loop": 2,
        "relative_encoder_flops": 0.5,
        "encoder_flops_saved_pct": 50.0,
        "expected_speedup_vs_loop4": 1.983,
        "delta_cer_vs_loop4_pp": -1.23,
        "regime": "early_converging",
    },
    "<norm>": {
        "target_loop": 3,
        "relative_encoder_flops": 0.75,
        "encoder_flops_saved_pct": 25.0,
        "expected_speedup_vs_loop4": 1.291,
        "delta_cer_vs_loop4_pp": -5.31,
        "regime": "deep_reasoning",
    },
    "<fix>": {
        "target_loop": 3,
        "relative_encoder_flops": 0.75,
        "encoder_flops_saved_pct": 25.0,
        "expected_speedup_vs_loop4": 1.198,
        "delta_cer_vs_loop4_pp": 0.0,
        "regime": "deep_reasoning",
    },
    "<register>": {
        "target_loop": 3,
        "relative_encoder_flops": 0.75,
        "encoder_flops_saved_pct": 25.0,
        "expected_speedup_vs_loop4": 1.725,
        "delta_cer_vs_loop4_pp": -0.99,
        "regime": "deep_reasoning",
    },
    "<en>": {
        "target_loop": 3,
        "relative_encoder_flops": 0.75,
        "encoder_flops_saved_pct": 25.0,
        "expected_speedup_vs_loop4": 1.385,
        "delta_cer_vs_loop4_pp": -0.9,
        "regime": "deep_reasoning",
    },
    "<dialect>": {
        "target_loop": 4,
        "relative_encoder_flops": 1.0,
        "encoder_flops_saved_pct": 0.0,
        "expected_speedup_vs_loop4": 1.0,
        "delta_cer_vs_loop4_pp": 0.0,
        "regime": "deep_reasoning",
    },
    "<bn>": {
        "target_loop": 4,
        "relative_encoder_flops": 1.0,
        "encoder_flops_saved_pct": 0.0,
        "expected_speedup_vs_loop4": 1.0,
        "delta_cer_vs_loop4_pp": 0.0,
        "regime": "deep_reasoning",
    },
    "<mix>": {
        "target_loop": 4,
        "relative_encoder_flops": 1.0,
        "encoder_flops_saved_pct": 0.0,
        "expected_speedup_vs_loop4": 1.0,
        "delta_cer_vs_loop4_pp": 0.0,
        "regime": "deep_reasoning",
    },
    "<punct>": {
        "target_loop": 4,
        "relative_encoder_flops": 1.0,
        "encoder_flops_saved_pct": 0.0,
        "expected_speedup_vs_loop4": 1.0,
        "delta_cer_vs_loop4_pp": 0.0,
        "regime": "deep_reasoning",
    },
}


def _load_interp_helpers() -> tuple[Any, Any, Any]:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from scripts.colab_exp_causal_interp import (
        build_early_exit_encoder_onnx,
        discover_sense_encoder_loops,
        parse_onnx_graph_topology_py,
    )

    return (
        discover_sense_encoder_loops,
        build_early_exit_encoder_onnx,
        parse_onnx_graph_topology_py,
    )


def _assert_finite(obj: Any, path: str = "$") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float {obj!r} at {path}")
    elif isinstance(obj, dict):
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
            raise ValueError(
                f"Early-exit loop must be in 1..{max_loops - 1} for a {max_loops}-loop encoder, got {val}"
            )
        if val not in loops:
            loops.append(val)
    loops.sort()
    return loops


def estimate_flops_saved_pct(executed_loops: int, max_loops: int = DEFAULT_MAX_LOOPS) -> float:
    max_l = max(1, int(max_loops))
    exec_l = min(max_l, max(1, int(executed_loops)))
    return round(100.0 * (max_l - exec_l) / float(max_l), 1)


def compute_policy_pareto_summary(
    policy: dict[str, dict[str, Any]] = SENSE_ACT_MODE_POLICY,
) -> dict[str, Any]:
    """Compute exact aggregate ACT Pareto savings across the 10 Sense v2.0 modes."""
    modes = [m for m in SENSE_10_MODES if m in policy]
    n = max(len(modes), 1)
    loops = [int(policy[m]["target_loop"]) for m in modes]
    rel_flops = [float(policy[m]["relative_encoder_flops"]) for m in modes]
    speedups = [float(policy[m]["expected_speedup_vs_loop4"]) for m in modes]
    mean_rel = sum(rel_flops) / n
    return {
        "cer_tolerance_pp": 1.0,
        "modes_evaluated": len(modes),
        "mean_optimal_exit_loop": round(sum(loops) / n, 2),
        "mean_relative_encoder_flops": round(mean_rel, 4),
        "mean_encoder_flops_saved_pct": round(100.0 * (1.0 - mean_rel), 2),
        "mean_encoder_speedup_vs_loop4": round(sum(speedups) / n, 3),
        "early_converging_modes": [m for m in modes if int(policy[m]["target_loop"]) <= 2],
        "mid_exit_modes": [m for m in modes if int(policy[m]["target_loop"]) == 3],
        "full_depth_modes": [m for m in modes if int(policy[m]["target_loop"]) >= 4],
    }


def verify_onnx_shard_file(
    onnx_path: Path,
    *,
    max_bytes: int = MAX_EDGE_MODEL_BYTES,
    expected_outputs: list[str] | None = None,
) -> dict[str, Any]:
    """Pure-Python ONNX binary audit: SHA-256, < 30 MB cap, 0 ConvInteger, op counts, IO contract."""
    _, _, parse_onnx_graph_topology_py = _load_interp_helpers()
    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX file not found: {onnx_path}")
    file_bytes = onnx_path.stat().st_size
    topo = parse_onnx_graph_topology_py(onnx_path, extract_raw=False)
    nodes = topo["nodes"]
    conv_integer_ops = sum(1 for n in nodes if n["op"] == "ConvInteger")
    matmul_integer_ops = sum(1 for n in nodes if n["op"] == "MatMulInteger")
    conv_ops = sum(1 for n in nodes if n["op"] == "Conv")
    under_cap = 0 < file_bytes < max_bytes
    zero_ci = conv_integer_ops == 0
    outputs_match = True if expected_outputs is None else (list(topo["outputs"]) == list(expected_outputs))
    return {
        "filename": onnx_path.name,
        "bytes": file_bytes,
        "mb": round(file_bytes / 1_000_000.0, 2),
        "sha256": sha256_file(onnx_path),
        "under_30mb": under_cap,
        "total_nodes": len(nodes),
        "total_initializers": len(topo["initializers"]),
        "matmul_integer_ops": matmul_integer_ops,
        "conv_ops": conv_ops,
        "conv_integer_ops": conv_integer_ops,
        "zero_conv_integer": zero_ci,
        "inputs": list(topo["inputs"]),
        "outputs": list(topo["outputs"]),
        "cross_kv_outputs_count": len(topo["outputs"]),
        "outputs_match": outputs_match,
        "passed": bool(under_cap and zero_ci and outputs_match),
    }


def verify_policy_against_telemetry(telemetry_path: Path) -> dict[str, Any]:
    """Cross-check SENSE_ACT_MODE_POLICY and summary against EXP-INTERP-002 telemetry JSON."""
    if not telemetry_path.is_file():
        return {"checked": False, "path": str(telemetry_path), "parity_ok": False, "mismatches": ["missing_file"]}
    data = json.loads(telemetry_path.read_text(encoding="utf-8"))
    pareto = data["experiments"]["act"]["pareto_summary"]
    per_mode = pareto["per_mode_optimal"]
    mismatches: list[str] = []

    for mode in SENSE_10_MODES:
        if mode not in per_mode:
            mismatches.append(f"missing mode {mode} in telemetry")
            continue
        ref = per_mode[mode]
        pol = SENSE_ACT_MODE_POLICY[mode]
        checks = (
            ("target_loop", int(pol["target_loop"]), int(ref["optimal_exit_loop"])),
            ("relative_encoder_flops", float(pol["relative_encoder_flops"]), float(ref["relative_encoder_flops"])),
            ("encoder_flops_saved_pct", float(pol["encoder_flops_saved_pct"]), float(ref["encoder_flops_saved_pct"])),
            ("expected_speedup_vs_loop4", float(pol["expected_speedup_vs_loop4"]), float(ref["encoder_speedup_vs_loop4"])),
            ("delta_cer_vs_loop4_pp", float(pol["delta_cer_vs_loop4_pp"]), float(ref["delta_cer_vs_loop4_pp"])),
            ("regime", str(pol["regime"]), str(ref["regime"])),
        )
        for field, got, exp in checks:
            if isinstance(got, float):
                if abs(got - exp) > 1e-6:
                    mismatches.append(f"{mode}.{field}: policy={got} telemetry={exp}")
            elif got != exp:
                mismatches.append(f"{mode}.{field}: policy={got!r} telemetry={exp!r}")

    agg = compute_policy_pareto_summary()
    for key in (
        "modes_evaluated",
        "mean_optimal_exit_loop",
        "mean_relative_encoder_flops",
        "mean_encoder_flops_saved_pct",
        "mean_encoder_speedup_vs_loop4",
    ):
        if abs(float(agg[key]) - float(pareto[key])) > 1e-6:
            mismatches.append(f"summary.{key}: policy={agg[key]} telemetry={pareto[key]}")

    return {
        "checked": True,
        "path": str(telemetry_path),
        "experiment_id": data.get("experiment_id"),
        "parity_ok": len(mismatches) == 0,
        "mismatches": mismatches,
    }


def _run_ort_smoke_verify(shard_onnx: Path, expected_outputs: list[str], seq_len: int = 8) -> dict[str, Any]:
    """Optional ORT CPU forward-pass smoke verification when numpy + onnxruntime are installed."""
    has_np = "numpy" in sys.modules or importlib.util.find_spec("numpy") is not None
    has_ort = "onnxruntime" in sys.modules or importlib.util.find_spec("onnxruntime") is not None
    if not (has_np and has_ort):
        return {"ran": False, "passed": True, "reason": "onnxruntime_or_numpy_not_installed"}

    import numpy as np
    import onnxruntime as ort

    sess = ort.InferenceSession(str(shard_onnx), providers=["CPUExecutionProvider"])
    feeds = {
        "src_ids": np.zeros((1, seq_len), dtype=np.int64),
        "src_feats": np.zeros((1, seq_len, 20), dtype=np.float32),
        "src_mask": np.ones((1, seq_len), dtype=np.float32),
    }
    out_names = [o.name for o in sess.get_outputs()]
    outs = sess.run(None, feeds)
    all_finite = all(bool(np.isfinite(arr).all()) for arr in outs)
    names_match = out_names == list(expected_outputs)
    return {
        "ran": True,
        "passed": bool(all_finite and names_match),
        "outputs_count": len(outs),
        "all_finite": all_finite,
        "names_match": names_match,
    }


def _shard_filename(encoder_onnx: Path, exit_loop: int) -> str:
    return f"{encoder_onnx.stem}-loop{exit_loop}.onnx"


def _has_onnx_module() -> bool:
    return "onnx" in sys.modules or importlib.util.find_spec("onnx") is not None


def export_sense_early_exit(
    *,
    encoder_onnx: Path = DEFAULT_ENCODER_ONNX,
    out_dir: Path | None = None,
    loops: list[int] | tuple[int, ...] = DEFAULT_SLICED_LOOPS,
    max_loops: int = DEFAULT_MAX_LOOPS,
    dry_run: bool = False,
    verify: bool = False,
    telemetry_json: Path | None = None,
    max_bytes: int = MAX_EDGE_MODEL_BYTES,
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
    expected_outputs = list(discovery["cross_kv_outputs"])
    expected_inputs_sorted = sorted(discovery["graph_inputs"])
    ee_plan = discovery["early_exit_plan"]

    if not dry_run and not _has_onnx_module():
        raise RuntimeError(
            "Python package 'onnx' is required for live ONNX graph surgery. "
            "Run with --dry-run locally (zero third-party deps) or install onnx in Colab/dev."
        )

    effective_out_dir = Path(out_dir) if out_dir is not None else (None if dry_run else encoder_onnx.parent / "sense_act_shards")
    if effective_out_dir is not None:
        effective_out_dir.mkdir(parents=True, exist_ok=True)

    modes_by_loop: dict[int, list[str]] = {lnum: [] for lnum in (*sorted_loops, max_loops)}
    for mode in SENSE_10_MODES:
        tloop = int(SENSE_ACT_MODE_POLICY[mode]["target_loop"])
        routed = next((l for l in (*sorted_loops, max_loops) if l >= tloop), max_loops)
        modes_by_loop[routed].append(mode)

    shards: dict[str, dict[str, Any]] = {}
    ort_checked_any = False
    ort_all_passed = True

    for lnum in sorted_loops:
        lkey = f"loop_{lnum}"
        plan = ee_plan[lkey]
        fname = _shard_filename(encoder_onnx, lnum)
        flops_saved = estimate_flops_saved_pct(lnum, max_loops)

        if dry_run:
            shards[lkey] = {
                "exit_loop": lnum,
                "filename": fname,
                "status": "planned_dry_run",
                "h_tensor": plan["tensor_name"],
                "modes_served": modes_by_loop[lnum],
                "relative_encoder_flops": plan["relative_encoder_flops"],
                "encoder_flops_saved_pct": flops_saved,
                "kept_nodes": int(plan["kept_nodes"]),
                "matmul_integer_ops": int(plan["matmul_integer_ops"]),
                "conv_ops": int(plan["conv_ops"]),
                "conv_integer_ops": 0 if src_audit["conv_integer_ops"] == 0 else src_audit["conv_integer_ops"],
                "actual_matmul_ratio": float(plan["actual_matmul_ratio"]),
                "boundary_inputs": list(plan["boundary_inputs"]),
                "cross_kv_outputs_count": len(expected_outputs),
                "bytes": None,
                "mb": None,
                "sha256": None,
                "estimated_max_bytes": src_audit["bytes"],
                "under_30mb": bool(src_audit["under_30mb"]),
            }
        else:
            assert effective_out_dir is not None
            dst_onnx = effective_out_dir / fname
            surgery = build_early_exit_encoder_onnx(encoder_onnx, dst_onnx, discovery, exit_loop=lnum)
            audit = verify_onnx_shard_file(dst_onnx, max_bytes=max_bytes, expected_outputs=expected_outputs)
            ort_info: dict[str, Any] = {"ran": False, "passed": True}
            if verify:
                ort_info = _run_ort_smoke_verify(dst_onnx, expected_outputs)
                if ort_info["ran"]:
                    ort_checked_any = True
                    ort_all_passed = ort_all_passed and bool(ort_info["passed"])

            shards[lkey] = {
                "exit_loop": lnum,
                "filename": fname,
                "status": "exported",
                "h_tensor": surgery["h_tensor"],
                "modes_served": modes_by_loop[lnum],
                "relative_encoder_flops": plan["relative_encoder_flops"],
                "encoder_flops_saved_pct": flops_saved,
                "kept_nodes": int(audit["total_nodes"]),
                "kept_initializers": int(audit["total_initializers"]),
                "matmul_integer_ops": int(audit["matmul_integer_ops"]),
                "conv_ops": int(audit["conv_ops"]),
                "conv_integer_ops": int(audit["conv_integer_ops"]),
                "actual_matmul_ratio": round(
                    audit["matmul_integer_ops"] / max(src_audit["matmul_integer_ops"], 1), 4
                ),
                "boundary_inputs": sorted(audit["inputs"]),
                "cross_kv_outputs_count": int(audit["cross_kv_outputs_count"]),
                "bytes": int(audit["bytes"]),
                "mb": float(audit["mb"]),
                "sha256": str(audit["sha256"]),
                "under_30mb": bool(audit["under_30mb"]),
                "ort_verify": ort_info,
            }

    # Source full-depth Loop-4 shard reference
    full_key = f"loop_{max_loops}"
    full_plan = ee_plan[full_key]
    shards[full_key] = {
        "exit_loop": max_loops,
        "filename": encoder_onnx.name,
        "status": "source_full",
        "h_tensor": full_plan["tensor_name"],
        "modes_served": modes_by_loop[max_loops],
        "relative_encoder_flops": 1.0,
        "encoder_flops_saved_pct": 0.0,
        "kept_nodes": int(src_audit["total_nodes"]),
        "kept_initializers": int(src_audit["total_initializers"]),
        "matmul_integer_ops": int(src_audit["matmul_integer_ops"]),
        "conv_ops": int(src_audit["conv_ops"]),
        "conv_integer_ops": int(src_audit["conv_integer_ops"]),
        "actual_matmul_ratio": 1.0,
        "boundary_inputs": sorted(src_audit["inputs"]),
        "cross_kv_outputs_count": int(src_audit["cross_kv_outputs_count"]),
        "bytes": int(src_audit["bytes"]),
        "mb": float(src_audit["mb"]),
        "sha256": str(src_audit["sha256"]),
        "under_30mb": bool(src_audit["under_30mb"]),
    }

    # Structural & production invariants
    ordered_keys = [f"loop_{l}" for l in (*sorted_loops, max_loops)]
    all_under_30mb = bool(src_audit["under_30mb"]) and all(bool(shards[k]["under_30mb"]) for k in ordered_keys)
    zero_conv_integer = (src_audit["conv_integer_ops"] == 0) and all(
        int(shards[k]["conv_integer_ops"]) == 0 for k in ordered_keys
    )
    monotonic_pruning = all(
        shards[ordered_keys[i]]["kept_nodes"] < shards[ordered_keys[i + 1]]["kept_nodes"]
        and shards[ordered_keys[i]]["matmul_integer_ops"] <= shards[ordered_keys[i + 1]]["matmul_integer_ops"]
        for i in range(len(ordered_keys) - 1)
    )
    io_contract_preserved = all(
        int(shards[k]["cross_kv_outputs_count"]) == len(expected_outputs)
        and set(shards[k]["boundary_inputs"]).issubset(set(expected_inputs_sorted))
        and len(shards[k]["boundary_inputs"]) > 0
        for k in ordered_keys
    )

    tel_path = Path(telemetry_json) if telemetry_json is not None else DEFAULT_TELEMETRY_JSON
    telemetry_parity: dict[str, Any] = {"checked": False, "parity_ok": True, "mismatches": []}
    if verify and tel_path.is_file():
        telemetry_parity = verify_policy_against_telemetry(tel_path)

    all_passed = bool(
        all_under_30mb
        and zero_conv_integer
        and monotonic_pruning
        and io_contract_preserved
        and ort_all_passed
        and telemetry_parity["parity_ok"]
    )

    mode_policy_out: dict[str, dict[str, Any]] = {}
    routing_table: dict[str, int] = {}
    for mode in SENSE_10_MODES:
        pol = SENSE_ACT_MODE_POLICY[mode]
        tloop = int(pol["target_loop"])
        routed = next((l for l in (*sorted_loops, max_loops) if l >= tloop), max_loops)
        routing_table[mode] = tloop
        mode_policy_out[mode] = {
            **pol,
            "shard_key": f"loop_{routed}",
        }

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "artifact": "sense_act_manifest",
        "source_experiment": SOURCE_EXPERIMENT_ID,
        "dry_run": bool(dry_run),
        "max_file_bytes": int(max_bytes),
        "max_loops": int(max_loops),
        "sliced_loops": sorted_loops,
        "source_encoder": {
            "filename": src_audit["filename"],
            "bytes": src_audit["bytes"],
            "mb": src_audit["mb"],
            "sha256": src_audit["sha256"],
            "under_30mb": src_audit["under_30mb"],
            "total_nodes": src_audit["total_nodes"],
            "total_initializers": src_audit["total_initializers"],
            "matmul_integer_ops": src_audit["matmul_integer_ops"],
            "conv_ops": src_audit["conv_ops"],
            "conv_integer_ops": src_audit["conv_integer_ops"],
            "num_loops": int(discovery["num_loops"]),
            "discovery_method": str(discovery["discovery_method"]),
            "loop_tensor_map": dict(discovery["loop_tensor_map"]),
            "graph_inputs": list(discovery["graph_inputs"]),
            "cross_kv_outputs_count": len(expected_outputs),
        },
        "pareto_summary": compute_policy_pareto_summary(),
        "mode_policy": mode_policy_out,
        "routing_table": routing_table,
        "shards": shards,
        "verification": {
            "passed": all_passed,
            "all_under_30mb": all_under_30mb,
            "zero_conv_integer": zero_conv_integer,
            "monotonic_pruning": monotonic_pruning,
            "io_contract_preserved": io_contract_preserved,
            "onnx_runtime_checked": ort_checked_any,
            "onnx_runtime_passed": ort_all_passed,
            "telemetry_parity": telemetry_parity,
        },
    }

    _assert_finite(manifest)
    if not all_passed:
        raise RuntimeError(f"Sense ACT early-exit verification failed: {json.dumps(manifest['verification'])}")

    if effective_out_dir is not None:
        manifest_path = effective_out_dir / MANIFEST_FILENAME
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        manifest["manifest_path"] = str(manifest_path)

    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Slice a 4-loop INT8 Shobdo Sense encoder into Loop-2/Loop-3 ACT early-exit "
            "ONNX shards and emit sense_act_manifest.json."
        )
    )
    parser.add_argument(
        "--encoder-onnx",
        type=Path,
        default=DEFAULT_ENCODER_ONNX,
        help="Path to 4-loop INT8 Sense encoder ONNX (default: web/models/shobdo-sense-encoder-int8.onnx).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for sliced ONNX shards and sense_act_manifest.json.",
    )
    parser.add_argument(
        "--loops",
        type=str,
        default="2,3",
        help="Comma-separated early-exit loop indices to slice (default: 2,3).",
    )
    parser.add_argument(
        "--max-loops",
        type=int,
        default=DEFAULT_MAX_LOOPS,
        help="Expected total unrolled loops in source encoder (default: 4).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run pure-Python topology audit + manifest self-check with zero third-party packages.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify EXP-INTERP-002 policy parity and (when available) ORT forward smoke check.",
    )
    parser.add_argument(
        "--telemetry-json",
        type=Path,
        default=None,
        help="Optional EXP-INTERP-002 telemetry JSON path for --verify policy parity check.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the complete sense_act_manifest JSON payload to stdout.",
    )
    return parser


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
        manifest = export_sense_early_exit(
            encoder_onnx=args.encoder_onnx,
            out_dir=args.out_dir,
            loops=loops,
            max_loops=args.max_loops,
            dry_run=args.dry_run,
            verify=args.verify,
            telemetry_json=args.telemetry_json,
        )
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        src = manifest["source_encoder"]
        ps = manifest["pareto_summary"]
        ver = manifest["verification"]
        mode_tag = "DRY-RUN" if manifest["dry_run"] else "EXPORTED"
        shard_desc = ", ".join(
            f"loop_{l}({manifest['shards'][f'loop_{l}']['kept_nodes']}n/"
            f"{manifest['shards'][f'loop_{l}']['matmul_integer_ops']}mm/"
            f"-{manifest['shards'][f'loop_{l}']['encoder_flops_saved_pct']:.0f}%)"
            for l in manifest["sliced_loops"]
        )
        print(
            f"[Sense ACT {mode_tag}] src={src['filename']} ({src['mb']:.2f} MB, "
            f"sha256={src['sha256'][:12]}, ConvInteger={src['conv_integer_ops']}) | "
            f"shards: {shard_desc} | mean_saved={ps['mean_encoder_flops_saved_pct']:.1f}% "
            f"speedup={ps['mean_encoder_speedup_vs_loop4']:.2f}x | verified={ver['passed']}"
        )
        if "manifest_path" in manifest:
            print(f"Wrote manifest: {manifest['manifest_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
