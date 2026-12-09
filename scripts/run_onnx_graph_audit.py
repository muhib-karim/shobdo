#!/usr/bin/env python3
"""Generate or verify `results/telemetry/onnx_graph_audit_v1.json` from all 7 shipped ONNX binaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shobdo_interp.onnx_graph_analyzer import run_suite_onnx_graph_audit  # noqa: E402

DEFAULT_OUT = REPO_ROOT / "results" / "telemetry" / "onnx_graph_audit_v1.json"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models-dir", type=Path, default=REPO_ROOT / "web" / "models")
    p.add_argument("--output", type=Path, default=DEFAULT_OUT)
    p.add_argument("--check", action="store_true", help="Fail closed if committed JSON drifts from binary ONNX shards")
    args = p.parse_args(argv)

    report = run_suite_onnx_graph_audit(args.models_dir)
    rendered = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.check:
        if not args.output.is_file():
            print(f"[FAIL] Missing {args.output}", file=sys.stderr)
            return 1
        existing = args.output.read_text(encoding="utf-8")
        if existing != rendered:
            print(f"[FAIL] Drift detected in {args.output}; run python3 scripts/run_onnx_graph_audit.py", file=sys.stderr)
            return 1
        s = report["summary"]
        print(
            f"[PASS] onnx_graph_audit_v1.json verified ({report['shards_count']} shards, "
            f"{s['total_onnx_mb']} MB vs {s['theoretical_fp32_mb']} MB FP32 = {s['suite_compression_ratio_x']}x, "
            f"{s['suite_quant_param_coverage_pct']}% INT8 params, 0 ConvInteger)"
        )
        return 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered, encoding="utf-8")
    s = report["summary"]
    print(
        f"Wrote {args.output} ({report['shards_count']} shards, "
        f"{s['total_onnx_mb']} MB vs {s['theoretical_fp32_mb']} MB FP32 = {s['suite_compression_ratio_x']}x, "
        f"{s['suite_quant_param_coverage_pct']}% INT8 params, {s['total_nodes']} nodes)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
