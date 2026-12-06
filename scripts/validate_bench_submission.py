"""Validate community Shobdo-Bench v1.0 submissions against Apache-2.0, <30 MB, zero-leakage & CI95 gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ALLOWED_LICENSES = frozenset({"Apache-2.0", "MIT", "BSD-3-Clause", "CC0-1.0", "CC-BY-4.0"})
ALLOWED_FAMILIES = frozenset({"voice", "sense", "ear", "read", "unified"})
MAX_ONNX_BYTES = 30_000_000


def validate_submission(data: dict) -> list[str]:
    errs: list[str] = []
    if data.get("schema_version") != 2:
        errs.append(f"schema_version must be 2, got {data.get('schema_version')!r}")
    if not isinstance(data.get("model_id"), str) or len(data["model_id"].strip()) < 3:
        errs.append("model_id must be a non-empty string (>=3 chars)")
    if data.get("family") not in ALLOWED_FAMILIES:
        errs.append(f"family must be in {sorted(ALLOWED_FAMILIES)}")
    if data.get("license") not in ALLOWED_LICENSES:
        errs.append(f"license {data.get('license')!r} rejected; allowed: {sorted(ALLOWED_LICENSES)}")
    sz = data.get("max_onnx_file_bytes")
    if not isinstance(sz, int) or sz <= 0 or sz >= MAX_ONNX_BYTES:
        errs.append(f"max_onnx_file_bytes must be in (0, {MAX_ONNX_BYTES}), got {sz!r}")
    if data.get("leakage_violations") != 0:
        errs.append(f"leakage_violations must be 0, got {data.get('leakage_violations')!r}")
    axes = data.get("axes")
    if not isinstance(axes, dict) or not axes:
        errs.append("axes must be a non-empty object of measured Shobdo-Bench metrics")
    else:
        for ax, payload in axes.items():
            if not isinstance(payload, dict) or "ci95" not in payload:
                errs.append(f"axis {ax!r} missing required paired/bootstrap 'ci95' interval")
    return errs


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("submission", type=Path)
    args = p.parse_args()
    data = json.loads(args.submission.read_text(encoding="utf-8"))
    errs = validate_submission(data)
    if errs:
        for e in errs:
            print(f"[REJECT] {e}", file=sys.stderr)
        return 1
    print(f"[PASS] Valid Shobdo-Bench v1.0 submission: {data['model_id']} ({data['family']}, {data['license']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
