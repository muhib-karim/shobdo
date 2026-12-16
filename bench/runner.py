"""Shobdo-Bench v3.0 unified CLI & Python runner (`shobdo-bench verify` / `shobdo-bench run --axis all|v2|v3|1..12`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from . import (
    axis_11_robustness,
    axis_12_mechanistic_steering,
    axis_13_embed_and_bridge,
    axis_14_guard_safety,
    axis_15_clear_and_echo,
    axis_16_ten_modality_platonic,
)
from .axes import (
    axis_01_phonology,
    axis_02_tts,
    axis_03_asr,
    axis_04_sense,
    axis_05_ocr,
    axis_06_s2s_chain,
    axis_07_i2s_chain,
    axis_08_edge_quant,
    axis_09_calibration,
    axis_10_deep_interp,
)
from .schema import verify_lockfile

REPO_ROOT = Path(__file__).resolve().parents[1]

# Preserved at 8 axes for strict Shobdo-Bench v1.0 backward compatibility.
AXES = (
    (1, "01_phonology", "Phonology v2.0 & 10-Stage Normalization"),
    (2, "02_tts", "TTS Naturalness, Minimal Pairs & Calibrated Dual-ASR"),
    (3, "03_asr", "Offline Streaming Bangla+Banglish ASR (Shobdo Ear)"),
    (4, "04_sense", "10-Mode Sense, 5-Region Dialects & Rambler-Bangla"),
    (5, "05_ocr", "Bangla Printed/Scene/Handwritten OCR (Shobdo Read)"),
    (6, "06_s2s_chain", "End-to-End Speech-to-Dialect-to-Speech Chain"),
    (7, "07_i2s_chain", "End-to-End Image-to-OCR-to-Speech Chain"),
    (8, "08_edge_quant", "Edge Quantization Parity, RAM, RTF & Size Caps"),
)

AXES_V1 = AXES

AXES_V2_EXPANSION = (
    (9, "09_calibration", "Cross-Modal Confidence Calibration & Selective Repair Guard (EXP-CHAIN-001)"),
    (10, "10_deep_interp", "Deep Mechanistic Interpretability, Thread Scaling & 3D Pareto (EXP-INTERP-001)"),
)

AXES_V2 = AXES + AXES_V2_EXPANSION

AXES_V3_EXPANSION = (
    (11, "11_robustness", "Multi-SNR Acoustic & Visual Degradation Robustness (EXP-STRESS-001)"),
    (12, "12_mechanistic_steering", "Mechanistic Circuit Fidelity, ACT Early-Exit Frontier & SAE Causal Steering"),
)

AXES_V3 = AXES_V2 + AXES_V3_EXPANSION

AXES_V4_EXPANSION = (
    (13, "13_embed_bridge", "Matryoshka Retrieval Embeddings (Embed) & Tri-Modal Audio-Vision-Text Bridge"),
    (14, "14_guard_safety", "Bangla/Banglish Safety Firewall, Prompt-Injection AUROC & PII Redaction (Guard)"),
    (15, "15_clear_echo", "Causal Streaming Speech Enhancement (Clear) & Speaker Diarization/Verification (Echo)"),
    (16, "16_ten_modality_platonic", "Full-Ecosystem 10-Modality Platonic Convergence & Clean-Room Distillation"),
)

AXES_V4 = AXES_V3 + AXES_V4_EXPANSION


def list_axes(suite: str = "v1") -> list[dict[str, Any]]:
    """Return ordered axis metadata dicts (`v1`=8, `v2`=10, `v3`=12, `v4`=16)."""
    if suite == "v1":
        spec = AXES_V1
    elif suite == "v2":
        spec = AXES_V2
    elif suite in ("v3", "all"):
        spec = AXES_V3
    elif suite == "v4":
        spec = AXES_V4
    else:
        raise ValueError(f"Unknown suite {suite!r}; expected 'v1', 'v2', 'v3', or 'v4'")
    return [{"id": i, "slug": s, "title": t} for i, s, t in spec]


_AXIS_MODS = {
    1: axis_01_phonology,
    2: axis_02_tts,
    3: axis_03_asr,
    4: axis_04_sense,
    5: axis_05_ocr,
    6: axis_06_s2s_chain,
    7: axis_07_i2s_chain,
    8: axis_08_edge_quant,
    9: axis_09_calibration,
    10: axis_10_deep_interp,
    11: axis_11_robustness,
    12: axis_12_mechanistic_steering,
    13: axis_13_embed_and_bridge,
    14: axis_14_guard_safety,
    15: axis_15_clear_and_echo,
    16: axis_16_ten_modality_platonic,
}


def run_axis(axis_id: int) -> dict[str, Any]:
    if axis_id not in _AXIS_MODS:
        raise ValueError(f"Unknown axis {axis_id!r}; expected 1..16")
    return _AXIS_MODS[axis_id].run()


def _resolve_targets(axis_spec: str, suite: str) -> tuple[list[int], str]:
    token = axis_spec.strip().lower()
    if token == "all":
        if suite == "v1":
            return [i for i, _, _ in AXES_V1], "v1"
        if suite == "v2":
            return [i for i, _, _ in AXES_V2], "v2"
        if suite == "v3":
            return [i for i, _, _ in AXES_V3], "v3"
        if suite == "v4":
            return [i for i, _, _ in AXES_V4], "v4"
        raise ValueError(f"Unknown suite {suite!r}; expected 'v1', 'v2', 'v3', or 'v4'")
    if token in ("v4", "all-v4", "1..16"):
        return [i for i, _, _ in AXES_V4], "v4"
    if token in ("v3", "all-v3", "1..12"):
        return [i for i, _, _ in AXES_V3], "v3"
    if token in ("v2", "all-v2", "1..10"):
        return [i for i, _, _ in AXES_V2], "v2"
    if token in ("v1", "1..8"):
        return [i for i, _, _ in AXES_V1], "v1"
    parts = [p.strip() for p in axis_spec.split(",") if p.strip()]
    if not parts:
        raise ValueError(f"Empty --axis specification: {axis_spec!r}")
    targets = [int(x) for x in parts]
    if suite == "v4" or any(i >= 13 for i in targets):
        eff_suite = "v4"
    elif suite == "v3" or any(i >= 11 for i in targets):
        eff_suite = "v3"
    elif suite == "v2" or any(i >= 9 for i in targets):
        eff_suite = "v2"
    else:
        eff_suite = "v1"
    return targets, eff_suite


def run_suite(axis_spec: str = "all", suite: str = "v1") -> dict[str, Any]:
    """Run selected benchmark axes and return a typed v1 (8), v2 (10), v3 (12), or v4 (16) payload."""
    targets, eff_suite = _resolve_targets(axis_spec, suite)
    axes_out = [run_axis(i) for i in targets]
    if eff_suite == "v4":
        return {"schema_version": 4, "suite": "v4", "axes": axes_out}
    if eff_suite == "v3":
        return {"schema_version": 3, "suite": "v3", "axes": axes_out}
    if eff_suite == "v2":
        return {"schema_version": 2, "suite": "v2", "axes": axes_out}
    return {"schema_version": 1, "axes": axes_out}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify", help="Verify bench/lockfile.json SHA-256 digests")
    ls = sub.add_parser("list", help="List available Shobdo-Bench axes")
    ls.add_argument("--suite", choices=("v1", "v2", "v3", "v4"), default="v1")
    r = sub.add_parser("run", help="Run one or all Shobdo-Bench axes")
    r.add_argument("--axis", default="all", help="Axis IDs (e.g. 13,14,15,16), 'all' (uses --suite), 'v2', 'v3', or 'v4' (1..16)")
    r.add_argument("--suite", choices=("v1", "v2", "v3", "v4"), default="v1", help="Suite version for --axis all (v1=8, v2=10, v3=12, v4=16)")
    r.add_argument("--output", type=Path, default=None)
    args = p.parse_args(argv)

    if args.cmd == "verify":
        res = verify_lockfile(REPO_ROOT / "bench" / "lockfile.json", REPO_ROOT)
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0

    if args.cmd == "list":
        print(json.dumps(list_axes(suite=args.suite), ensure_ascii=False, indent=2, allow_nan=False))
        return 0

    out = run_suite(axis_spec=args.axis, suite=args.suite)
    rendered = json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
