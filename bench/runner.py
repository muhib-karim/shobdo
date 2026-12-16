"""Shobdo-Bench unified CLI & Python runner (`shobdo-bench verify` / `shobdo-bench run --axis all|v2|v3|v4|v5|1..18`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from . import axis_11_robustness, axis_12_mechanistic_steering, axis_13_embed_and_bridge, axis_14_guard_safety, axis_15_clear_and_echo, axis_16_ten_modality_platonic, axis_17_vibe_affect, axis_18_rank_two_stage_rag
from .axes import axis_01_phonology, axis_02_tts, axis_03_asr, axis_04_sense, axis_05_ocr, axis_06_s2s_chain, axis_07_i2s_chain, axis_08_edge_quant, axis_09_calibration, axis_10_deep_interp
from .schema import verify_lockfile

REPO_ROOT = Path(__file__).resolve().parents[1]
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
AXES_V2_EXPANSION = ((9, "09_calibration", "Cross-Modal Confidence Calibration & Selective Repair Guard (EXP-CHAIN-001)"),
                     (10, "10_deep_interp", "Deep Mechanistic Interpretability, Thread Scaling & 3D Pareto (EXP-INTERP-001)"))
AXES_V2 = AXES + AXES_V2_EXPANSION
AXES_V3_EXPANSION = ((11, "11_robustness", "Multi-SNR Acoustic & Visual Degradation Robustness (EXP-STRESS-001)"),
                     (12, "12_mechanistic_steering", "Mechanistic Circuit Fidelity, ACT Early-Exit Frontier & SAE Causal Steering"))
AXES_V3 = AXES_V2 + AXES_V3_EXPANSION
AXES_V4_EXPANSION = ((13, "13_embed_bridge", "Matryoshka Retrieval Embeddings (Embed) & Tri-Modal Audio-Vision-Text Bridge"),
                     (14, "14_guard_safety", "Bangla/Banglish Safety Firewall, Prompt-Injection AUROC & PII Redaction (Guard)"),
                     (15, "15_clear_echo", "Causal Streaming Speech Enhancement (Clear) & Speaker Diarization/Verification (Echo)"),
                     (16, "16_ten_modality_platonic", "Full-Ecosystem 10-Modality Platonic Convergence & Clean-Room Distillation"))
AXES_V4 = AXES_V3 + AXES_V4_EXPANSION
AXES_V5_EXPANSION = ((17, "17_vibe_affect", "Bangla/Banglish Sentiment, 7-Emotion, 4-Register & Urgency (Vibe v1.0)"),
                     (18, "18_rank_two_stage_rag", "Two-Stage RAG Cross-Encoder Reranking Lift (Rank v1.0: Embed -> Rank)"))
AXES_V5 = AXES_V4 + AXES_V5_EXPANSION
_SUITES = {"v1": AXES_V1, "v2": AXES_V2, "v3": AXES_V3, "v4": AXES_V4, "v5": AXES_V5}
_AXIS_MODS = dict(enumerate((axis_01_phonology, axis_02_tts, axis_03_asr, axis_04_sense, axis_05_ocr, axis_06_s2s_chain, axis_07_i2s_chain, axis_08_edge_quant, axis_09_calibration, axis_10_deep_interp, axis_11_robustness, axis_12_mechanistic_steering, axis_13_embed_and_bridge, axis_14_guard_safety, axis_15_clear_and_echo, axis_16_ten_modality_platonic, axis_17_vibe_affect, axis_18_rank_two_stage_rag), 1))


def list_axes(suite: str = "v1") -> list[dict[str, Any]]:
    eff = "v3" if suite == "all" else suite
    if eff not in _SUITES:
        raise ValueError(f"Unknown suite {suite!r}; expected 'v1', 'v2', 'v3', 'v4', or 'v5'")
    return [{"id": i, "slug": s, "title": t} for i, s, t in _SUITES[eff]]


def run_axis(axis_id: int) -> dict[str, Any]:
    if axis_id not in _AXIS_MODS:
        raise ValueError(f"Unknown axis {axis_id!r}; expected 1..18")
    return _AXIS_MODS[axis_id].run()


def _resolve_targets(axis_spec: str, suite: str) -> tuple[list[int], str]:
    tok = axis_spec.strip().lower()
    aliases = {"v5": "v5", "all-v5": "v5", "1..18": "v5", "v4": "v4", "all-v4": "v4", "1..16": "v4", "v3": "v3", "all-v3": "v3", "1..12": "v3", "v2": "v2", "all-v2": "v2", "1..10": "v2", "v1": "v1", "1..8": "v1"}
    if tok == "all":
        if suite not in _SUITES:
            raise ValueError(f"Unknown suite {suite!r}; expected 'v1', 'v2', 'v3', 'v4', or 'v5'")
        return [i for i, _, _ in _SUITES[suite]], suite
    if tok in aliases:
        return [i for i, _, _ in _SUITES[aliases[tok]]], aliases[tok]
    if not (parts := [p.strip() for p in axis_spec.split(",") if p.strip()]):
        raise ValueError(f"Empty --axis specification: {axis_spec!r}")
    targets = [int(x) for x in parts]
    for s, thr in (("v5", 17), ("v4", 13), ("v3", 11), ("v2", 9)):
        if suite == s or any(i >= thr for i in targets):
            return targets, s
    return targets, "v1"


def run_suite(axis_spec: str = "all", suite: str = "v1") -> dict[str, Any]:
    targets, eff = _resolve_targets(axis_spec, suite)
    axes_out = [run_axis(i) for i in targets]
    return {"schema_version": 1, "axes": axes_out} if eff == "v1" else {"schema_version": int(eff[1:]), "suite": eff, "axes": axes_out}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify", help="Verify bench/lockfile.json SHA-256 digests")
    ls = sub.add_parser("list", help="List available Shobdo-Bench axes")
    ls.add_argument("--suite", choices=("v1", "v2", "v3", "v4", "v5"), default="v1")
    r = sub.add_parser("run", help="Run one or all Shobdo-Bench axes")
    r.add_argument("--axis", default="all")
    r.add_argument("--suite", choices=("v1", "v2", "v3", "v4", "v5"), default="v1")
    r.add_argument("--output", type=Path, default=None)
    args = p.parse_args(argv)
    if args.cmd == "verify":
        print(json.dumps(verify_lockfile(REPO_ROOT / "bench" / "lockfile.json", REPO_ROOT), indent=2, allow_nan=False))
        return 0
    if args.cmd == "list":
        print(json.dumps(list_axes(suite=args.suite), ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    rendered = json.dumps(run_suite(axis_spec=args.axis, suite=args.suite), ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
