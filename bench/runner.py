"""Shobdo-Bench v1.0 unified CLI & Python runner (`shobdo-bench verify` / `shobdo-bench run --axis all|1..8`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .axes import axis_01_phonology
from .axes._common import run_axis_telemetry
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


def list_axes() -> list[dict]:
    return [{"id": i, "slug": s, "title": t} for i, s, t in AXES]


def run_axis(axis_id: int) -> dict:
    if axis_id == 1:
        return axis_01_phonology.run()
    mapping = {
        2: ("tts_quality", "voice_v2.json"),
        3: ("asr_streaming", "ear_v1.json"),
        4: ("sense_multitask", "sense_v2.json"),
        5: ("ocr_bangla", "read_v1.json"),
        6: ("s2s_chain", "chain_s2s.json"),
        7: ("i2s_chain", "chain_i2s.json"),
        8: ("edge_quant_parity", "edge_quant.json"),
    }
    if axis_id not in mapping:
        raise ValueError(f"Unknown axis {axis_id!r}; expected 1..8")
    name, tf = mapping[axis_id]
    return run_axis_telemetry(axis_id, name, tf)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify", help="Verify bench/lockfile.json SHA-256 digests")
    r = sub.add_parser("run", help="Run one or all Shobdo-Bench axes")
    r.add_argument("--axis", default="all")
    r.add_argument("--output", type=Path, default=None)
    args = p.parse_args()

    if args.cmd == "verify":
        res = verify_lockfile(REPO_ROOT / "bench" / "lockfile.json", REPO_ROOT)
        print(json.dumps(res, indent=2))
        return 0

    targets = [i for i, _, _ in AXES] if args.axis == "all" else [int(x) for x in args.axis.split(",")]
    out = {"schema_version": 1, "axes": [run_axis(i) for i in targets]}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
