"""Shobdo-Bench v1.0 unified CLI & Python runner (`shobdo-bench verify` / `shobdo-bench run --axis all|1..8`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .axes import (
    axis_01_phonology,
    axis_02_tts,
    axis_03_asr,
    axis_04_sense,
    axis_05_ocr,
    axis_06_s2s_chain,
    axis_07_i2s_chain,
    axis_08_edge_quant,
)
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


_AXIS_MODS = {
    1: axis_01_phonology,
    2: axis_02_tts,
    3: axis_03_asr,
    4: axis_04_sense,
    5: axis_05_ocr,
    6: axis_06_s2s_chain,
    7: axis_07_i2s_chain,
    8: axis_08_edge_quant,
}


def run_axis(axis_id: int) -> dict:
    if axis_id not in _AXIS_MODS:
        raise ValueError(f"Unknown axis {axis_id!r}; expected 1..8")
    return _AXIS_MODS[axis_id].run()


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
