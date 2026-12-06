"""Clean-room Bangla OCR dataset builder enforcing provenance registry & pHash anti-leakage."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.antileak_global import assert_registered_source, assert_zero_leakage
from shobdo_read.synth import canonicalize_ocr_label

ALLOWED_OCR_SOURCES = (
    "shaoncsecu/BN-HTRd_Splitted",
    "google-fonts/bengali-ofl-12",
    "ai4bharat/sangraha",
    "ai4bharat/IndicCorpV2",
)


def build_ocr_manifest(sources: dict[str, list[dict]], heldout: list[dict], out_dir: Path) -> dict:
    train_rows: list[dict] = []
    for sid, rows in sources.items():
        reg = assert_registered_source(sid)
        for r in rows:
            lbl = canonicalize_ocr_label(r.get("text", ""))
            if not lbl:
                continue
            train_rows.append({
                "image": r["image"],
                "text": lbl,
                "phash": r.get("phash", ""),
                "source": sid,
                "spdx": reg["spdx"],
            })
    audit = assert_zero_leakage(train_rows, heldout, phash_threshold=6, audit_path=out_dir / "ocr_leakage_audit.json")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train_rows), encoding="utf-8")
    return {"train_rows": len(train_rows), "heldout_rows": len(heldout), "leakage": audit}
