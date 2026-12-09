"""Clean-room Bangla+Banglish ASR dataset builder for Shobdo Ear (strictly Apache-2.0/CC-BY-4.0/CC0)."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.antileak_global import assert_registered_source, assert_zero_leakage
from shobdo_ear.vocab import normalize_transcript_nfc

ALLOWED_ASR_CORPORA = (
    "SUST-CSE-Speech/SUBAK.KO",
    "bengaliAI/Ben-10",
    "ai4bharat/Kathbath",
    "ai4bharat/Shrutilipi",
    "ARTPARK-IISc/Vaani",
    "SPRINGLab/IndicTTS_Bengali",
    "google/fleurs",
)


def build_ear_manifests(sources: dict[str, list[dict]], heldout: list[dict], out_dir: Path) -> dict:
    """Validate every ASR corpus against provenance_registry.json, normalize NFC, and enforce zero leakage."""
    train_rows: list[dict] = []
    for cid, rows in sources.items():
        reg = assert_registered_source(cid)
        for r in rows:
            txt = normalize_transcript_nfc(r.get("text", ""))
            if not txt:
                continue
            train_rows.append({
                "audio": r["audio"],
                "text": txt,
                "speaker_id": str(r.get("speaker_id", "unknown")),
                "duration_s": float(r.get("duration_s", 0.0)),
                "source": cid,
                "spdx": reg["spdx"],
            })
    audit = assert_zero_leakage(train_rows, heldout, audit_path=out_dir / "ear_leakage_audit.json")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train_rows), encoding="utf-8")
    return {"train_rows": len(train_rows), "heldout_rows": len(heldout), "leakage": audit}
