"""Clean-room multi-corpus Bangla/Bilingual speech ingestor for Shobdo Voice v2.0 & Ear."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

from scripts.antileak_global import assert_registered_source, assert_zero_leakage
from shobdo_norm import normalize_text
from shobdo_voice.text import phonemize

SPEECH_CORPORA: dict[str, dict] = {
    "SPRINGLab/IndicTTS_Bengali": {"locale": "bn-IN", "gated": False, "role": "tts"},
    "SUST-CSE-Speech/SUBAK.KO": {"locale": "bn-BD", "gated": False, "role": "tts_asr"},
    "psdn-ai/bangla-10k": {"locale": "bn-BD", "gated": True, "config": "preview", "role": "tts_asr"},
    "bengaliAI/Ben-10": {"locale": "bn-BD", "gated": False, "role": "asr_dialect"},
    "zenodo.4526477/SUBESCO": {"locale": "bn-BD", "gated": False, "role": "tts_expressive"},
    "ai4bharat/Rasa": {"locale": "bn-IN", "gated": False, "role": "tts_expressive"},
    "ai4bharat/indicvoices_r": {"locale": "bn-IN", "gated": False, "role": "tts"},
    "SYSPIN_S1.0_Bengali": {"locale": "bn-IN", "gated": False, "role": "tts"},
    "ai4bharat/Kathbath": {"locale": "bn-IN", "gated": False, "role": "asr"},
    "ai4bharat/Shrutilipi": {"locale": "bn-IN", "gated": False, "role": "asr"},
    "blabble-io/libritts_r": {"locale": "en-US", "gated": False, "role": "tts_en_bridge"},
}


def is_allowed_subak_row(row: dict) -> bool:
    """Strictly exclude the 12h YouTube split from SUST-CSE-Speech/SUBAK.KO."""
    blob = " ".join(str(row.get(k, "")).lower() for k in ("subset", "source", "path", "split", "id"))
    for bad in ("youtube", "yt_", "/yt/", "yt-"):
        if bad in blob:
            return False
    return True


def speaker_disjoint_split(speaker_id: str, text_norm: str, val_permille: int = 40, test_permille: int = 40) -> str:
    """Deterministic split hashing speaker_id (or text_norm for single-speaker corpora)."""
    key = f"{speaker_id}::{text_norm}" if speaker_id in ("female", "male", "unknown") else speaker_id
    b = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) % 1000
    if b < val_permille:
        return "validation"
    if b < val_permille + test_permille:
        return "test"
    return "train"


def plan_enabled_corpora(requested: list[str] | None = None) -> list[dict]:
    """Validate every requested corpus against provenance_registry.json and gate on HF_TOKEN."""
    hf_token = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN"))
    targets = requested or list(SPEECH_CORPORA)
    plan = []
    for cid in targets:
        reg = assert_registered_source(cid)
        meta = SPEECH_CORPORA.get(cid, {"locale": "bn", "gated": False, "role": "speech"})
        enabled = (not meta.get("gated", False)) or hf_token
        plan.append({"id": cid, "spdx": reg["spdx"], "enabled": enabled, **meta})
    return plan


def ingest_manifest_rows(
    corpus_id: str,
    rows: list[dict],
    *,
    schema: int = 2,
    apply_norm: bool = True,
) -> tuple[dict[str, list[dict]], dict]:
    """Normalize, phonemize (v2), filter YT/invalid rows, split speaker-disjoint, and verify zero leakage."""
    reg = assert_registered_source(corpus_id)
    locale = SPEECH_CORPORA.get(corpus_id, {}).get("locale", "bn-BD")
    splits: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    dropped = Counter()

    for r in rows:
        if corpus_id == "SUST-CSE-Speech/SUBAK.KO" and not is_allowed_subak_row(r):
            dropped["subak_youtube_excluded"] += 1
            continue
        raw_txt = str(r.get("text") or "").strip()
        if not raw_txt:
            dropped["empty_text"] += 1
            continue
        norm = normalize_text(raw_txt) if apply_norm else raw_txt
        try:
            ph = phonemize(norm, rules="v2", schema=schema, normalize=False)
        except ValueError:
            dropped["unpronounceable"] += 1
            continue
        if ph.unknown:
            dropped["unknown_chars"] += 1
            continue
        spk = str(r.get("speaker_id") or r.get("voice_id") or "unknown")
        sp = speaker_disjoint_split(spk, norm)
        splits[sp].append({
            "id": str(r.get("id") or hashlib.sha256(f"{corpus_id}:{spk}:{norm}".encode()).hexdigest()[:16]),
            "speaker_id": spk,
            "locale": locale,
            "text": norm,
            "audio": r.get("audio", ""),
            "source": corpus_id,
            "source_license": reg["spdx"],
            "token_count": len(ph.ids),
        })

    assert_zero_leakage(splits["train"], splits["validation"] + splits["test"])
    summary = {"corpus": corpus_id, "spdx": reg["spdx"], "kept": {k: len(v) for k, v in splits.items()}, "dropped": dict(dropped)}
    return splits, summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpora", nargs="*", default=None)
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--output", type=Path, default=Path("work/speech_ingest"))
    args = p.parse_args()
    plan = plan_enabled_corpora(args.corpora)
    print(json.dumps({"corpora": plan}, ensure_ascii=False, indent=2))
    if not args.plan_only:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "datasets.lock.json").write_text(json.dumps({"corpora": plan}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
