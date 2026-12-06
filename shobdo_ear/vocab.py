"""Bilingual Bangla+Banglish BPE-1024 + <blank> (V=1025) SentencePiece vocabulary builder."""

from __future__ import annotations

import json
from pathlib import Path
import unicodedata

BLANK_ID = 0
VOCAB_SIZE = 1025
PINNED_BANGLISH_SEEDS = (
    "office", "meeting", "WhatsApp", "PDF", "laptop", "email", "phone", "project",
    "deadline", "server", "deploy", "browser", "download", "upload", "hospital", "doctor",
    "school", "college", "university", "ticket", "bank", "card", "order", "delivery",
)


def normalize_transcript_nfc(text: str) -> str:
    s = unicodedata.normalize("NFC", str(text or "").strip())
    if "\u09bc" in s:
        s = s.replace("\u09a1\u09bc", "\u09dc").replace("\u09a2\u09bc", "\u09dd").replace("\u09af\u09bc", "\u09df")
    return " ".join(s.split())


def train_ear_bpe_vocab(corpus_txt: Path, out_dir: Path, vocab_size: int = VOCAB_SIZE) -> Path:
    """Train 1024-piece Unigram/BPE SentencePiece model with ID 0 reserved for CTC <blank>."""
    import sentencepiece as spm

    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = out_dir / "shobdo_ear_bpe1024"
    spm.SentencePieceTrainer.train(
        input=str(corpus_txt),
        model_prefix=str(prefix),
        vocab_size=vocab_size,
        model_type="unigram",
        normalization_rule_name="identity",
        character_coverage=0.9997,
        pad_id=0,
        unk_id=1,
        bos_id=-1,
        eos_id=-1,
        user_defined_symbols=list(PINNED_BANGLISH_SEEDS),
    )
    sp = spm.SentencePieceProcessor(model_file=f"{prefix}.model")
    pieces = ["<blank>"] + [sp.id_to_piece(i) for i in range(1, sp.get_piece_size())]
    json_path = out_dir / "shobdo-ear-vocab.json"
    json_path.write_text(json.dumps({"vocab_size": len(pieces), "blank_id": 0, "pieces": pieces}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return json_path
