"""188-symbol canonical logical NFC Unicode OCR vocabulary (<blank> + 187 Sense v1 chars)."""

from __future__ import annotations

from collections.abc import Sequence
import unicodedata

from shobdo_sense.frontend import SYMBOLS_V1

READ_SYMBOLS: tuple[str, ...] = ("<blank>",) + SYMBOLS_V1
READ_VOCAB_SIZE = len(READ_SYMBOLS)
READ_CHAR_TO_ID = {ch: i for i, ch in enumerate(READ_SYMBOLS)}
BLANK_ID = 0

_KAR_SIGNS = frozenset("\u09be\u09bf\u09c0\u09c1\u09c2\u09c3\u09c4\u09c7\u09c8\u09cb\u09cc\u09d7")
_HASANTA = "\u09cd"


def normalize_ocr_nfc(text: str) -> str:
    s = unicodedata.normalize("NFC", str(text or ""))
    if "\u09bc" in s:
        s = s.replace("\u09a1\u09bc", "\u09dc").replace("\u09a2\u09bc", "\u09dd").replace("\u09af\u09bc", "\u09df")
    return " ".join(s.split())


def is_valid_bengali_nfc(text: str) -> bool:
    """Reject illegal dangling vowel-signs (kar), repeated virama/hasanta, duplicate kars, or empty strings."""
    s = text.strip()
    if not s:
        return False
    if _HASANTA + _HASANTA in s:
        return False
    for tok in s.split():
        if tok[0] in _KAR_SIGNS or tok[0] == _HASANTA:
            return False
        prev = ""
        for ch in tok:
            if ch == prev and ch in _KAR_SIGNS:
                return False
            prev = ch
    return True


def ctc_decode_with_conf(frames: Sequence[tuple[int, float]], blank_id: int = BLANK_ID) -> tuple[str, float]:
    """Greedy CTC collapse returning (canonical NFC text, mean emitted character probability)."""
    chars: list[str] = []
    probs: list[float] = []
    prev = blank_id
    for tid, prob in frames:
        t = int(tid)
        if t != blank_id and t != prev and 0 < t < READ_VOCAB_SIZE:
            sym = READ_SYMBOLS[t]
            if not (sym.startswith("<") and sym.endswith(">")):
                chars.append(sym)
                probs.append(float(prob))
        prev = t
    txt = normalize_ocr_nfc("".join(chars))
    conf = sum(probs) / len(probs) if probs else 0.0
    return txt, round(conf, 4)
