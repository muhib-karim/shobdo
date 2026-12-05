"""Character + 20-dimensional Bangla-Latin articulatory front-end for Shobdo Sense.

Rather than fragmenting messy Banglish ('bhalobashi' / 'valobasi') or noisy Bangla ASR output
with byte-pair subwords, Shobdo Sense encodes raw canonical characters alongside a 20-dimensional
articulatory and script feature vector (inspired by Alpa-Sense's Paninian encoder, redesigned for
bilingual Bengali + Latin code-mixed text).

The exact same table and feature logic is exported into ``meta.json`` so browser JavaScript
reproduces every token ID and feature bit-for-bit.
"""

from __future__ import annotations

import hashlib
import json
import unicodedata

FRONTEND_VERSION = 1
FEATURE_DIM = 20

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
MODE_BN = "<bn>"
MODE_MIX = "<mix>"
MODE_DIALECT = "<dialect>"
MODE_FIX = "<fix>"
MODES = (MODE_BN, MODE_MIX, MODE_DIALECT, MODE_FIX)
SPECIALS = (PAD, BOS, EOS, UNK) + MODES

# Printable ASCII (space through ~)
_ASCII_CHARS = tuple(chr(c) for c in range(32, 127))
# Bengali Unicode block characters (U+0981..U+09FF, filtered to real script codepoints + danda)
_BN_RANGES = (
    (0x0981, 0x0983), (0x0985, 0x098C), (0x098F, 0x0990), (0x0993, 0x09A8),
    (0x09AA, 0x09B0), (0x09B2, 0x09B2), (0x09B6, 0x09B9), (0x09BC, 0x09C4),
    (0x09C7, 0x09C8), (0x09CB, 0x09CE), (0x09D7, 0x09D7), (0x09DC, 0x09DD),
    (0x09DF, 0x09E3), (0x09E6, 0x09EF),
)
_BN_CHARS = tuple(
    chr(cp)
    for lo, hi in _BN_RANGES
    for cp in range(lo, hi + 1)
) + ("\u0964", "\u0965", "\u200c", "\u200d")  # । ॥ ZWNJ ZWJ

SYMBOLS = SPECIALS + _ASCII_CHARS + _BN_CHARS
CHAR_TO_ID = {ch: idx for idx, ch in enumerate(SYMBOLS)}
VOCAB_SIZE = len(SYMBOLS)

_NUKTA_COMPOSE = {
    "\u09a1\u09bc": "\u09dc",
    "\u09a2\u09bc": "\u09dd",
    "\u09af\u09bc": "\u09df",
}

# Articulatory feature sets (20 binary features)
_BN_INDEP_VOWELS = frozenset("অআইঈউঊঋএঐওঔ")
_BN_VOWEL_SIGNS = frozenset("\u09be\u09bf\u09c0\u09c1\u09c2\u09c3\u09c7\u09c8\u09cb\u09cc\u09d7")
_BN_CONSONANTS = frozenset("কখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহ\u09dc\u09dd\u09df\u09ce")
_LATIN_VOWELS = frozenset("aeiouAEIOU")
_BN_VELAR = frozenset("কখগঘঙ\u0982") | frozenset("kKgGcCqQxX")
_BN_PALATAL = frozenset("চছজঝঞশষসয\u09df") | frozenset("jJyYsSzZ")
_BN_RETROFLEX = frozenset("টঠডঢণ\u09dc\u09dd") | frozenset("rR")
_BN_DENTAL = frozenset("তথদধনলর\u09ce") | frozenset("tTdDnNlL")
_BN_LABIAL = frozenset("পফবভম") | frozenset("pPbBfFvVmMwW")
_ASPIRATED = frozenset("খঘছঝঠঢথধফভ\u09ddহ\u0983") | frozenset("hH")
_VOICED = frozenset("গঘঙজঝঞডঢণদধনবভমযরলহ\u09dc\u09dd\u09df") | frozenset("gGjJdDbBvVzZmMnNlLrRyYwW")
_NASAL = frozenset("ঙঞণনম\u0981\u0982") | frozenset("mMnN")
_SIBILANT = frozenset("শষসচছ") | frozenset("sSzZ")
_BN_DIGITS = frozenset("০১২৩৪৫৬৭৮৯")
_PUNCT = frozenset(".,!?;:'\"()-–—/\\|।॥")


def normalize_input(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    for src, dst in _NUKTA_COMPOSE.items():
        text = text.replace(src, dst)
    return " ".join(text.strip().split())


def char_features(ch: str, is_word_start: bool, is_word_end: bool) -> list[float]:
    """20-dimensional articulatory + script feature vector for one character."""
    cp = ord(ch) if len(ch) == 1 else 0
    is_bn = 0x0980 <= cp <= 0x09FF or ch in ("\u0964", "\u0965")
    is_latin = ("a" <= ch <= "z") or ("A" <= ch <= "Z")
    is_digit = ("0" <= ch <= "9") or (ch in _BN_DIGITS)
    is_vowel = (ch in _BN_INDEP_VOWELS) or (ch in _BN_VOWEL_SIGNS) or (ch in _LATIN_VOWELS)
    is_cons = (ch in _BN_CONSONANTS) or (is_latin and ch not in _LATIN_VOWELS)
    return [
        1.0 if is_bn else 0.0,                           # 0: Bengali script
        1.0 if is_latin else 0.0,                        # 1: Latin script
        1.0 if ("A" <= ch <= "Z") else 0.0,              # 2: Latin uppercase (proper noun / acronym cue)
        1.0 if is_digit else 0.0,                        # 3: Digit (BN or ASCII)
        1.0 if ch == " " else 0.0,                       # 4: Space
        1.0 if ch in _PUNCT else 0.0,                    # 5: Punctuation
        1.0 if is_word_start else 0.0,                   # 6: Word-initial boundary
        1.0 if is_word_end else 0.0,                     # 7: Word-final boundary
        1.0 if is_vowel else 0.0,                        # 8: Vowel (indep, kar, or Latin vowel)
        1.0 if ch in _BN_VOWEL_SIGNS else 0.0,           # 9: Dependent vowel sign (কার)
        1.0 if is_cons else 0.0,                         # 10: Consonant
        1.0 if ch == "\u09cd" else 0.0,                  # 11: Hasanta (conjunct binder)
        1.0 if ch in ("\u0981", "\u0982", "\u0983") else 0.0,  # 12: Chandrabindu/Anusvara/Visarga
        1.0 if ch in _BN_VELAR else 0.0,                 # 13: Velar place
        1.0 if ch in _BN_PALATAL else 0.0,               # 14: Palatal/Sibilant place
        1.0 if ch in _BN_RETROFLEX else 0.0,             # 15: Retroflex/Rhotic place
        1.0 if ch in _BN_DENTAL else 0.0,                # 16: Dental/Alveolar place
        1.0 if ch in _BN_LABIAL else 0.0,                # 17: Labial place
        1.0 if ch in _ASPIRATED else 0.0,                # 18: Aspirated / h-breath
        1.0 if (ch in _VOICED or ch in _NASAL or ch in _SIBILANT) else 0.0,  # 19: Voiced/nasal/fricative marker
    ]


def encode_source(text: str, mode: str, max_len: int = 256) -> tuple[list[int], list[list[float]]]:
    """Encode ``(mode, text)`` into ``(ids, features[L, 20])``."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
    norm = normalize_input(text)
    ids = [CHAR_TO_ID[mode]]
    feats = [[0.0] * FEATURE_DIM]
    chars = list(norm[: max_len - 2])
    n = len(chars)
    for i, ch in enumerate(chars):
        prev_space = (i == 0) or (chars[i - 1] == " ")
        next_space = (i == n - 1) or (chars[i + 1] == " ")
        ids.append(CHAR_TO_ID.get(ch, CHAR_TO_ID[UNK]))
        feats.append(char_features(ch, ch != " " and prev_space, ch != " " and next_space))
    ids.append(CHAR_TO_ID[EOS])
    feats.append([0.0] * FEATURE_DIM)
    return ids, feats


def frontend_meta() -> dict:
    identity = {"frontend": "shobdo-sense", "version": FRONTEND_VERSION, "symbols": list(SYMBOLS), "feature_dim": FEATURE_DIM}
    fp = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return {**identity, "fingerprint": fp}
