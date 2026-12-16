"""Bilingual Latin, acronym, alphanumeric, and rule-based LTS fallback for shobdo_norm."""

from __future__ import annotations

import json, re
from pathlib import Path
from .numbers import number_to_bangla, to_ascii_digits

_LEX = json.loads((Path(__file__).resolve().parent / "en_bn_lexicon.json").read_text(encoding="utf-8"))
ACRONYM_WORDS: dict[str, str] = _LEX["acronyms_word"]
LETTER_NAMES: dict[str, str] = _LEX["letters"]
EN_BN_WORDS: dict[str, str] = _LEX["words"]

_DOTTED_ACRONYM_RE = re.compile(r"\b(?:[A-Za-z]\.){2,6}")
_ALNUM_SPLIT_RE = re.compile(r"(?<![A-Za-z০-৯0-9])([A-Za-z]+)-?([0-9০-৯]+)(?![A-Za-z০-৯0-9])|(?<![A-Za-z০-৯0-9])([0-9০-৯]+)-?([A-Za-z]+)(?![A-Za-z০-৯0-9])")
_LATIN_BN_HYPHEN_RE = re.compile(r"\b([A-Za-z]{2,})-([\u0980-\u09FF]+)")
_LATIN_TOKEN_RE = re.compile(r"\b[A-Za-z]+\b")

_LTS_DIGRAPHS = tuple(tuple(p.split(":")) for p in "tion:শন sion:শন sh:শ ch:চ th:থ ph:ফ kh:খ gh:ঘ bh:ভ dh:ধ ng:ং ck:ক qu:কু ee:ই oo:উ ai:আই au:অ ea:ই ou:আউ ow:আউ oy:অয় oi:অয়".split())
_LTS_CONS = dict(kv.split(":") for kv in "b:ব c:ক d:ড f:ফ g:গ h:হ j:জ k:ক l:ল m:ম n:ন p:প q:ক r:র s:স t:ট v:ভ w:ও x:ক্স y:ই z:জ".split())
_LTS_VOWEL_IND = {"a": "অ্যা", "e": "এ", "i": "ই", "o": "ও", "u": "উ"}
_LTS_VOWEL_SIGN = {"a": "\u09be", "e": "\u09c7", "i": "\u09bf", "o": "\u09cb", "u": "\u09c1"}

def spell_acronym(token: str) -> str:
    return " ".join(LETTER_NAMES.get(ch.upper(), ch) for ch in token if ch.isalpha())

def latin_to_bangla_lts(word: str) -> str:
    """Deterministic zero-dependency English/Latin grapheme-to-Bangla transliteration fallback."""
    if not (w := word.lower()): return ""
    out: list[str] = []; i, n, last_is_cons = 0, len(w), False
    while i < n:
        for dg, bn in _LTS_DIGRAPHS:
            if w.startswith(dg, i):
                if dg in ("ee", "oo", "ea") and last_is_cons: out.append("\u09bf" if dg != "oo" else "\u09c1"); last_is_cons = False
                else: out.append(bn); last_is_cons = dg in ("sh", "ch", "th", "ph", "kh", "gh", "bh", "dh", "ck")
                i += len(dg); break
        else:
            ch = w[i]
            if ch in _LTS_VOWEL_IND:
                if not (ch == "e" and i == n - 1 and n > 2): out.append(_LTS_VOWEL_SIGN[ch] if last_is_cons else _LTS_VOWEL_IND[ch])
                last_is_cons = False
            elif ch in _LTS_CONS:
                out.append("স" if ch == "c" and i + 1 < n and w[i + 1] in "eiy" else _LTS_CONS[ch])
                last_is_cons = ch not in ("w", "y", "x")
            i += 1
    return "".join(out) or spell_acronym(word)

def expand_latin_token(tok: str) -> str:
    if tok in ACRONYM_WORDS: return ACRONYM_WORDS[tok]
    if tok.isupper() and 2 <= len(tok) <= 6: return spell_acronym(tok)
    low = tok.lower()
    if low in EN_BN_WORDS: return EN_BN_WORDS[low]
    if low.endswith("s") and len(low) > 3 and low[:-1] in EN_BN_WORDS: return EN_BN_WORDS[low[:-1]] + "স"
    return LETTER_NAMES.get(tok.upper(), tok) if len(tok) == 1 else latin_to_bangla_lts(tok)

def normalize_latin(text: str, trace: list[dict] | None = None) -> str:
    """Stage 10: dotted acronyms, alphanumerics, Latin-Bangla suffixes, lexicon & LTS."""
    def _tr(stage: str, m: re.Match, rep: str) -> str:
        if trace is not None: trace.append({"stage": stage, "src": m.group(0), "dst": rep})
        return rep
    text = _DOTTED_ACRONYM_RE.sub(lambda m: _tr("latin_acronym", m, spell_acronym(m.group(0).replace(".", ""))), text)
    text = _LATIN_BN_HYPHEN_RE.sub(lambda m: _tr("latin_bn_suffix", m, f"{expand_latin_token(m.group(1))} {m.group(2)}"), text)
    text = _ALNUM_SPLIT_RE.sub(lambda m: _tr("alphanumeric", m, f"{expand_latin_token(m.group(1))} {number_to_bangla(int(to_ascii_digits(m.group(2))))}" if m.group(1) is not None else f"{number_to_bangla(int(to_ascii_digits(m.group(3))))} {expand_latin_token(m.group(4))}"), text)
    return _LATIN_TOKEN_RE.sub(lambda m: _tr("latin", m, expand_latin_token(m.group(0))), text)
