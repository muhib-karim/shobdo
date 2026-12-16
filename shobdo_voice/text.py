"""Bangla phonological front-end (v1 + v2.0): Unicode Bangla -> phoneme tokens + prosodic weight."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import unicodedata

FRONTEND_VERSION = 1
PAD, BOS, EOS, SP, UNK = "<pad>", "<bos>", "<eos>", "<sp>", "<unk>"
SPECIALS = (PAD, BOS, EOS, SP, UNK)
DANDA, DOUBLE_DANDA = "|", "||"
PUNCTUATION = (",", "?", "!", DANDA, DOUBLE_DANDA)
ORAL_VOWELS = ("O", "o", "a", "i", "u", "e", "E", "oi", "ou")
NASAL_VOWELS = ("O~", "o~", "a~", "i~", "u~", "e~", "E~")
VOWELS = ORAL_VOWELS + NASAL_VOWELS
CONSONANTS = ("k", "g", "N", "c", "j", "w", "q", "R", "t", "d", "n", "p", "b", "m", "y", "r", "l", "S", "s", "h")
PHONES = VOWELS + CONSONANTS

# Append-only v1 inventory (46 symbols, frozen forever to v0.x checkpoints)
SYMBOLS_V1: tuple[str, ...] = SPECIALS + PUNCTUATION + PHONES
SYMBOLS = SYMBOLS_V1
SYMBOL_TO_ID = {s: i for i, s in enumerate(SYMBOLS_V1)}

# Append-only unified v2 inventory (67 symbols: 46 v1 + 18 EN bilingual + oi~, ou~, <br>)
EN_VOWELS_V2 = ("I", "U", "@", "3", "V", "A", "ai", "au", "ei")
EN_CONSONANTS_V2 = ("f", "v", "T", "D", "z", "Z", "r\\", "W", "L")
EXTRA_V2 = ("oi~", "ou~", "<br>")
SYMBOLS_V2: tuple[str, ...] = SYMBOLS_V1 + EN_VOWELS_V2 + EN_CONSONANTS_V2 + EXTRA_V2
SYMBOL_TO_ID_V2 = {s: i for i, s in enumerate(SYMBOLS_V2)}

VOWELS_V2 = VOWELS + EN_VOWELS_V2 + ("oi~", "ou~")
CONSONANTS_V2 = CONSONANTS + EN_CONSONANTS_V2
PHONES_V2 = VOWELS_V2 + CONSONANTS_V2
PHONE_SET = frozenset(PHONES)
PHONE_SET_V2 = frozenset(PHONES_V2)
PHONE_IDS = frozenset(SYMBOL_TO_ID[p] for p in PHONES) | {SYMBOL_TO_ID[UNK]}
PHONE_IDS_V2 = frozenset(SYMBOL_TO_ID_V2[p] for p in PHONES_V2) | {SYMBOL_TO_ID_V2[UNK]}
VOWEL_SET = frozenset(VOWELS)
VOWEL_SET_V2 = frozenset(VOWELS_V2)
NASAL_VOWEL_MAP = {v: v + "~" for v in ORAL_VOWELS[:7]}
NASAL_VOWEL_MAP_V2 = {**NASAL_VOWEL_MAP, "oi": "oi~", "ou": "ou~"}
VOICELESS = frozenset(("k", "c", "w", "t", "p", "S", "s", "f", "T"))
WEIGHT_NONE, WEIGHT_LIGHT, WEIGHT_HEAVY = 0, 1, 2

_CONS_NO_H = frozenset(CONSONANTS_V2) - {"h"}
_NO_SP_AFTER = frozenset((BOS, SP, "<br>", *PUNCTUATION))
_BOS_ID, _EOS_ID, _SP_ID, _UNK_ID = (SYMBOL_TO_ID[k] for k in (BOS, EOS, SP, UNK))
_HASANTA, _NUKTA, _CHANDRABINDU, _ANUSVARA, _VISARGA, _KHANDA_TA = "\u09cd", "\u09bc", "\u0981", "\u0982", "\u0983", "\u09ce"
_ZWJ, _ZWNJ, _RY_SEQ = "\u200d", "\u200c", "র\u200d\u09cdয"
_CODA_KIND = {_KHANDA_TA: "K", _ANUSVARA: "M", _VISARGA: "H"}
_SKIP_CHARS = frozenset((_ZWJ, _ZWNJ, _NUKTA, "\u09f7", "\u09fa"))
_HIGH_VOWELS, _HIGH_VSIGNS = frozenset("ইঈউঊঋ"), frozenset("\u09bf\u09c0\u09c1\u09c2\u09c3")
_INDEPENDENT_VOWELS = {"অ": ("O",), "আ": ("a",), "ই": ("i",), "ঈ": ("i",), "উ": ("u",), "ঊ": ("u",), "ঋ": ("r", "i"), "এ": ("e",), "ঐ": ("oi",), "ও": ("o",), "ঔ": ("ou",)}
_VOWEL_SIGNS = {"\u09be": ("a",), "\u09bf": ("i",), "\u09c0": ("i",), "\u09c1": ("u",), "\u09c2": ("u",), "\u09c3": ("r", "i"), "\u09c7": ("e",), "\u09c8": ("oi",), "\u09cb": ("o",), "\u09cc": ("ou",), "\u09d7": ("ou",)}
_CONSONANTS = {
    c: (p[0], len(p) > 1) for c, p in (
        kv.split(":") for kv in (
            "ক:k খ:kh গ:g ঘ:gh ঙ:N চ:c ছ:ch জ:j ঝ:jh ঞ:n ট:w ঠ:wh ড:q ঢ:qh ণ:n ত:t থ:th দ:d ধ:dh ন:n "
            "প:p ফ:ph ব:b ভ:bh ম:m য:j র:r ল:l শ:S ষ:S স:S হ:h \u09dc:R \u09dd:Rh \u09df:y"
        ).split()
    )
}
_CONS_EMIT = {k: (b, "h") if a else (b,) for k, (b, a) in _CONSONANTS.items()}
_CONS_GEM = {k: (b, b, "h") if a else (b, b) for k, (b, a) in _CONSONANTS.items()}
_NUKTA_COMPOSE = (("\u09a1\u09bc", "\u09dc"), ("\u09a2\u09bc", "\u09dd"), ("\u09af\u09bc", "\u09df"))
_SPECIAL_CONJ = {
    ("ক", "ষ"): (("k", "h"), ("k", "k", "h"), False, ("ksha_initial", "initial ক্ষ -> /kʰ/"), ("ksha_medial", "medial ক্ষ -> geminate /kkʰ/")),
    ("ক", "ষ", "ম"): (("k", "k", "h"), ("k", "k", "h"), True, ("kshma", "ক্ষ্ম -> /kkʰ/ + nasalization"), ("kshma", "ক্ষ্ম -> /kkʰ/ + nasalization")),
    ("ক", "ষ", "য"): (("k", "k", "h"), ("k", "k", "h"), False, ("kshya", "ক্ষ্য -> /kkʰ/"), ("kshya", "ক্ষ্য -> /kkʰ/")),
    ("জ", "ঞ"): (("g",), ("g", "g"), True, ("gya_initial", "initial জ্ঞ -> /gæ̃/"), ("gya_medial", "medial জ্ঞ -> geminate /gg/ + nasalization")),
    ("হ", "ম"): (("m", "m", "h"), ("m", "m", "h"), False, ("hma", "হ্ম -> /mmʰ/"), ("hma", "হ্ম -> /mmʰ/")),
    ("হ", "য"): (("h",), ("j", "j", "h"), False, ("hya_initial", "initial হ্য -> /hæ/"), ("hya", "হ্য -> /dʒdʒʰ/")),
    ("হ", "ন"): (("n", "n", "h"), ("n", "n", "h"), False, ("hna", "হ্ন -> /nnʰ/"), ("hna", "হ্ন -> /nnʰ/")),
    ("হ", "ণ"): (("n", "n", "h"), ("n", "n", "h"), False, ("hna", "হ্ণ -> /nnʰ/"), ("hna", "হ্ণ -> /nnʰ/")),
    ("হ", "ল"): (("l", "l", "h"), ("l", "l", "h"), False, ("hla", "হ্ল -> /llʰ/"), ("hla", "হ্ল -> /llʰ/")),
    ("ষ", "ণ"): (("S", "n"), ("S", "n"), False, None, None),
}
_PHALA_META = {"য": ("jophola", "্য"), "ব": ("bophola", "্ব"), "ম": ("mophola", "্ম")}


def _compose_nukta(s: str) -> str:
    for src, dst in _NUKTA_COMPOSE:
        if src in s:
            s = s.replace(src, dst)
    return s


# Load shared Phonology v2.0 tables
_V2_RULES_PATH = Path(__file__).resolve().parents[1] / "shobdo" / "rules" / "phonology_v2.json"
_V2_RULES = json.loads(_V2_RULES_PATH.read_text(encoding="utf-8"))
_TATSAMA_PREF_1 = frozenset(_compose_nukta(x) for x in _V2_RULES["tatsama_prefixes_1"])
_TATSAMA_PREF_2 = frozenset(_compose_nukta(x) for x in _V2_RULES["tatsama_prefixes_2"])
_MEDIAL_O_WORDS = frozenset(_compose_nukta(x) for x in _V2_RULES["medial_o_words"])
_COMPOUND_FIRST = tuple(sorted({_compose_nukta(x) for x in _V2_RULES["compound_first_stems"]}, key=len, reverse=True))
_COMPOUND_SECOND = frozenset(_compose_nukta(x) for x in _V2_RULES["compound_second_stems"])
_HOMOGRAPHS = frozenset(_compose_nukta(x) for x in _V2_RULES["homographs"])
_LOANWORD_FINAL_CLUSTERS = frozenset(tuple(c) for c in _V2_RULES["loanword_final_clusters"])
_V2_TO_V1_MAP: dict[str, tuple[str, ...]] = {k: tuple(v) for k, v in _V2_RULES["v2_to_v1_map"].items()}
_V2_TO_V1_IDS: dict[int, tuple[int, ...]] = {
    SYMBOL_TO_ID_V2[k]: tuple(SYMBOL_TO_ID[s] for s in v) for k, v in _V2_TO_V1_MAP.items()
}

_FINAL_O_WORDS = frozenset(_compose_nukta(
    "ছোট বড় ভাল কাল কোন মত কত যত তত শত গত নত হত মৃত হৃত কৃত ধৃত সত দৃঢ় গূঢ় প্রিয় শ্রেয় নব যুব শুভ তব মম পর দর "
    "হল গেল এল কর বল চল ধর পড় শোন দেখ জান মান আন রাখ থাক ভালো কালো কোনো মতো বার তের চৌদ্দ পনের ষোল সতের আঠার উনিশ দুটো তিনটে এত ওত যেন কেন হেন মেন নিজ"
).split())
_MONO_RAISE_O_WORDS = frozenset(_compose_nukta(
    "মন বন জন ধন ক্ষণ গুণ পুণ্য চোখ লোক রোগ শোক ভোগ যোগ বোধ ক্রোধ লোভ ক্ষোভ দোষ রোষ ঘোষ পোষ ভোর চোর জোর ডোর মোর তোর ঘোর ছোট বড় কোন হল মতো মত কত যত তত এত"
).split())
_LOWER_AE_PREFIXES = tuple(_compose_nukta(
    "এক এখন এমন এত এলাকা একা একে একটা একটি একজন কেন যেন হেন দেখা দেখে খেলা খেলে লেখা লেখে বেলা মেলা ফেলা চেনা চেনে "
    "গেল গেলা ভেলা ঠেলা কেমন যেমন তেমন সেমন বেশি বেশ নেতা নেওয়া দেওয়া হেলা সেকেলে এবার এভাবে এখানে এখনো এখনই একদম"
).split())
_LOWER_AE_EXACT, _LOWER_AE_PREF3 = frozenset(_LOWER_AE_PREFIXES), tuple(p for p in _LOWER_AE_PREFIXES if len(p) >= 3)
_M_PHALA_KEEP_M, _B_PHALA_KEEP_B, _S_DENTAL_FOLLOW, _S_STOP_FOLLOW = frozenset("কগঙটণনমল"), frozenset("গমব"), frozenset("তথনরল"), frozenset("টঠপফকখ")
_MARKS_TO_TOKEN = {"।": DANDA, "|": DANDA, ".": DANDA, "॥": DOUBLE_DANDA, ",": ",", ";": ",", ":": ",", "…": ",", "\u2013": ",", "\u2014": ",", "-": ",", "?": "?", "!": "!"}
_MARKS_TO_ID = {k: SYMBOL_TO_ID[v] for k, v in _MARKS_TO_TOKEN.items()}
_QUOTE_RE = re.compile("[" + re.escape("'\"`´‘’‚‛“”„‟«»‹›()[]{}") + "]+")
_PAREN_SPACE_RE = re.compile(r"[()\[\]{}]+")
_PIECE_RE = re.compile(r"(\s+|[" + re.escape("".join(_MARKS_TO_TOKEN)) + r"])")
_WORD_INTERNAL_HYPHEN_RE = re.compile(r"(?<=[^\s\-])-(?=[^\s\-])")
_NUM_RE = re.compile(r"[০-৯0-9]+")
_BN_DIGIT_TRANS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_BN_NUMS_0_99 = (
    "শূন্য এক দুই তিন চার পাঁচ ছয় সাত আট নয় দশ এগারো বারো তেরো চৌদ্দ পনেরো ষোলো সতেরো আঠারো উনিশ "
    "বিশ একুশ বাইশ তেইশ চব্বিশ পঁচিশ ছাব্বিশ সাতাশ আটাশ উনত্রিশ ত্রিশ একত্রিশ বত্রিশ তেত্রিশ চৌত্রিশ পঁয়ত্রিশ ছত্রিশ সাঁইত্রিশ আটত্রিশ উনচল্লিশ "
    "চল্লিশ একচল্লিশ বিয়াল্লিশ তেতাল্লিশ চুয়াল্লিশ পঁয়তাল্লিশ ছেচল্লিশ সাতচল্লিশ আটচল্লিশ উনপঞ্চাশ পঞ্চাশ একান্ন বায়ান্ন তিপ্পান্ন চুয়ান্ন পঞ্চান্ন ছাপ্পান্ন সাতান্ন আটান্ন উনষাট "
    "ষাট একষট্টি বাষট্টি তেষট্টি চৌষট্টি পঁয়ষট্টি ছেষট্টি সাতষট্টি আটষট্টি উনসত্তর সত্তর একাত্তর বাহাত্তর তিয়াত্তর চুয়াত্তর পঁচাত্তর ছিয়াত্তর সাতাত্তর আটাত্তর উনআশি "
    "আশি একাশি বিরাশি তিরাশি চুরাশি পঁচাশি ছিয়াশি সাতাশি আটাশি উননব্বই নব্বই একানব্বই বিরানব্বই তিরানব্বই চুরানব্বই পঁচানব্বই ছিয়ানব্বই সাতানব্বই আটানব্বই নিরানব্বই"
).split()


def number_to_bangla(n: int) -> str:
    """Convert integer to natural spoken Bengali words."""
    if n < 0:
        return "মাইনাস " + number_to_bangla(-n)
    if n < 100:
        return _BN_NUMS_0_99[n]
    parts = []
    for unit, name in ((10_000_000, "কোটি"), (100_000, "লক্ষ"), (1_000, "হাজার"), (100, "শো")):
        if n >= unit:
            q, n = divmod(n, unit)
            parts.append(_BN_NUMS_0_99[q] + "শো" if unit == 100 and q < 10 else f"{number_to_bangla(q)} {name}")
    if n:
        parts.append(_BN_NUMS_0_99[n])
    return " ".join(parts)


def _expand_num_match(m: re.Match) -> str:
    raw = m.group(0).translate(_BN_DIGIT_TRANS)
    return " ".join(_BN_NUMS_0_99[int(d)] for d in raw) if len(raw) > 9 else number_to_bangla(int(raw))


def expand_numbers(text: str) -> str:
    return _NUM_RE.sub(_expand_num_match, text)


@dataclass(frozen=True)
class Phonemized:
    symbols: tuple[str, ...]
    ids: tuple[int, ...]
    weight: tuple[int, ...]
    unknown: tuple[str, ...]

    def __len__(self) -> int:
        return len(self.ids)


def frontend_identity(schema: int = 1) -> dict:
    if schema == 1:
        return {"frontend": "shobdo-bn", "frontend_version": FRONTEND_VERSION, "symbols": list(SYMBOLS_V1)}
    if schema == 2:
        return {"frontend": "shobdo-bn", "frontend_version": 2, "symbols": list(SYMBOLS_V2)}
    raise ValueError(f"Unsupported symbol schema: {schema!r} (expected 1 or 2)")


_FINGERPRINT_V1 = hashlib.sha256(json.dumps(frontend_identity(1), sort_keys=True, ensure_ascii=False).encode()).hexdigest()
_FINGERPRINT_V2 = hashlib.sha256(json.dumps(frontend_identity(2), sort_keys=True, ensure_ascii=False).encode()).hexdigest()
_FINGERPRINT = _FINGERPRINT_V1


def frontend_fingerprint(schema: int = 1) -> str:
    if schema == 1:
        return _FINGERPRINT_V1
    if schema == 2:
        return _FINGERPRINT_V2
    raise ValueError(f"Unsupported symbol schema: {schema!r} (expected 1 or 2)")


def validate_schema_ids(ids: Sequence[int], expected_schema: int = 1) -> None:
    """Fail-loud guard preventing schema=2 token IDs from entering a schema=1 checkpoint."""
    limit = len(SYMBOLS_V1) if expected_schema == 1 else len(SYMBOLS_V2)
    for tid in ids:
        if tid < 0 or tid >= limit:
            if expected_schema == 1 and tid < len(SYMBOLS_V2):
                raise ValueError(
                    "Checkpoint expects schema=1 (46 symbols); pass schema=1 or project_v2_to_v1()"
                )
            raise ValueError(f"Token ID {tid} out of range for schema={expected_schema} (vocab={limit})")


def project_v2_to_v1(ids: Sequence[int]) -> list[int]:
    """Explicitly project schema=2 voice token IDs onto schema=1 (46-symbol) inventory."""
    out: list[int] = []
    for tid in ids:
        if 0 <= tid < len(SYMBOLS_V1):
            out.append(int(tid))
        elif tid in _V2_TO_V1_IDS:
            out.extend(_V2_TO_V1_IDS[tid])
        else:
            raise ValueError(f"Unknown schema=2 token ID: {tid}")
    return out


def normalize_bangla(text: str) -> str:
    """Legacy v0.x normalizer: NFC, nukta compose, expand digits, strip quotes/brackets."""
    if not text.isascii():
        text = unicodedata.normalize("NFC", text)
        if _NUKTA in text:
            text = _compose_nukta(text)
    if "।।" in text:
        text = text.replace("।।", "॥")
    if "||" in text:
        text = text.replace("||", "॥")
    if _ZWJ in text or _ZWNJ in text:
        text = text.replace(_RY_SEQ, "\uE000").replace(_ZWJ, "").replace(_ZWNJ, "").replace("\uE000", _RY_SEQ)
    out = _NUM_RE.sub(_expand_num_match, text)
    if _NUKTA in out:
        out = _compose_nukta(out)
    return " ".join(_QUOTE_RE.sub("", out).split())


def _segment_aksharas(word: str) -> tuple[list[tuple], list[str]]:
    """Parse one Bengali word into akshara tuples: (kind, val, vsign, hasanta_end, nasal, ry, raw)."""
    units, unknown, i, n = [], [], 0, len(word)
    while i < n:
        ch = word[i]
        is_ry = ch == "র" and word.startswith(_RY_SEQ, i)
        if is_ry or ch in _CONSONANTS:
            start = i
            if is_ry:
                cons, i, hasanta_end = ("র", "য"), i + 4, False
            else:
                clist, i, hasanta_end = [ch], i + 1, False
                while i < n and word[i] == _HASANTA:
                    if i + 1 < n and word[i + 1] in _CONSONANTS:
                        clist.append(word[i + 1])
                        i += 2
                    else:
                        hasanta_end, i = True, i + 1
                        break
                cons = tuple(clist)
            vsign = None
            if not hasanta_end and i < n and word[i] in _VOWEL_SIGNS:
                vsign, i = word[i], i + 1
            nasal = i < n and word[i] == _CHANDRABINDU
            if nasal:
                i += 1
            if not is_ry and i < n and word[i] == _NUKTA:
                i += 1
            units.append(("C", cons, vsign, hasanta_end, nasal, is_ry, word[start:i]))
        elif ch in _INDEPENDENT_VOWELS:
            start, i = i, i + 1
            nasal = i < n and word[i] == _CHANDRABINDU
            if nasal:
                i += 1
            units.append(("V", ch, None, False, nasal, False, word[start:i]))
        elif (ck := _CODA_KIND.get(ch)) is not None:
            units.append((ck, (), None, True, False, False, ch))
            i += 1
        elif ch == _CHANDRABINDU:
            if units:
                u = units[-1]
                units[-1] = (*u[:4], True, u[5], u[6])
            i += 1
        elif ch in _SKIP_CHARS:
            i += 1
        else:
            unknown.append(ch)
            units.append(("U", (), None, False, False, False, ch))
            i += 1
    return units, unknown


def _nasalize_last(phones: list[str], schema: int = 1) -> None:
    nmap = NASAL_VOWEL_MAP_V2 if schema == 2 else NASAL_VOWEL_MAP
    for idx in range(len(phones) - 1, -1, -1):
        if (nv := nmap.get(phones[idx])) is not None:
            phones[idx] = nv
            return


def _has_high(u: tuple) -> bool:
    return (u[0] == "V" and u[1] in _HIGH_VOWELS) or (u[0] == "C" and u[2] in _HIGH_VSIGNS)


def _has_ksha_gya(u: tuple) -> bool:
    return u[0] == "C" and len(u[1]) >= 2 and u[1][:2] in (("ক", "ষ"), ("জ", "ঞ"))


def _split_compound(word: str) -> tuple[str, str] | None:
    """Deterministic longest-match Bangla compound stem splitter (requires both stems registered)."""
    if len(word) < 4:
        return None
    for first in _COMPOUND_FIRST:
        if len(word) > len(first) + 1 and word.startswith(first):
            rest = word[len(first):]
            if rest in _COMPOUND_SECOND:
                return first, rest
    return None


def _is_loanword_word(word: str, units: list[tuple]) -> bool:
    if "\u09cdয\u09be" in word or _RY_SEQ in word:
        return True
    has_pha = any(u[0] == "C" and "ফ" in u[1] for u in units)
    if has_pha and any(u[0] == "C" and u[1] == ("স",) for u in units):
        return True
    last_u = units[-1] if units else None
    if last_u and last_u[0] == "C" and len(last_u[1]) >= 2:
        if last_u[1][-1] in ("ট", "ঠ", "ড", "ঢ") or last_u[1] in _LOANWORD_FINAL_CLUSTERS:
            return True
    return False


def _is_loanword_final_cluster(cons: tuple[str, ...], word: str) -> bool:
    if len(cons) < 2:
        return False
    if cons[-1] in ("ট", "ঠ", "ড", "ঢ"):
        return True
    if cons in _LOANWORD_FINAL_CLUSTERS:
        return True
    if cons == ("ঙ", "ক") and "\u09cdয\u09be" in word:
        return True
    return False


def _tatsama_prefix_blocks_deletion(word: str, units: list[tuple], idx: int) -> bool:
    n_units = len(units)
    if n_units < 4:
        return False
    if idx == 1:
        u0_raw = units[0][6]
        u01_raw = units[0][6] + units[1][6]
        if u01_raw in _TATSAMA_PREF_2:
            return True
        if u0_raw in _TATSAMA_PREF_1:
            return True
    elif idx == 2:
        u01_raw = units[0][6] + units[1][6]
        if u01_raw in _TATSAMA_PREF_2:
            return True
    return False


def _emit_single_cons(ch: str, schema: int, loan_s: bool) -> tuple[str, ...]:
    if schema == 2 and ch == "ফ":
        return ("f",)
    if loan_s and ch == "স":
        return ("s",)
    return _CONS_EMIT[ch]


def _analyze_stem(
    word: str,
    mode: str,
    trace: list[dict] | None,
    rules: str = "v2",
    schema: int = 1,
) -> tuple[list[str], list[int], list[str]]:
    units, unknown = _segment_aksharas(word)
    if not units:
        return [], [], unknown
    is_phon = mode == "phonological"
    is_v2 = rules == "v2" and is_phon
    loan_word = _is_loanword_word(word, units) if is_v2 else False
    phones: list[str] = []
    # vowel_records: (phone_idx, is_closed, origin, unit_idx, is_enclitic_vowel)
    vowel_records: list[tuple[int, bool, str, int, bool]] = []
    n_units, prev_dropped = len(units), False
    vset = VOWEL_SET_V2 if schema == 2 else VOWEL_SET

    for idx, (kind, val, vsign, hasanta_end, nasal, ry_special, raw) in enumerate(units):
        is_first, is_last = idx == 0, idx == n_units - 1
        next_u = units[idx + 1] if idx + 1 < n_units else None
        prev_u = units[idx - 1] if idx > 0 else None
        if kind in ("U", "M"):
            phones.append(UNK if kind == "U" else "N")
            prev_dropped = False
            continue
        if kind == "K":
            phones.append("t")
            prev_dropped = False
            if trace is not None:
                trace.append({"unit": raw, "rule": "khanda_ta", "detail": "ৎ -> coda /t/ (no schwa)"})
            continue
        if kind == "H":
            prev_dropped = False
            if is_phon and next_u is not None and next_u[0] == "C" and next_u[1]:
                base = _CONSONANTS[next_u[1][0]][0]
                phones.append(base)
                if trace is not None:
                    trace.append({"unit": raw, "rule": "visarga_gemination", "detail": f"ঃ geminates following /{base}/"})
            else:
                phones.append("h")
            continue

        geminated_prev_nasal = dropped_here = False
        v_origin = "vsign"
        is_enclitic_v = False
        if kind == "V":
            v_seq = list(_INDEPENDENT_VOWELS[val])
            v_origin = "ind_v"
            is_enclitic_v = is_last and not is_first and val in ("ই", "ও")
            if is_phon:
                if val == "অ" and ((next_u is not None and (_has_high(next_u) or _has_ksha_gya(next_u))) or word in _MONO_RAISE_O_WORDS):
                    v_seq = ["o"]
                    if trace is not None:
                        trace.append({"unit": raw, "rule": "vowel_harmony", "detail": "অ -> /o/ before high vowel or ক্ষ/জ্ঞ"})
                elif val == "এ" and is_first and (word in _LOWER_AE_EXACT or word.startswith(_LOWER_AE_PREF3)) and not (next_u is not None and _has_high(next_u)):
                    v_seq = ["E"]
                    v_origin = "ae_lower"
                    if trace is not None:
                        trace.append({"unit": raw, "rule": "ae_lowering", "detail": "এ -> /æ/ (open front lowering)"})
        else:
            cons, force_ae = val, False
            is_iya_final = (
                is_v2 and is_last and not is_first and cons == ("\u09df",) and vsign is None and not hasanta_end
                and prev_u is not None and prev_u[0] == "C" and prev_u[2] == "\u09c0"
            )
            if not is_phon:
                for c in cons:
                    phones.extend(_CONS_EMIT[c])
            elif len(cons) == 1:
                if is_phon and cons[0] == "\u09df" and (vsign is not None or is_iya_final) and phones and phones[-1] in vset:
                    if trace is not None:
                        trace.append({"unit": raw, "rule": "intervocalic_y_hiatus", "detail": "silent intervocalic orthographic য় glide"})
                else:
                    loan_s = is_v2 and cons[0] == "স" and loan_word and (is_last or is_first or next_u is None)
                    phones.extend(_emit_single_cons(cons[0], schema, loan_s))
            elif ry_special:
                phones.extend(("r", "y"))
                force_ae = vsign in (None, "\u09be")
                if trace is not None:
                    trace.append({"unit": raw, "rule": "ry_cluster", "detail": "র‍্য -> /r y æ/"})
            elif (spec := _SPECIAL_CONJ.get(cons)) is not None:
                p_init, p_med, sp_nasal, tr_init, tr_med = spec
                phones.extend(p_init if is_first else p_med)
                if sp_nasal:
                    nasal = True
                if is_first and ((cons == ("জ", "ঞ") and vsign == "\u09be") or (cons == ("হ", "য") and vsign in (None, "\u09be"))):
                    force_ae = True
                if trace is not None and (td := (tr_init if is_first else tr_med)):
                    trace.append({"unit": raw, "rule": td[0], "detail": td[1]})
            elif len(cons) == 2 and cons[1] in _PHALA_META and cons[0] != "র":
                c0, ph = cons
                tag, glyph = _PHALA_META[ph]
                if is_first:
                    phones.extend(_emit_single_cons(c0, schema, False))
                    if ph == "য" and vsign in (None, "\u09be"):
                        # v2 Rule 2: only raise initial C্য to /e/ before high vowel when vsign is None (not C্যা!)
                        can_raise_jophola = (vsign is None) if is_v2 else True
                        if can_raise_jophola and next_u is not None and _has_high(next_u):
                            vsign = "\u09c7"
                            if trace is not None:
                                trace.append({"unit": raw, "rule": "jophola_initial_raised", "detail": f"initial {c0}্য before high vowel -> /e/"})
                        else:
                            force_ae = True
                            if trace is not None:
                                trace.append({"unit": raw, "rule": "jophola_initial_ae", "detail": f"initial {c0}্য -> /æ/"})
                    elif ph == "ব" and trace is not None:
                        trace.append({"unit": raw, "rule": "bophola_initial", "detail": f"initial {c0}্ব -> silent ব"})
                    elif ph == "ম":
                        nasal = True
                        if trace is not None:
                            trace.append({"unit": raw, "rule": "mophola_initial", "detail": f"initial {c0}্ম -> silent ম + nasalization"})
                elif ph == "ব" and (c0 in _B_PHALA_KEEP_B or (c0 == "দ" and word.startswith("উদ"))):
                    phones.extend(_emit_single_cons(c0, schema, False))
                    phones.append("b")
                elif ph == "ম" and c0 in _M_PHALA_KEEP_M:
                    phones.extend(_emit_single_cons(c0, schema, False))
                    phones.append("m")
                elif prev_u is not None and prev_u[3]:
                    phones.extend(_emit_single_cons(c0, schema, False))
                    if ph == "ম":
                        nasal = True
                    if trace is not None:
                        trace.append({"unit": raw, "rule": f"{tag}_post_coda", "detail": f"post-coda {c0}{glyph} -> non-geminate"})
                else:
                    phones.extend(_CONS_GEM[c0])
                    if ph == "ম":
                        nasal = geminated_prev_nasal = True
                    if trace is not None:
                        trace.append({"unit": raw, "rule": f"{tag}_geminate", "detail": f"medial {c0}{glyph} -> geminate /{_CONSONANTS[c0][0] * 2}/{' + nasalization' if ph == 'ম' else ''}"})
            else:
                emit_c = cons
                if len(cons) >= 3 and (cons[-1] == "য" or (cons[-1] == "ব" and cons[-2] not in _B_PHALA_KEEP_B)):
                    if cons[-1] == "য" and is_first and vsign in (None, "\u09be"):
                        force_ae = True
                    emit_c = cons[:-1]
                last_ci = len(emit_c) - 1
                for ci, c in enumerate(emit_c):
                    if ci < last_ci and ((c in ("স", "শ") and emit_c[ci + 1] in _S_DENTAL_FOLLOW) or (c == "স" and emit_c[ci + 1] in _S_STOP_FOLLOW)):
                        phones.append("s")
                    elif ci < last_ci and _CONSONANTS[c][1] and emit_c[ci + 1] not in ("র", "ল"):
                        phones.append("f" if (schema == 2 and c == "ফ") else _CONSONANTS[c][0])
                    else:
                        phones.extend(_emit_single_cons(c, schema, is_v2 and loan_word and c == "স"))

            v_seq = []
            if hasanta_end:
                pass
            elif force_ae:
                v_seq = ["E"]
                v_origin = "force_ae"
            elif vsign is not None:
                v_seq = list(_VOWEL_SIGNS[vsign])
                v_origin = "vsign"
                if is_phon and vsign == "\u09c7" and is_first and (word in _LOWER_AE_EXACT or word.startswith(_LOWER_AE_PREF3)) and not (next_u is not None and _has_high(next_u)):
                    v_seq = ["E"]
                    v_origin = "ae_lower"
                    if trace is not None:
                        trace.append({"unit": raw, "rule": "ae_lowering", "detail": "ে -> /æ/ (front-low stem)"})
            elif not is_phon:
                v_seq = ["O"]
                v_origin = "inherent"
            else:
                v_origin = "inherent"
                drop_schwa = raise_o = False
                if is_last and not is_first:
                    if is_iya_final:
                        raise_o = True
                        if trace is not None:
                            trace.append({"unit": raw, "rule": "tatsama_final_iya", "detail": "kept final /o/ in -ঈয় suffix"})
                    elif len(cons) >= 2:
                        if is_v2 and _is_loanword_final_cluster(cons, word):
                            drop_schwa = True
                            if trace is not None:
                                trace.append({"unit": raw, "rule": "loanword_cluster_final_drop", "detail": f"dropped final schwa on loanword cluster {raw}"})
                        else:
                            raise_o = True
                            if trace is not None:
                                trace.append({"unit": raw, "rule": "final_schwa_kept_conjunct", "detail": "kept final /o/ after consonant cluster or visarga"})
                    elif prev_u is not None and prev_u[0] == "H":
                        raise_o = True
                        if trace is not None:
                            trace.append({"unit": raw, "rule": "final_schwa_kept_conjunct", "detail": "kept final /o/ after consonant cluster or visarga"})
                    elif cons == ("হ",):
                        raise_o = True
                    elif is_v2 and n_units >= 3 and (
                        (cons == ("ত",) and prev_u is not None and prev_u[0] == "C" and (prev_u[2] == "\u09bf" or (prev_u[1] == ("হ",) and prev_u[2] is None)))
                        or (cons in (("ম",), ("র",)) and prev_u is not None and prev_u[0] == "C" and prev_u[1] == ("ত",) and prev_u[2] is None)
                        or (n_units >= 4 and cons == ("\u09df",) and prev_u is not None and prev_u[0] == "C" and prev_u[1] == ("ম",) and prev_u[2] is None)
                    ):
                        raise_o = True
                        if trace is not None:
                            trace.append({"unit": raw, "rule": "tatsama_final_o_suffix", "detail": f"kept final /o/ on tatsama suffix {raw}"})
                    elif word in _FINAL_O_WORDS:
                        raise_o = True
                        if trace is not None:
                            trace.append({"unit": raw, "rule": "final_schwa_lexical", "detail": f"kept final /o/ in lexicalized '{word}'"})
                    else:
                        drop_schwa = True
                        if trace is not None:
                            det = "dropped word-final schwa after য়" if (cons == ("\u09df",) and prev_u is not None and prev_u[0] == "C" and prev_u[2] is None) else f"অ-লোপ: dropped word-final schwa on {raw}"
                            trace.append({"unit": raw, "rule": "schwa_deletion_final", "detail": det})
                elif idx == n_units - 2 and not is_first and len(cons) == 1 and cons != ("হ",) and (prev_u is None or prev_u[0] != "H") and next_u[0] == "V" and next_u[1] in ("ও", "ই"):
                    drop_schwa = True
                    if trace is not None:
                        trace.append({"unit": raw, "rule": "schwa_deletion_enclitic", "detail": f"অ-লোপ: dropped schwa before enclitic {next_u[1]}"})
                elif not is_first and not is_last and not prev_dropped and n_units >= 3 and len(cons) == 1 and not prev_u[3] and prev_u[0] in ("V", "C") and next_u[0] == "C" and len(next_u[1]) == 1 and next_u[2] is not None and not (is_v2 and _tatsama_prefix_blocks_deletion(word, units, idx)) and (
                    (idx == 1 and (prev_u[0] == "V" or prev_u[2] is not None or n_units >= 4 or (next_u[2] in "\u09c7\u09bf\u09cb" and (next_u[1][0] == "ছ" or (cons[0] in "রল\u09dc" and next_u[1][0] in "তবল")))))
                    or (idx >= 2 and not (next_u[2] == "\u09c7" and next_u[1][0] not in "দকছবল" and (idx == n_units - 2 or (idx == n_units - 3 and units[-1][0] == "C" and units[-1][1] == ("র",) and units[-1][2] is None))))
                ):
                    drop_schwa = True
                    if trace is not None:
                        trace.append({"unit": raw, "rule": "schwa_deletion_medial", "detail": f"অ-লোপ: dropped medial schwa in {raw}"})
                if not drop_schwa:
                    if next_u is not None and (_has_high(next_u) or _has_ksha_gya(next_u)):
                        raise_o = True
                        if trace is not None:
                            trace.append({"unit": raw, "rule": "vowel_harmony", "detail": f"স্বরসঙ্গতি: {raw} অ -> /o/ before high vowel/ক্ষ/জ্ঞ"})
                    elif is_first and len(cons) >= 2 and cons[1] == "র":
                        raise_o = True
                        if trace is not None:
                            trace.append({"unit": raw, "rule": "rphola_raise_o", "detail": f"initial র-ফলা raises {raw} অ -> /o/"})
                    elif is_first and word in _MONO_RAISE_O_WORDS:
                        raise_o = True
                        if trace is not None:
                            trace.append({"unit": raw, "rule": "lexical_raise_o", "detail": f"raised অ -> /o/ in '{word}'"})
                    elif is_v2 and not is_first and not is_last and (
                        (next_u is not None and (next_u[0] == "V" or (next_u[0] == "C" and next_u[2] is not None)))
                        or word in _MEDIAL_O_WORDS
                    ):
                        raise_o = True
                        if trace is not None:
                            trace.append({"unit": raw, "rule": "tatsama_medial_raise_o", "detail": f"retained non-initial open অ -> /o/ in {raw}"})
                    elif not is_first and is_last:
                        raise_o = True
                    v_seq = ["o"] if raise_o else ["O"]
            # v2 Rule 2: exempt ফ from coda deaspiration (bilabial/labiodental fricative)
            if is_phon and not v_seq and len(cons) == 1 and _CONSONANTS[cons[0]][1] and not (is_v2 and cons[0] == "ফ"):
                phones.pop()
                if trace is not None:
                    trace.append({"unit": raw, "rule": "coda_deaspiration", "detail": f"coda deaspiration on {raw}"})
            dropped_here = not v_seq and not hasanta_end

        prev_dropped = dropped_here
        if nasal and v_seq:
            _nasalize_last(v_seq, schema=schema)
        elif (nasal or geminated_prev_nasal) and not v_seq:
            _nasalize_last(phones, schema=schema)
        if v_seq:
            closed = next_u is not None and (next_u[0] in ("K", "M") or (next_u[0] == "C" and len(next_u[1]) >= 2))
            for p in v_seq:
                phones.append(p)
                if p in vset:
                    vowel_records.append((len(phones) - 1, closed, v_origin, idx, is_enclitic_v))

    # v2 Rule 3: 2-pass syllable-level regressive vowel harmony after schwa deletion
    if is_v2 and len(vowel_records) >= 2:
        has_following_non_enclitic_high = [False] * len(vowel_records)
        seen_high = False
        for si in range(len(vowel_records) - 1, -1, -1):
            v_idx, _, _, _, is_enc = vowel_records[si]
            has_following_non_enclitic_high[si] = seen_high
            if not is_enc and phones[v_idx] in ("i", "u", "i~", "u~"):
                seen_high = True
            elif phones[v_idx] not in ("e", "e~"):
                seen_high = False

        for si in range(len(vowel_records) - 2, -1, -1):
            v_idx, _, origin, _, _ = vowel_records[si]
            nxt_idx, _, _, _, nxt_enc = vowel_records[si + 1]
            cur_v, nxt_v = phones[v_idx], phones[nxt_idx]
            if si == 0 and origin == "inherent" and cur_v in ("O", "O~"):
                if (not nxt_enc and nxt_v in ("i", "u", "i~", "u~")) or (nxt_v in ("e", "e~") and has_following_non_enclitic_high[si]):
                    phones[v_idx] = "o~" if cur_v.endswith("~") else "o"
                    if trace is not None:
                        trace.append({"unit": word, "rule": "regressive_verb_harmony", "detail": "post-deletion syllable harmony O -> /o/"})
            elif si == 0 and origin == "ae_lower" and cur_v in ("E", "E~") and has_following_non_enclitic_high[si]:
                phones[v_idx] = "e~" if cur_v.endswith("~") else "e"
                if trace is not None:
                    trace.append({"unit": word, "rule": "ae_harmony_cancel", "detail": "high vowel cancels front lowering E -> /e/"})

    weights = [WEIGHT_NONE] * len(phones)
    n_v = len(vowel_records)
    for syl_i, (v_idx, is_closed, _, _, _) in enumerate(vowel_records):
        next_v = vowel_records[syl_i + 1][0] if syl_i + 1 < n_v else len(phones)
        coda = sum(1 for k in range(v_idx + 1, next_v) if phones[k] in _CONS_NO_H)
        weights[v_idx] = WEIGHT_HEAVY if (is_closed or syl_i == 0 or coda >= 2 or (syl_i == n_v - 1 and coda >= 1)) else WEIGHT_LIGHT
    return phones, weights, unknown


def _analyze_word(
    word: str,
    mode: str,
    trace: list[dict] | None,
    rules: str = "v2",
    schema: int = 1,
) -> tuple[list[str], list[int], list[str]]:
    if _NUKTA in word:
        word = _compose_nukta(word)
    if rules == "v2" and mode == "phonological":
        split = _split_compound(word)
        if split is not None:
            left, right = split
            if trace is not None:
                trace.append({"unit": word, "rule": "compound_split", "detail": f"compound split: {left} + {right}"})
            lp, lw, lu = _analyze_stem(left, mode, trace, rules=rules, schema=schema)
            rp, rw, ru = _analyze_stem(right, mode, trace, rules=rules, schema=schema)
            return lp + rp, lw + rw, lu + ru
    return _analyze_stem(word, mode, trace, rules=rules, schema=schema)


@lru_cache(maxsize=65536)
def _word_cached(word: str, mode: str, rules: str, schema: int) -> tuple[tuple[str, ...], tuple[int, ...], tuple[int, ...], tuple[str, ...], bool]:
    phones, weights, unknown = _analyze_word(word, mode, None, rules=rules, schema=schema)
    s2i = SYMBOL_TO_ID_V2 if schema == 2 else SYMBOL_TO_ID
    pset = PHONE_SET_V2 if schema == 2 else PHONE_SET
    return tuple(phones), tuple(s2i.get(s, _UNK_ID) for s in phones), tuple(weights), tuple(unknown), any(s in pset for s in phones)


def word_to_phonemes(
    word: str,
    mode: str = "phonological",
    trace: list[dict] | None = None,
    *,
    rules: str = "v2",
    schema: int = 1,
) -> tuple[list[str], list[int], list[str]]:
    """Convert one normalized Bengali word to ``(phones, weights, unknown)``."""
    if trace is not None:
        return _analyze_word(word, mode, trace, rules=rules, schema=schema)
    phones, _, weights, unknown, _ = _word_cached(word, mode, rules, schema)
    return list(phones), list(weights), list(unknown)


def _should_invoke_g2p_fallback(word: str) -> bool:
    if word in _HOMOGRAPHS:
        return True
    if _split_compound(word) is not None:
        return False
    units, _ = _segment_aksharas(word)
    return len(units) >= 5


def _weights_for_phones(phones: Sequence[str], schema: int = 1) -> list[int]:
    vset = VOWEL_SET_V2 if schema == 2 else VOWEL_SET
    v_pos = [i for i, p in enumerate(phones) if p in vset]
    weights = [WEIGHT_NONE] * len(phones)
    for si, vi in enumerate(v_pos):
        nv = v_pos[si + 1] if si + 1 < len(v_pos) else len(phones)
        coda = sum(1 for k in range(vi + 1, nv) if phones[k] in _CONS_NO_H)
        weights[vi] = WEIGHT_HEAVY if (si == 0 or coda >= 2 or (si == len(v_pos) - 1 and coda >= 1)) else WEIGHT_LIGHT
    return weights


def phonemize(
    text: str,
    mode: str = "phonological",
    *,
    rules: str = "v2",
    schema: int = 1,
    normalize: bool = False,
    g2p_fallback: Callable[[str, str, str], list[str] | None] | None = None,
) -> Phonemized:
    """Convert Bangla text into model token IDs, prosodic weights, and unknown characters."""
    if schema not in (1, 2):
        raise ValueError(f"Unsupported schema={schema!r}; expected 1 or 2")
    if normalize:
        from shobdo_norm import normalize_text

        cleaned = normalize_text(text)
        cleaned = _PAREN_SPACE_RE.sub(" ", cleaned)
        cleaned = _QUOTE_RE.sub("", cleaned)
        cleaned = " ".join(cleaned.split())
    else:
        cleaned = normalize_bangla(text)
    if not cleaned:
        raise ValueError("nothing to pronounce")

    if rules == "v2":
        # Word-internal hyphen (e.g. মা-বাবা) maps to <sp> rather than comma pause
        cleaned = _WORD_INTERNAL_HYPHEN_RE.sub(" ", cleaned)

    s2i = SYMBOL_TO_ID_V2 if schema == 2 else SYMBOL_TO_ID
    pset = PHONE_SET_V2 if schema == 2 else PHONE_SET
    symbols, ids, weights, unknown, has_phone = [BOS], [_BOS_ID], [WEIGHT_NONE], [], False
    marks_get, marks_id, no_sp, wc = _MARKS_TO_TOKEN.get, _MARKS_TO_ID, _NO_SP_AFTER, _word_cached

    pieces = [p for p in _PIECE_RE.split(cleaned) if p]
    for pi, piece in enumerate(pieces):
        if piece == " ":
            if symbols[-1] not in no_sp:
                symbols.append(SP)
                ids.append(_SP_ID)
                weights.append(WEIGHT_NONE)
        elif (tok := marks_get(piece)) is not None:
            if symbols[-1] == SP:
                symbols.pop()
                ids.pop()
                weights.pop()
            if symbols[-1] != tok and symbols[-1] != BOS:
                symbols.append(tok)
                ids.append(marks_id[piece])
                weights.append(WEIGHT_NONE)
        else:
            used_fallback = False
            if g2p_fallback is not None and _should_invoke_g2p_fallback(piece):
                left_ctx = "".join(pieces[max(0, pi - 4):pi]).strip()
                right_ctx = "".join(pieces[pi + 1:pi + 5]).strip()
                cand = g2p_fallback(piece, left_ctx, right_ctx)
                if cand and all(s in s2i for s in cand):
                    wp = tuple(cand)
                    wi = tuple(s2i[s] for s in cand)
                    ww = tuple(_weights_for_phones(cand, schema=schema))
                    wu = ()
                    wh = any(s in pset for s in cand)
                    used_fallback = True
            if not used_fallback:
                wp, wi, ww, wu, wh = wc(piece, mode, rules, schema)
            if wu:
                unknown.extend(wu)
            if wp:
                symbols.extend(wp)
                ids.extend(wi)
                weights.extend(ww)
                if wh:
                    has_phone = True
    if symbols[-1] == SP:
        symbols.pop()
        ids.pop()
        weights.pop()
    if not has_phone:
        raise ValueError("nothing to pronounce")
    symbols.append(EOS)
    ids.append(_EOS_ID)
    weights.append(WEIGHT_NONE)
    return Phonemized(tuple(symbols), tuple(ids), tuple(weights), tuple(unknown))


_SENT_SPLIT_RE = re.compile(r"(?<=[।|?!॥])\s+")
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[,;:])\s+")


def split_utterances(text: str, max_tokens: int = 200, *, rules: str = "v2", normalize: bool = True) -> list[str]:
    """Split arbitrarily long Bangla text into <=max_tokens pronounceable chunks at sentence/clause boundaries."""
    raw = text.strip()
    if not raw:
        return []
    sentences = [s.strip() for s in _SENT_SPLIT_RE.split(raw) if s.strip()]
    chunks: list[str] = []
    cur: list[str] = []

    def _tok_len(s: str) -> int:
        try:
            return len(phonemize(s, rules=rules, normalize=normalize).ids)
        except ValueError:
            return 0

    for sent in sentences:
        if _tok_len(sent) > max_tokens:
            if cur:
                chunks.append(" ".join(cur))
                cur = []
            clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(sent) if c.strip()]
            for clause in clauses:
                if _tok_len(clause) <= max_tokens:
                    chunks.append(clause)
                else:
                    words = clause.split()
                    buf: list[str] = []
                    for w in words:
                        trial = " ".join(buf + [w])
                        if buf and _tok_len(trial) > max_tokens:
                            chunks.append(" ".join(buf))
                            buf = [w]
                        else:
                            buf.append(w)
                    if buf:
                        chunks.append(" ".join(buf))
            continue
        trial = " ".join(cur + [sent])
        if cur and _tok_len(trial) > max_tokens:
            chunks.append(" ".join(cur))
            cur = [sent]
        else:
            cur.append(sent)
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def trace_text(text: str, *, rules: str = "v2", schema: int = 1, normalize: bool = False) -> dict:
    """Return word-by-word phonological derivation comparing naive vs phonological reading."""
    if normalize:
        from shobdo_norm import normalize_text

        cleaned = " ".join(_QUOTE_RE.sub("", _PAREN_SPACE_RE.sub(" ", normalize_text(text))).split())
    else:
        cleaned = normalize_bangla(text)
    cleaned_tok = _WORD_INTERNAL_HYPHEN_RE.sub(" ", cleaned) if rules == "v2" else cleaned
    words_out = []
    for piece in _PIECE_RE.split(cleaned_tok):
        if not piece or piece == " " or piece in _MARKS_TO_TOKEN:
            continue
        events: list[dict] = []
        p_phones, p_weights, p_unk = _analyze_word(piece, "phonological", events, rules=rules, schema=schema)
        n_phones = list(_word_cached(piece, "naive", rules, schema)[0])
        words_out.append({
            "word": piece, "naive": n_phones, "phonological": p_phones,
            "weights": p_weights, "changed": p_phones != n_phones, "rules": events, "unknown": p_unk,
        })
    full = phonemize(text, mode="phonological", rules=rules, schema=schema, normalize=normalize)
    return {"normalized": cleaned, "symbols": list(full.symbols), "weights": list(full.weight), "words": words_out}
