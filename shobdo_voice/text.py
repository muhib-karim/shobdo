"""Bangla (Bengali) phonological front-end: Unicode Bangla text -> phoneme tokens + prosodic weight.

Unlike Sanskrit (where every written inherent 'a' is pronounced), Standard Colloquial Bengali
(চলিৎ বাংলা) exhibits rich morphophonological rules that a literal grapheme reader gets wrong:

1. Schwa deletion (অ-লোপ): word-final inherent অ is deleted except after consonant clusters,
   after হ, or in high-frequency lexicalized final-o words (ছোট, বড়, ভালো, কত, শত, প্রিয়, ...);
   word-medial inherent অ deletes in open 3+ syllable contexts (পাগলা, জানালা, আমড়া, কলকাতা).
2. Vowel harmony (স্বরসঙ্গতি): inherent অ (/ɔ/, token ``O``) raises to /o/ (token ``o``) before
   high vowels (ই/ঈ/উ/ঊ: অতি, নদী, মধু, কবি, ছবি), before ক্ষ/জ্ঞ (অক্ষর, লক্ষ্মী), after initial
   র-ফলা (প্রথম, প্রকাশ), in preserved final schwas (শব্দ, ছোট), and in closed nasal stems (মন, বন).
3. Front-low lowering (এ -> অ্যা): word-initial এ/ে lowers to /æ/ (token ``E``) in established
   open/low-vowel stems (এক, এখন, কেন, যেন, দেখা, খেলা, লেখা) unless raised by a following high vowel.
4. Conjunct & phala assimilation:
   - ক্ষ -> word-initial k+h, medial/final k+k+h (ক্ষমা vs শিক্ষা)
   - জ্ঞ -> word-initial g+E (nasalized), medial g+g (জ্ঞান vs বিজ্ঞান)
   - হ্ম -> m+m+h (ব্রাহ্মণ); হ্য -> j+j+h (সহ্য)
   - য-ফলা (্+য): initial C+্+য(+া) -> C+E (ব্যথা, ব্যাগ; raised to e before i/u as in ব্যক্তি);
     medial/final geminates the preceding consonant (সত্য, মাধ্যম, অবশ্য).
   - ব-ফলা (্+ব): initial silent (স্বাধীন, স্বপ্ন, দ্বার); medial geminates (বিশ্ব, তত্ত্ব),
     except after গ/ম/ব/উদ (দিগ্বিজয়, উদ্বেগ).
   - ম-ফলা (্+ম): initial silent + nasalizes vowel (স্মরণ, শ্মশান); medial preserves m after
     ক/গ/ঙ/ট/ণ/ন/ম/ল (জন্ম, বাল্মীকি), otherwise geminates + nasalizes (পদ্মা, আত্মা, লক্ষ্মী).
5. Phonemic contrasts English lacks:
   - Aspirated stops decomposed as plain stop + ``h`` (so tiny-voca aspirates at step 0).
   - Retroflex stops ``w`` (ট) and ``q`` (ড), plus Bengali's iconic retroflex flap ``R`` (ড়; ঢ় = R+h),
     contrasted sharply against dental ``t/d`` and alveolar tap ``r`` (বাড়ি vs বারি).
   - Phonemic nasalized vowels ``O~ o~ a~ i~ u~ e~ E~`` from চন্দ্রবিন্দু (ঁ) and ম-ফলা (কাঁটা vs কাটা).
6. Prosodic prominence (Hayes & Lahiri 1991): Bengali places primary lexical stress on the initial
   syllable of each prosodic word (weight=2); closed/heavy syllables receive secondary prominence (2),
   remaining open vowels receive light weight (1), consonants and boundaries 0.

Provides ``mode="phonological"`` (default) and ``mode="naive"`` (literal grapheme baseline for
controlled ablations), plus ``trace_text()`` for the interactive browser phonology inspector.

Adapted in interface conventions from tiny-voca (Muhammed Nazeem, Apache-2.0) and Alpa
(Ekansh Srivastva, Apache-2.0); all Bengali phonology rules are original to Shobdo.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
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
CONSONANTS = (
    "k", "g", "N",
    "c", "j",
    "w", "q", "R",
    "t", "d", "n",
    "p", "b", "m",
    "y", "r", "l",
    "S", "s", "h",
)
PHONES = VOWELS + CONSONANTS
# Append-only: changing order invalidates checkpoints.
SYMBOLS = SPECIALS + PUNCTUATION + PHONES
SYMBOL_TO_ID = {symbol: index for index, symbol in enumerate(SYMBOLS)}
PHONE_SET = frozenset(PHONES)
PHONE_IDS = frozenset(SYMBOL_TO_ID[p] for p in PHONES) | {SYMBOL_TO_ID[UNK]}
VOWEL_SET = frozenset(VOWELS)
NASAL_VOWEL_MAP = {v: v + "~" for v in ("O", "o", "a", "i", "u", "e", "E")}
VOICELESS = frozenset(("k", "c", "w", "t", "p", "S", "s"))
WEIGHT_NONE, WEIGHT_LIGHT, WEIGHT_HEAVY = 0, 1, 2

_HASANTA = "\u09cd"
_NUKTA = "\u09bc"
_CHANDRABINDU = "\u0981"
_ANUSVARA = "\u0982"
_VISARGA = "\u0983"
_KHANDA_TA = "\u09ce"
_ZWJ = "\u200d"
_ZWNJ = "\u200c"

_INDEPENDENT_VOWELS = {
    "অ": ("O",), "আ": ("a",), "ই": ("i",), "ঈ": ("i",),
    "উ": ("u",), "ঊ": ("u",), "ঋ": ("r", "i"),
    "এ": ("e",), "ঐ": ("oi",), "ও": ("o",), "ঔ": ("ou",),
}

_VOWEL_SIGNS = {
    "\u09be": ("a",),   # া
    "\u09bf": ("i",),   # ি
    "\u09c0": ("i",),   # ী
    "\u09c1": ("u",),   # ু
    "\u09c2": ("u",),   # ূ
    "\u09c3": ("r", "i"),  # ৃ
    "\u09c7": ("e",),   # ে
    "\u09c8": ("oi",),  # ৈ
    "\u09cb": ("o",),   # ো
    "\u09cc": ("ou",),  # ৌ
    "\u09d7": ("ou",),  # ৗ length mark fallback
}

# Consonant -> (base_phone, aspirated)
_CONSONANTS = {
    "ক": ("k", False), "খ": ("k", True), "গ": ("g", False), "ঘ": ("g", True), "ঙ": ("N", False),
    "চ": ("c", False), "ছ": ("c", True), "জ": ("j", False), "ঝ": ("j", True), "ঞ": ("n", False),
    "ট": ("w", False), "ঠ": ("w", True), "ড": ("q", False), "ঢ": ("q", True), "ণ": ("n", False),
    "ত": ("t", False), "থ": ("t", True), "দ": ("d", False), "ধ": ("d", True), "ন": ("n", False),
    "প": ("p", False), "ফ": ("p", True), "ব": ("b", False), "ভ": ("b", True), "ম": ("m", False),
    "য": ("j", False), "র": ("r", False), "ল": ("l", False),
    "শ": ("S", False), "ষ": ("S", False), "স": ("S", False), "হ": ("h", False),
    "\u09dc": ("R", False), "\u09dd": ("R", True), "\u09df": ("y", False),
}

# Decomposed nukta forms -> canonical single-codepoint Bengali letters
_NUKTA_COMPOSE = {
    "\u09a1\u09bc": "\u09dc",  # ড + ় -> ড়
    "\u09a2\u09bc": "\u09dd",  # ঢ + ় -> ঢ়
    "\u09af\u09bc": "\u09df",  # য + ় -> য়
}

# High-frequency Bengali words whose final inherent অ is pronounced as /o/ rather than deleted
_FINAL_O_WORDS = frozenset({
    "ছোট", "বড়", "ভাল", "কাল", "কোন", "মত", "কত", "যত", "তত", "শত",
    "গত", "নত", "হত", "মৃত", "হৃত", "কৃত", "ধৃত", "সত", "দৃঢ়", "গূঢ়",
    "প্রিয়", "শ্রেয়", "নব", "যুব", "শুভ", "তব", "মম", "পর", "দর",
    "হল", "গেল", "এল", "কর", "বল", "চল", "ধর", "পড়", "শোন", "দেখ",
    "জান", "মান", "আন", "রাখ", "থাক", "ভালো", "কালো", "কোনো", "মতো",
    "বার", "তের", "চৌদ্দ", "পনের", "ষোল", "সতের", "আঠার", "উনিশ",
    "দুটো", "তিনটে", "এত", "ওত", "যেন", "কেন", "হেন", "মেন", "নিজ",
})

# High-frequency words where monosyllabic inherent অ raises to /o/ (মন, বন, জন, ধন...)
_MONO_RAISE_O_WORDS = frozenset({
    "মন", "বন", "জন", "ধন", "ক্ষণ", "গুণ", "পুণ্য", "চোখ", "লোক", "রোগ",
    "শোক", "ভোগ", "যোগ", "বোধ", "ক্রোধ", "লোভ", "ক্ষোভ", "দোষ", "রোষ",
    "ঘোষ", "পোষ", "ভোর", "চোর", "জোর", "ডোর", "মোর", "তোর", "ঘোর",
    "ছোট", "বড়", "কোন", "হল", "মতো", "মত", "কত", "যত", "তত", "এত",
})

# High-frequency words where initial এ/ে lowers to /æ/ (E)
_LOWER_AE_PREFIXES = (
    "এক", "এখন", "এমন", "এত", "এলাকা", "একা", "একে", "একটা", "একটি", "একজন",
    "কেন", "যেন", "হেন", "দেখা", "দেখে", "খেলা", "খেলে", "লেখা", "লেখে",
    "বেলা", "মেলা", "ফেলা", "চেনা", "চেনে", "গেল", "গেলা", "ভেলা", "ঠেলা",
    "কেমন", "যেমন", "তেমন", "সেমন", "বেশি", "বেশ", "নেতা", "নেওয়া", "দেওয়া",
    "হেলা", "সেকেলে", "এবার", "এভাবে", "এখানে", "এখনো", "এখনই", "একদম",
)

# Consonants after which medial ম-ফলা keeps audible 'm' instead of geminating
_M_PHALA_KEEP_M = frozenset({"ক", "গ", "ঙ", "ট", "ণ", "ন", "ম", "ল"})
# Consonants after which medial ব-ফলা keeps audible 'b' instead of geminating
_B_PHALA_KEEP_B = frozenset({"গ", "ম", "ব"})
# Dental/alveolar consonants after which স stays /s/ instead of merging to /ʃ/
_S_DENTAL_FOLLOW = frozenset({"ত", "থ", "ন", "র", "ল"})

_MARKS_TO_TOKEN = {
    "।": DANDA, "|": DANDA, ".": DANDA, "॥": DOUBLE_DANDA,
    ",": ",", ";": ",", ":": ",", "…": ",", "–": ",", "—": ",", "-": ",",
    "?": "?", "!": "!",
}
_STRIP_QUOTES = str.maketrans("", "", "'\"`´‘’‚‛“”„‟«»‹›()[]{}")
_PIECE_RE = re.compile(r"(\s+|[" + re.escape("".join(_MARKS_TO_TOKEN)) + r"])")

# Bengali / ASCII digits -> Bengali spoken words (0-99 + place values)
_BN_DIGIT_TRANS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_BN_NUMS_0_99 = [
    "শূন্য", "এক", "দুই", "তিন", "চার", "পাঁচ", "ছয়", "সাত", "আট", "নয়",
    "দশ", "এগারো", "বারো", "তেরো", "চৌদ্দ", "পনেরো", "ষোলো", "সতেরো", "আঠারো", "উনিশ",
    "বিশ", "একুশ", "বাইশ", "তেইশ", "চব্বিশ", "পঁচিশ", "ছাব্বিশ", "সাতাশ", "আটাশ", "উনত্রিশ",
    "ত্রিশ", "একত্রিশ", "বত্রিশ", "তেত্রিশ", "চৌত্রিশ", "পঁয়ত্রিশ", "ছত্রিশ", "সাঁইত্রিশ", "আটত্রিশ", "উনচল্লিশ",
    "চল্লিশ", "একচল্লিশ", "বিয়াল্লিশ", "তেতাল্লিশ", "চুয়াল্লিশ", "পঁয়তাল্লিশ", "ছেচল্লিশ", "সাতচল্লিশ", "আটচল্লিশ", "উনপঞ্চাশ",
    "পঞ্চাশ", "একান্ন", "বায়ান্ন", "তিপ্পান্ন", "চুয়ান্ন", "পঞ্চান্ন", "ছাপ্পান্ন", "সাতান্ন", "আটান্ন", "উনষাট",
    "ষাট", "একষট্টি", "বাষট্টি", "তেষট্টি", "চৌষট্টি", "পঁয়ষট্টি", "ছেষট্টি", "সাতষট্টি", "আটষট্টি", "উনসত্তর",
    "সত্তর", "একাত্তর", "বাহাত্তর", "তিয়াত্তর", "চুয়াত্তর", "পঁচাত্তর", "ছিয়াত্তর", "সাতাত্তর", "আটাত্তর", "উনআশি",
    "আশি", "একাশি", "বিরাশি", "তিরাশি", "চুরাশি", "পঁচাশি", "ছিয়াশি", "সাতাশি", "আটাশি", "উননব্বই",
    "নব্বই", "একানব্বই", "বিরানব্বই", "তিরানব্বই", "চুরানব্বই", "পঁচানব্বই", "ছিয়ানব্বই", "সাতানব্বই", "আটানব্বই", "নিরানব্বই",
]


def number_to_bangla(n: int) -> str:
    """Convert non-negative integer to natural spoken Bengali words."""
    if n < 0:
        return "মাইনাস " + number_to_bangla(-n)
    if n < 100:
        return _BN_NUMS_0_99[n]
    parts = []
    for unit, name in ((10_000_000, "কোটি"), (100_000, "লক্ষ"), (1_000, "হাজার"), (100, "শো")):
        if n >= unit:
            q, n = divmod(n, unit)
            if unit == 100:
                parts.append(_BN_NUMS_0_99[q] + "শো" if q < 10 else number_to_bangla(q) + " " + name)
            else:
                parts.append(number_to_bangla(q) + " " + name)
    if n > 0:
        parts.append(_BN_NUMS_0_99[n])
    return " ".join(parts)


def expand_numbers(text: str) -> str:
    """Replace Bengali or ASCII numeral runs with spoken Bengali words."""
    def _repl(m: re.Match) -> str:
        raw = m.group(0).translate(_BN_DIGIT_TRANS)
        if len(raw) > 9:
            return " ".join(_BN_NUMS_0_99[int(d)] for d in raw)
        return number_to_bangla(int(raw))
    return re.sub(r"[০-৯0-9]+", _repl, text)


@dataclass(frozen=True)
class Phonemized:
    symbols: tuple[str, ...]
    ids: tuple[int, ...]
    weight: tuple[int, ...]
    unknown: tuple[str, ...]

    def __len__(self) -> int:
        return len(self.ids)


def frontend_identity() -> dict:
    return {"frontend": "shobdo-bn", "frontend_version": FRONTEND_VERSION, "symbols": list(SYMBOLS)}


def frontend_fingerprint() -> str:
    return hashlib.sha256(json.dumps(frontend_identity(), sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def normalize_bangla(text: str) -> str:
    """Canonicalize Bengali Unicode, compose nukta letters, expand digits, normalize punctuation."""
    text = unicodedata.normalize("NFC", text)
    for src, dst in _NUKTA_COMPOSE.items():
        text = text.replace(src, dst)
    # Collapse doubled dandas
    text = text.replace("।।", "॥").replace("||", "॥")
    # Remove invisible joiners EXCEPT র + ZWJ + ্ + য (র‍্য = ry-cluster, distinct from ref)
    text = text.replace("র" + _ZWJ + _HASANTA + "য", "\uE000")
    text = text.replace(_ZWJ, "").replace(_ZWNJ, "")
    text = text.replace("\uE000", "র" + _ZWJ + _HASANTA + "য")
    text = expand_numbers(text)
    text = text.translate(_STRIP_QUOTES)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _segment_aksharas(word: str) -> tuple[list[dict], list[str]]:
    """Parse one Bengali word into orthographic akshara units for rule application.

    Each unit is a dict:
      kind: 'V' (independent vowel) | 'C' (consonant cluster + vowel) | 'K' (khanda-ta)
            | 'M' (anusvara) | 'H' (visarga) | 'U' (unknown)
      consonants: list[str]
      vowel_sign: str | None   (None => inherent vowel unless hasanta_end=True)
      hasanta_end: bool
      nasal: bool              (had chandrabindu ঁ)
      ry_special: bool         (র‍্য)
      raw: str
    """
    units: list[dict] = []
    unknown: list[str] = []
    i, n = 0, len(word)
    while i < n:
        ch = word[i]
        # Special র‍্য sequence
        if word.startswith("র" + _ZWJ + _HASANTA + "য", i):
            start = i
            i += 4
            vowel_sign = None
            nasal = False
            if i < n and word[i] in _VOWEL_SIGNS:
                vowel_sign = word[i]
                i += 1
            if i < n and word[i] == _CHANDRABINDU:
                nasal = True
                i += 1
            units.append({
                "kind": "C", "consonants": ["র", "য"], "vowel_sign": vowel_sign,
                "hasanta_end": False, "nasal": nasal, "ry_special": True, "raw": word[start:i],
            })
            continue

        if ch in _INDEPENDENT_VOWELS:
            start = i
            i += 1
            nasal = False
            if i < n and word[i] == _CHANDRABINDU:
                nasal = True
                i += 1
            units.append({
                "kind": "V", "letter": ch, "consonants": [], "vowel_sign": None,
                "hasanta_end": False, "nasal": nasal, "ry_special": False, "raw": word[start:i],
            })
            continue

        if ch in _CONSONANTS:
            start = i
            cons = [ch]
            i += 1
            hasanta_end = False
            while i < n and word[i] == _HASANTA:
                if i + 1 < n and word[i + 1] in _CONSONANTS:
                    cons.append(word[i + 1])
                    i += 2
                else:
                    hasanta_end = True
                    i += 1
                    break
            vowel_sign = None
            if not hasanta_end and i < n and word[i] in _VOWEL_SIGNS:
                vowel_sign = word[i]
                i += 1
            nasal = False
            if i < n and word[i] == _CHANDRABINDU:
                nasal = True
                i += 1
            # Handle stray nukta
            if i < n and word[i] == _NUKTA:
                i += 1
            units.append({
                "kind": "C", "consonants": cons, "vowel_sign": vowel_sign,
                "hasanta_end": hasanta_end, "nasal": nasal, "ry_special": False, "raw": word[start:i],
            })
            continue

        if ch == _KHANDA_TA:
            units.append({"kind": "K", "consonants": [], "vowel_sign": None, "hasanta_end": True, "nasal": False, "ry_special": False, "raw": ch})
            i += 1
            continue
        if ch == _ANUSVARA:
            units.append({"kind": "M", "consonants": [], "vowel_sign": None, "hasanta_end": True, "nasal": False, "ry_special": False, "raw": ch})
            i += 1
            continue
        if ch == _VISARGA:
            units.append({"kind": "H", "consonants": [], "vowel_sign": None, "hasanta_end": True, "nasal": False, "ry_special": False, "raw": ch})
            i += 1
            continue
        if ch == _CHANDRABINDU:
            if units:
                units[-1]["nasal"] = True
            i += 1
            continue
        if ch in (_ZWJ, _ZWNJ, _NUKTA, "\u09f7", "\u09fa"):
            i += 1
            continue
        unknown.append(ch)
        units.append({"kind": "U", "consonants": [], "vowel_sign": None, "hasanta_end": False, "nasal": False, "ry_special": False, "raw": ch})
        i += 1
    return units, unknown


def _emit_cons(letter: str, next_letter: str | None = None, s_context: bool = True) -> list[str]:
    base, asp = _CONSONANTS[letter]
    if s_context and letter == "স" and next_letter in _S_DENTAL_FOLLOW:
        base = "s"
    return [base, "h"] if asp else [base]


def _nasalize_last_vowel(phones: list[str]) -> bool:
    for idx in range(len(phones) - 1, -1, -1):
        if phones[idx] in NASAL_VOWEL_MAP:
            phones[idx] = NASAL_VOWEL_MAP[phones[idx]]
            return True
    return False


def _unit_has_high_vowel(u: dict) -> bool:
    if u["kind"] == "V":
        return u["letter"] in ("ই", "ঈ", "উ", "ঊ", "ঋ")
    if u["kind"] == "C":
        return u["vowel_sign"] in ("\u09bf", "\u09c0", "\u09c1", "\u09c2", "\u09c3")
    return False


def _unit_has_ksha_or_gya(u: dict) -> bool:
    if u["kind"] != "C":
        return False
    c = u["consonants"]
    return c[:2] == ["ক", "ষ"] or c[:2] == ["জ", "ঞ"]


def word_to_phonemes(word: str, mode: str = "phonological", trace: list[dict] | None = None) -> tuple[list[str], list[int], list[str]]:
    """Convert one normalized Bengali word to ``(phones, weights, unknown)``.

    ``mode="phonological"`` applies full Bengali schwa deletion, vowel harmony, phala/conjunct
    assimilation, and Hayes-Lahiri prosodic prominence.
    ``mode="naive"`` is a literal grapheme baseline (no schwa deletion, no vowel harmony, no phala rules)
    used exclusively for controlled ablation comparisons.
    """
    for src, dst in _NUKTA_COMPOSE.items():
        word = word.replace(src, dst)
    units, unknown = _segment_aksharas(word)
    if not units:
        return [], [], unknown

    phones: list[str] = []
    # Track syllable boundaries for weight assignment: list of (vowel_phone_index, is_closed)
    vowel_positions: list[tuple[int, bool]] = []
    n_units = len(units)
    is_final_o_exc = word in _FINAL_O_WORDS or any(word == w.replace("\u09a1\u09bc", "\u09dc").replace("\u09a2\u09bc", "\u09dd").replace("\u09af\u09bc", "\u09df") for w in _FINAL_O_WORDS)
    is_mono_raise = word in _MONO_RAISE_O_WORDS or any(word == w.replace("\u09a1\u09bc", "\u09dc").replace("\u09a2\u09bc", "\u09dd").replace("\u09af\u09bc", "\u09df") for w in _MONO_RAISE_O_WORDS)
    is_lower_ae_word = any(word == p or (len(p) >= 3 and word.startswith(p)) for p in _LOWER_AE_PREFIXES)

    for idx, u in enumerate(units):
        kind = u["kind"]
        is_first = idx == 0
        is_last = idx == n_units - 1
        next_u = units[idx + 1] if idx + 1 < n_units else None
        prev_u = units[idx - 1] if idx > 0 else None

        if kind == "U":
            phones.append(UNK)
            continue
        if kind == "K":
            phones.append("t")
            if trace is not None:
                trace.append({"unit": u["raw"], "rule": "khanda_ta", "detail": "ৎ -> coda /t/ (no schwa)"})
            continue
        if kind == "M":
            phones.append("N")
            continue
        if kind == "H":
            if mode == "phonological" and next_u and next_u["kind"] == "C" and next_u["consonants"]:
                # Medial visarga geminates the following consonant (দুঃখ -> dukkho)
                base, _ = _CONSONANTS[next_u["consonants"][0]]
                phones.append(base)
                if trace is not None:
                    trace.append({"unit": u["raw"], "rule": "visarga_gemination", "detail": f"ঃ geminates following /{base}/"})
            else:
                phones.append("h")
            continue

        if kind == "V":
            v_seq = list(_INDEPENDENT_VOWELS[u["letter"]])
            if mode == "phonological":
                if u["letter"] == "অ":
                    # Raise অ -> o before high vowel or ক্ষ/জ্ঞ
                    if (next_u and (_unit_has_high_vowel(next_u) or _unit_has_ksha_or_gya(next_u))) or is_mono_raise:
                        v_seq = ["o"]
                        if trace is not None:
                            trace.append({"unit": u["raw"], "rule": "vowel_harmony", "detail": "অ -> /o/ before high vowel or ক্ষ/জ্ঞ"})
                elif u["letter"] == "এ":
                    if is_first and is_lower_ae_word and not (next_u and _unit_has_high_vowel(next_u)):
                        v_seq = ["E"]
                        if trace is not None:
                            trace.append({"unit": u["raw"], "rule": "ae_lowering", "detail": "এ -> /æ/ (open front lowering)"})
            if u["nasal"]:
                _nasalize_last_vowel(v_seq)
            for p in v_seq:
                phones.append(p)
                if p in VOWEL_SET:
                    closed = bool(next_u and next_u["kind"] in ("K", "M") or (next_u and next_u["kind"] == "C" and len(next_u["consonants"]) >= 2))
                    vowel_positions.append((len(phones) - 1, closed))
            continue

        # Consonant akshara (single or conjunct)
        cons = u["consonants"]
        vsign = u["vowel_sign"]
        hasanta_end = u["hasanta_end"]
        nasal = u["nasal"]
        geminated_prev_nasal = False
        force_ae = False
        emitted_cons: list[str] = []

        if mode == "naive":
            for ci, c in enumerate(cons):
                nxt = cons[ci + 1] if ci + 1 < len(cons) else None
                emitted_cons.extend(_emit_cons(c, nxt, s_context=False))
        else:
            # --- Phonological conjunct & phala rules ---
            if u["ry_special"]:
                emitted_cons = ["r", "y"]
                if vsign in (None, "\u09be"):
                    force_ae = True
                if trace is not None:
                    trace.append({"unit": u["raw"], "rule": "ry_cluster", "detail": "র‍্য -> /r y æ/"})
            elif cons == ["ক", "ষ"]:
                if is_first:
                    emitted_cons = ["k", "h"]
                    if trace is not None:
                        trace.append({"unit": u["raw"], "rule": "ksha_initial", "detail": "initial ক্ষ -> /kʰ/"})
                else:
                    emitted_cons = ["k", "k", "h"]
                    if trace is not None:
                        trace.append({"unit": u["raw"], "rule": "ksha_medial", "detail": "medial ক্ষ -> geminate /kkʰ/"})
            elif cons == ["ক", "ষ", "ম"]:
                # লক্ষ্মী -> lokkhi
                emitted_cons = ["k", "k", "h"]
                nasal = True
                if trace is not None:
                    trace.append({"unit": u["raw"], "rule": "kshma", "detail": "ক্ষ্ম -> /kkʰ/ + nasalization"})
            elif cons == ["জ", "ঞ"]:
                if is_first:
                    emitted_cons = ["g"]
                    if vsign == "\u09be":
                        force_ae = True
                    nasal = True
                    if trace is not None:
                        trace.append({"unit": u["raw"], "rule": "gya_initial", "detail": "initial জ্ঞ -> /gæ̃/"})
                else:
                    emitted_cons = ["g", "g"]
                    nasal = True
                    if trace is not None:
                        trace.append({"unit": u["raw"], "rule": "gya_medial", "detail": "medial জ্ঞ -> geminate /gg/ + nasalization"})
            elif cons == ["হ", "ম"]:
                emitted_cons = ["m", "m", "h"]
                if trace is not None:
                    trace.append({"unit": u["raw"], "rule": "hma", "detail": "হ্ম -> /mmʰ/"})
            elif cons == ["হ", "য"]:
                emitted_cons = ["j", "j", "h"]
                if trace is not None:
                    trace.append({"unit": u["raw"], "rule": "hya", "detail": "হ্য -> /dʒdʒʰ/"})
            elif cons == ["ষ", "ণ"]:
                emitted_cons = ["S", "n"]
            elif len(cons) == 2 and cons[1] == "য":
                # য-ফলা
                c0 = cons[0]
                if is_first:
                    emitted_cons = _emit_cons(c0)
                    if vsign in (None, "\u09be"):
                        # ব্যক্তি (followed by high vowel) raises to e; ব্যথা/ব্যাগ -> E (/æ/)
                        if next_u and _unit_has_high_vowel(next_u):
                            vsign = "\u09c7"
                            if trace is not None:
                                trace.append({"unit": u["raw"], "rule": "jophola_initial_raised", "detail": f"initial {c0}্য before high vowel -> /e/"})
                        else:
                            force_ae = True
                            if trace is not None:
                                trace.append({"unit": u["raw"], "rule": "jophola_initial_ae", "detail": f"initial {c0}্য -> /æ/"})
                else:
                    # Medial/final য-ফলা geminates the base consonant
                    base, asp = _CONSONANTS[c0]
                    emitted_cons = [base, base, "h"] if asp else [base, base]
                    if trace is not None:
                        trace.append({"unit": u["raw"], "rule": "jophola_geminate", "detail": f"medial {c0}্য -> geminate /{base}{base}/"})
            elif len(cons) == 2 and cons[1] == "ব":
                # ব-ফলা
                c0 = cons[0]
                if is_first:
                    emitted_cons = _emit_cons(c0)
                    if trace is not None:
                        trace.append({"unit": u["raw"], "rule": "bophola_initial", "detail": f"initial {c0}্ব -> silent ব"})
                elif c0 in _B_PHALA_KEEP_B or (c0 == "দ" and word.startswith("উদ")):
                    emitted_cons = _emit_cons(c0) + ["b"]
                else:
                    base, asp = _CONSONANTS[c0]
                    emitted_cons = [base, base, "h"] if asp else [base, base]
                    if trace is not None:
                        trace.append({"unit": u["raw"], "rule": "bophola_geminate", "detail": f"medial {c0}্ব -> geminate /{base}{base}/"})
            elif len(cons) == 2 and cons[1] == "ম":
                # ম-ফলা
                c0 = cons[0]
                if is_first:
                    emitted_cons = _emit_cons(c0)
                    nasal = True
                    if trace is not None:
                        trace.append({"unit": u["raw"], "rule": "mophola_initial", "detail": f"initial {c0}্ম -> silent ম + nasalization"})
                elif c0 in _M_PHALA_KEEP_M:
                    emitted_cons = _emit_cons(c0) + ["m"]
                else:
                    base, asp = _CONSONANTS[c0]
                    emitted_cons = [base, base, "h"] if asp else [base, base]
                    nasal = True
                    geminated_prev_nasal = True
                    if trace is not None:
                        trace.append({"unit": u["raw"], "rule": "mophola_geminate", "detail": f"medial {c0}্ম -> geminate /{base}{base}/ + nasalization"})
            else:
                for ci, c in enumerate(cons):
                    nxt = cons[ci + 1] if ci + 1 < len(cons) else None
                    # Ref (র্ + C) keeps r before C
                    emitted_cons.extend(_emit_cons(c, nxt, s_context=True))

        phones.extend(emitted_cons)

        # --- Determine vowel realization (explicit sign vs inherent schwa) ---
        v_seq: list[str] = []
        if hasanta_end:
            v_seq = []
        elif force_ae:
            v_seq = ["E"]
        elif vsign is not None:
            v_seq = list(_VOWEL_SIGNS[vsign])
            if mode == "phonological" and vsign == "\u09c7":
                # Initial ে lowering to /æ/ on open stems
                if is_first and is_lower_ae_word and not (next_u and _unit_has_high_vowel(next_u)):
                    v_seq = ["E"]
                    if trace is not None:
                        trace.append({"unit": u["raw"], "rule": "ae_lowering", "detail": "ে -> /æ/ (front-low stem)"})
        else:
            # Inherent vowel অ: decide deletion vs /ɔ/ (O) vs /o/ (o)
            if mode == "naive":
                v_seq = ["O"]
            else:
                drop_schwa = False
                raise_o = False

                if is_last and not is_first:
                    # Word-final inherent schwa: keep after conjunct, after visarga gemination, after হ, or lexical exceptions; else DELETE
                    if len(cons) >= 2 or (prev_u and prev_u["kind"] == "H"):
                        drop_schwa = False
                        raise_o = True
                        if trace is not None:
                            trace.append({"unit": u["raw"], "rule": "final_schwa_kept_conjunct", "detail": "kept final /o/ after consonant cluster or visarga"})
                    elif cons == ["হ"]:
                        drop_schwa = False
                        raise_o = True
                    elif is_final_o_exc:
                        drop_schwa = False
                        raise_o = True
                        if trace is not None:
                            trace.append({"unit": u["raw"], "rule": "final_schwa_lexical", "detail": f"kept final /o/ in lexicalized '{word}'"})
                    elif cons == ["\u09df"] and prev_u and prev_u["kind"] == "C" and prev_u["vowel_sign"] is None:
                        # নয় / হয় / ভয় / জয় -> glide coda, drop schwa
                        drop_schwa = True
                        if trace is not None:
                            trace.append({"unit": u["raw"], "rule": "schwa_deletion_final", "detail": "dropped word-final schwa after য়"})
                    else:
                        drop_schwa = True
                        if trace is not None:
                            trace.append({"unit": u["raw"], "rule": "schwa_deletion_final", "detail": f"অ-লোপ: dropped word-final schwa on {u['raw']}"})
                elif not is_first and not is_last:
                    # Medial inherent schwa deletion in 3+ syllable open CV contexts:
                    # e.g., পা-গ-লা -> পাগলা (pagla), জা-না-লা -> janla, আম-ড়া -> amRa, কল-কা-তা -> kolkata
                    prev_has_vowel = prev_u is not None and not prev_u["hasanta_end"]
                    next_has_explicit_vowel = next_u is not None and next_u["kind"] == "C" and (next_u["vowel_sign"] is not None or not is_last)
                    if (
                        len(cons) == 1
                        and prev_has_vowel
                        and next_u is not None
                        and next_u["kind"] == "C"
                        and len(next_u["consonants"]) == 1
                        and next_u["vowel_sign"] in ("\u09be", "\u09bf", "\u09c0", "\u09c1", "\u09c2", "\u09c7", "\u09cb")
                        and n_units >= 3
                        and idx == 1
                        and prev_u["kind"] in ("V", "C")
                        and (prev_u["kind"] == "V" or prev_u["vowel_sign"] is not None or (n_units >= 4))
                    ):
                        drop_schwa = True
                        if trace is not None:
                            trace.append({"unit": u["raw"], "rule": "schwa_deletion_medial", "detail": f"অ-লোপ: dropped medial schwa in {u['raw']}"})

                if not drop_schwa:
                    # Vowel harmony (স্বরসঙ্গতি): অ -> /o/ before high vowel, ক্ষ/জ্ঞ, initial র-ফলা, or raised monosyllables
                    if next_u and (_unit_has_high_vowel(next_u) or _unit_has_ksha_or_gya(next_u)):
                        raise_o = True
                        if trace is not None:
                            trace.append({"unit": u["raw"], "rule": "vowel_harmony", "detail": f"স্বরসঙ্গতি: {u['raw']} অ -> /o/ before high vowel/ক্ষ/জ্ঞ"})
                    elif is_first and len(cons) >= 2 and cons[1] == "র":
                        raise_o = True
                        if trace is not None:
                            trace.append({"unit": u["raw"], "rule": "rphola_raise_o", "detail": f"initial র-ফলা raises {u['raw']} অ -> /o/"})
                    elif is_first and is_mono_raise:
                        raise_o = True
                        if trace is not None:
                            trace.append({"unit": u["raw"], "rule": "lexical_raise_o", "detail": f"raised অ -> /o/ in '{word}'"})
                    elif not is_first and is_last:
                        raise_o = True
                    v_seq = ["o"] if raise_o else ["O"]

        if nasal and v_seq:
            _nasalize_last_vowel(v_seq)
        elif (nasal or geminated_prev_nasal) and not v_seq:
            _nasalize_last_vowel(phones)

        for p in v_seq:
            phones.append(p)
            if p in VOWEL_SET:
                closed = bool(
                    (next_u and next_u["kind"] in ("K", "M"))
                    or (next_u and next_u["kind"] == "C" and len(next_u["consonants"]) >= 2)
                )
                vowel_positions.append((len(phones) - 1, closed))

    # --- Assign prosodic weights (Hayes & Lahiri 1991: word-initial prominence + closed-syllable weight) ---
    weights = [WEIGHT_NONE] * len(phones)
    for syl_i, (v_idx, is_closed) in enumerate(vowel_positions):
        # Also mark closed if followed by 2+ consonants before the next vowel or word-final consonant coda
        next_v_idx = vowel_positions[syl_i + 1][0] if syl_i + 1 < len(vowel_positions) else len(phones)
        coda_cons = sum(1 for k in range(v_idx + 1, next_v_idx) if phones[k] in CONSONANTS and phones[k] != "h")
        heavy = is_closed or (syl_i == 0) or (coda_cons >= 2) or (syl_i == len(vowel_positions) - 1 and coda_cons >= 1)
        weights[v_idx] = WEIGHT_HEAVY if heavy else WEIGHT_LIGHT

    return phones, weights, unknown


def phonemize(text: str, mode: str = "phonological") -> Phonemized:
    """Convert Bangla text into model token IDs, prosodic weights, and unknown characters."""
    cleaned = normalize_bangla(text)
    if not cleaned:
        raise ValueError("nothing to pronounce")
    symbols: list[str] = [BOS]
    weights: list[int] = [WEIGHT_NONE]
    unknown: list[str] = []

    for piece in _PIECE_RE.split(cleaned):
        if not piece:
            continue
        if piece.isspace():
            if symbols[-1] not in (BOS, SP, *PUNCTUATION):
                symbols.append(SP)
                weights.append(WEIGHT_NONE)
        elif piece in _MARKS_TO_TOKEN:
            tok = _MARKS_TO_TOKEN[piece]
            if symbols[-1] == SP:
                symbols.pop()
                weights.pop()
            if symbols[-1] != tok and symbols[-1] != BOS:
                symbols.append(tok)
                weights.append(WEIGHT_NONE)
        else:
            w_phones, w_weights, w_unk = word_to_phonemes(piece, mode=mode)
            unknown.extend(w_unk)
            if w_phones:
                symbols.extend(w_phones)
                weights.extend(w_weights)

    if symbols[-1] == SP:
        symbols.pop()
        weights.pop()
    symbols.append(EOS)
    weights.append(WEIGHT_NONE)

    if not any(s in PHONE_SET for s in symbols):
        raise ValueError("nothing to pronounce")

    ids = tuple(SYMBOL_TO_ID.get(s, SYMBOL_TO_ID[UNK]) for s in symbols)
    return Phonemized(tuple(symbols), ids, tuple(weights), tuple(unknown))


def trace_text(text: str) -> dict:
    """Return word-by-word phonological derivation comparing naive vs phonological reading."""
    cleaned = normalize_bangla(text)
    words_out = []
    for piece in _PIECE_RE.split(cleaned):
        if not piece or piece.isspace() or piece in _MARKS_TO_TOKEN:
            continue
        events: list[dict] = []
        p_phones, p_weights, p_unk = word_to_phonemes(piece, mode="phonological", trace=events)
        n_phones, _, _ = word_to_phonemes(piece, mode="naive")
        words_out.append({
            "word": piece,
            "naive": n_phones,
            "phonological": p_phones,
            "weights": p_weights,
            "changed": p_phones != n_phones,
            "rules": events,
            "unknown": p_unk,
        })
    full = phonemize(cleaned, mode="phonological")
    return {
        "normalized": cleaned,
        "symbols": list(full.symbols),
        "weights": list(full.weight),
        "words": words_out,
    }
