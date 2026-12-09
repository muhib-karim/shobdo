"""Bangla Linguistic Error Anatomy & Phonological Diagnostics Engine (pure Python stdlib).

Decomposes real committed Shobdo telemetry errors across Bengali orthographic and
phonological structures with zero external dependencies and zero fabricated metrics.

Core capabilities:
  - Canonical Bengali Unicode NFC + composed-nukta normalization
    (``U+09A1 U+09BC -> U+09DC``, ``U+09A2 U+09BC -> U+09DD``, ``U+09AF U+09BC -> U+09DF``)
  - Bengali orthographic akshara / grapheme-cluster segmentation
  - Exact minimal-edit Levenshtein alignment with linguistically informed tie-breaking
    (``align_bangla_sequences``) guaranteeing exact edit-distance parity with standard CER
  - Complete 9-class Bengali linguistic error taxonomy partitioning every SUB/DEL/INS:
      1. ``virama_conjunct``      -- Hasanta (U+09CD), khanda-ta (U+09CE), conjunct clusters
      2. ``matra_vowel_sign``     -- Dependent vowel signs (U+09BE..U+09CC, U+09D7)
      3. ``nukta_flap_retroflex`` -- Nukta flaps/glides and retroflex-vs-dental stops
      4. ``nasal_chandrabindu``   -- Chandrabindu, anusvara, and nasal consonants
      5. ``sibilant_merger``      -- Bengali three-way sibilant merger and affricate confusions
      6. ``aspiration_voicing``   -- Stop/affricate aspiration and voicing contrasts
      7. ``latin_codeswitch``     -- ASCII Latin letters and mixed-script digit boundaries
      8. ``whitespace_punct``     -- Word segmentation, danda, comma, and hyphenation
      9. ``other_grapheme``       -- Independent vowels, remaining Bengali letters/digits
  - Per-split, per-modality, and aggregate error attribution, conjunct vs non-conjunct
    accuracy gaps, top-K character confusion pairs with real word-level citations,
    Voice phonological contrast diagnostics, Sense 5-dialect difficulty analysis,
    and Read OCR / Ear decoder ablations strictly from committed telemetry.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable, Sequence
import unicodedata

# ---------------------------------------------------------------------------
# Bengali Script Constants & 9-Class Linguistic Taxonomy
# ---------------------------------------------------------------------------

HASANTA = "\u09cd"
NUKTA = "\u09bc"
KHANDA_TA = "\u09ce"
CHANDRABINDU = "\u0981"
ANUSVARA = "\u0982"
VISARGA = "\u0983"
ZW_CHARS: frozenset[str] = frozenset({"\u200c", "\u200d"})

_NUKTA_COMPOSE: tuple[tuple[str, str], ...] = (
    ("\u09a1\u09bc", "\u09dc"),  # ড + ় -> ড়
    ("\u09a2\u09bc", "\u09dd"),  # ঢ + ় -> ঢ়
    ("\u09af\u09bc", "\u09df"),  # য + ় -> য়
)

MATRA_VOWEL_SIGNS: frozenset[str] = frozenset(
    "\u09be\u09bf\u09c0\u09c1\u09c2\u09c3\u09c4\u09c7\u09c8\u09cb\u09cc\u09d7"
)
INDEPENDENT_VOWELS: frozenset[str] = frozenset("অআইঈউঊঋঌএঐওঔ")
BENGALI_CONSONANTS: frozenset[str] = frozenset(
    "কখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহ\u09dc\u09dd\u09df\u09ce"
)
BENGALI_DIGITS: frozenset[str] = frozenset("০১২৩৪৫৬৭৮৯")
NUKTA_FLAP_CHARS: frozenset[str] = frozenset({"\u09dc", "\u09dd", "\u09df", NUKTA})
RETROFLEX_STOPS: frozenset[str] = frozenset({"ট", "ঠ", "ড", "ঢ"})
DENTAL_STOPS: frozenset[str] = frozenset({"ত", "থ", "দ", "ধ"})
SIBILANTS: frozenset[str] = frozenset({"শ", "ষ", "স"})
NASAL_CHARS: frozenset[str] = frozenset({CHANDRABINDU, ANUSVARA, "ঙ", "ঞ", "ণ", "ন", "ম"})
COMBINING_SIGNS: frozenset[str] = MATRA_VOWEL_SIGNS | frozenset({HASANTA, NUKTA, CHANDRABINDU, ANUSVARA, VISARGA})

STOP_SERIES: tuple[frozenset[str], ...] = (
    frozenset({"ক", "খ", "গ", "ঘ"}),
    frozenset({"চ", "ছ", "জ", "ঝ"}),
    frozenset({"ট", "ঠ", "ড", "ঢ"}),
    frozenset({"ত", "থ", "দ", "ধ"}),
    frozenset({"প", "ফ", "ব", "ভ"}),
)
ALL_STOPS: frozenset[str] = frozenset().union(*STOP_SERIES)
ASPIRATED_STOPS: frozenset[str] = frozenset({"খ", "ঘ", "ছ", "ঝ", "ঠ", "ঢ", "থ", "ধ", "ফ", "ভ"})
VOICED_STOPS: frozenset[str] = frozenset({"গ", "ঘ", "জ", "ঝ", "ড", "ঢ", "দ", "ধ", "ব", "ভ"})

_PUNCT_CHARS: frozenset[str] = frozenset(
    "।॥.,!?;:'\"()-–/\\|@%…‘’“”[]{}*+~`^=_<>#&$"
)

LINGUISTIC_CLASSES: tuple[str, ...] = (
    "virama_conjunct",
    "matra_vowel_sign",
    "nukta_flap_retroflex",
    "nasal_chandrabindu",
    "sibilant_merger",
    "aspiration_voicing",
    "latin_codeswitch",
    "whitespace_punct",
    "other_grapheme",
)

CLASS_METADATA: dict[str, dict[str, str]] = {
    "virama_conjunct": {
        "label": "Conjuncts / Hasanta",
        "short_label": "Conjuncts",
        "bangla_tag": "যুক্তাক্ষর / ◌্",
        "description": "Hasanta (U+09CD), khanda-ta (U+09CE), ZWNJ/ZWJ, and consonant cluster breaks/epenthesis",
    },
    "matra_vowel_sign": {
        "label": "Matra Vowel Signs",
        "short_label": "Matras",
        "bangla_tag": "কার (◌া-◌ৌ)",
        "description": "Dependent vowel signs (U+09BE..U+09CC), including left-rendered i/e/oi-kars and i/ii length",
    },
    "nukta_flap_retroflex": {
        "label": "Nukta / Flap / Retroflex",
        "short_label": "Nukta/Retroflex",
        "bangla_tag": "ড় ঢ় য় র / ট-ত",
        "description": "Retroflex flaps (ড়/ঢ়), glide য়, alveolar র, and retroflex-vs-dental stop place swaps",
    },
    "nasal_chandrabindu": {
        "label": "Nasals / Chandrabindu",
        "short_label": "Nasals",
        "bangla_tag": "◌ঁ ◌ং ঙ ঞ ণ ন ম",
        "description": "Vowel nasalization (chandrabindu), anusvara, dental-retroflex nasal merger, and n/l swaps",
    },
    "sibilant_merger": {
        "label": "Sibilant Merger",
        "short_label": "Sibilants",
        "bangla_tag": "শ ষ স",
        "description": "Bengali three-way sibilant merger (/sh/ for শ/ষ/স) and sibilant-affricate confusions",
    },
    "aspiration_voicing": {
        "label": "Aspiration / Voicing",
        "short_label": "Asp/Voicing",
        "bangla_tag": "ক/খ, গ/ঘ, দ/ধ",
        "description": "Laryngeal stop/affricate aspiration and voicing contrasts at matched place of articulation",
    },
    "latin_codeswitch": {
        "label": "Latin Code-Switch",
        "short_label": "Code-Switch",
        "bangla_tag": "ASCII / Banglish",
        "description": "ASCII Latin token corruptions, script leakage, and ASCII-vs-Bengali numeral swaps",
    },
    "whitespace_punct": {
        "label": "Whitespace / Punct",
        "short_label": "Space/Punct",
        "bangla_tag": "শব্দসীমা / । ,",
        "description": "Word segmentation splits/merges, danda (।), comma, ellipsis, and hyphenation drift",
    },
    "other_grapheme": {
        "label": "Other Graphemes",
        "short_label": "Other",
        "bangla_tag": "স্বরবর্ণ / অন্যান্য",
        "description": "Independent vowels, non-contrastive Bengali consonant swaps (e.g. জ/য), and digits",
    },
}

VOICE_CONTRAST_ORDER: tuple[str, ...] = (
    "retroflex_flap",
    "retroflex_d",
    "retroflex_t",
    "alveolar_r",
    "dental_t",
    "dental_d",
)

VOICE_CONTRAST_META: dict[str, dict[str, str]] = {
    "retroflex_flap": {"label": "Retroflex Flap", "glyph": "ড়", "ipa": "/ɽ/"},
    "retroflex_d": {"label": "Retroflex Voiced", "glyph": "ড", "ipa": "/ɖ/"},
    "retroflex_t": {"label": "Retroflex Voiceless", "glyph": "ট", "ipa": "/ʈ/"},
    "alveolar_r": {"label": "Alveolar Tap/Trill", "glyph": "র", "ipa": "/r/"},
    "dental_t": {"label": "Dental Voiceless", "glyph": "ত", "ipa": "/t̪/"},
    "dental_d": {"label": "Dental Voiced", "glyph": "দ", "ipa": "/d̪/"},
}

VASHANTOR_REGIONS: tuple[str, ...] = (
    "Chittagong",
    "Noakhali",
    "Sylhet",
    "Barishal",
    "Mymensingh",
)

TELEMETRY_INPUT_REL_PATHS: tuple[str, ...] = (
    "results/telemetry/ear_v1.json",
    "results/telemetry/live_showcase_v1.json",
    "results/telemetry/read_v1.json",
    "results/telemetry/sense_v2.json",
    "results/telemetry/voice_v2.json",
    "results/telemetry/voice_v2_reeval.json",
)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EditOp:
    """Single aligned operation between reference and hypothesis sequences."""

    op: str  # "EQ", "SUB", "DEL", "INS"
    ref_token: str
    hyp_token: str
    ref_idx: int
    hyp_idx: int
    error_class: str | None = None
    in_conjunct: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "op": self.op,
            "ref_token": self.ref_token,
            "hyp_token": self.hyp_token,
            "ref_idx": self.ref_idx,
            "hyp_idx": self.hyp_idx,
            "error_class": self.error_class,
            "in_conjunct": self.in_conjunct,
        }


@dataclass(frozen=True)
class AlignmentResult:
    """Exact minimal-edit alignment and linguistic decomposition for a (ref, hyp) pair."""

    ref_norm: str
    hyp_norm: str
    unit: str
    distance: int
    ref_len: int
    hyp_len: int
    cer_pct: float
    ops: tuple[EditOp, ...]
    class_counts: dict[str, int]
    substitutions: int
    deletions: int
    insertions: int
    matches: int
    conjunct_ref_chars: int
    conjunct_correct: int
    non_conjunct_ref_chars: int
    non_conjunct_correct: int


# ---------------------------------------------------------------------------
# Text Normalization & Bengali Grapheme Segmentation
# ---------------------------------------------------------------------------


def normalize_bangla_text(text: str, *, collapse_whitespace: bool = True) -> str:
    """Apply canonical Bengali NFC + composed-nukta normalization.

    Unicode NFC leaves ``ড+়``, ``ঢ+়``, and ``য+়`` decomposed because
    ``U+09DC/U+09DD/U+09DF`` sit in Unicode's Composition Exclusion Table.
    Following all four Shobdo frontends, we explicitly compose those three
    nukta codepoints so NFD-vs-NFC representation differences never register
    as spurious model errors.
    """
    if not text:
        return ""
    out = unicodedata.normalize("NFC", str(text))
    if NUKTA in out:
        for decomposed, composed in _NUKTA_COMPOSE:
            out = out.replace(decomposed, composed)
    if collapse_whitespace:
        out = re.sub(r"\s+", " ", out).strip()
    return out


def parse_dialect_output(text: str) -> tuple[str | None, str, str]:
    """Parse ``[Region] Standard Bangla | English gloss`` Sense dialect strings."""
    raw = str(text or "").strip()
    region: str | None = None
    m = re.match(r"^\[([^\]]+)\]\s*(.*)$", raw)
    if m:
        region = m.group(1).strip()
        rest = m.group(2).strip()
    else:
        rest = raw
    if " | " in rest:
        bn_part, en_part = rest.split(" | ", 1)
        return region, bn_part.strip(), en_part.strip()
    return region, rest, ""


def is_bengali_char(ch: str) -> bool:
    return bool(ch) and "\u0980" <= ch <= "\u09ff"


def is_latin_char(ch: str) -> bool:
    return bool(ch) and (("A" <= ch <= "Z") or ("a" <= ch <= "z"))


def is_ascii_digit(ch: str) -> bool:
    return bool(ch) and ("0" <= ch <= "9")


def is_ws_or_punct(ch: str) -> bool:
    if not ch:
        return False
    if ch.isspace():
        return True
    if ch in _PUNCT_CHARS or ch == "\u2014":
        return True
    return unicodedata.category(ch).startswith(("P", "Z"))


def display_bangla_token(token: str) -> str:
    """Format a character/grapheme cleanly for tables & SVG (adds dotted circle to bare marks)."""
    if not token:
        return "<eps>"
    if token == " ":
        return "<sp>"
    if len(token) == 1 and token in COMBINING_SIGNS:
        return "\u25cc" + token
    if token in ZW_CHARS:
        return "<ZWNJ>" if token == "\u200c" else "<ZWJ>"
    return token


def segment_bangla_graphemes(text: str, *, normalize: bool = True) -> list[str]:
    """Segment Bengali text into orthographic akshara / grapheme clusters.

    A Bengali akshara groups consonant chains joined by hasanta (``U+09CD``),
    optional ZWNJ/ZWJ, and trailing dependent vowel signs (matras) or nasal/visarga signs.
    """
    s = normalize_bangla_text(text) if normalize else str(text)
    if not s:
        return []
    clusters: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch in BENGALI_CONSONANTS:
            buf = [ch]
            i += 1
            # Consume optional nukta (if any non-canonical nukta survived)
            if i < n and s[i] == NUKTA:
                buf.append(s[i])
                i += 1
            # Consume conjunct chain: (HASANTA [ZW_CHAR] | ZWJ HASANTA) CONSONANT
            while i < n:
                if s[i] == HASANTA:
                    buf.append(s[i])
                    i += 1
                    if i < n and s[i] in ZW_CHARS:
                        buf.append(s[i])
                        i += 1
                elif s[i] == "\u200d" and i + 1 < n and s[i + 1] == HASANTA:
                    # Canonical Bengali Ya-phala (e.g. র + ZWJ + ্ + য) places ZWJ before hasanta
                    buf.append(s[i])
                    buf.append(s[i + 1])
                    i += 2
                else:
                    break
                if i < n and s[i] in BENGALI_CONSONANTS:
                    buf.append(s[i])
                    i += 1
                    if i < n and s[i] == NUKTA:
                        buf.append(s[i])
                        i += 1
                else:
                    break
            # Consume trailing ZWNJ/ZWJ and dependent vowel/nasal/visarga signs
            while i < n and (s[i] in MATRA_VOWEL_SIGNS or s[i] in {CHANDRABINDU, ANUSVARA, VISARGA} or s[i] in ZW_CHARS):
                buf.append(s[i])
                i += 1
            clusters.append("".join(buf))
        elif ch in INDEPENDENT_VOWELS:
            buf = [ch]
            i += 1
            while i < n and s[i] in {CHANDRABINDU, ANUSVARA, VISARGA}:
                buf.append(s[i])
                i += 1
            clusters.append("".join(buf))
        else:
            clusters.append(ch)
            i += 1
    return clusters


def is_conjunct_position(seq: Sequence[str], idx: int) -> bool:
    """Return True if character position ``idx`` participates in a Bengali conjunct cluster."""
    if idx < 0 or idx >= len(seq):
        return False
    c = seq[idx]
    if c == HASANTA or c in ZW_CHARS or c == KHANDA_TA:
        return True
    if c in BENGALI_CONSONANTS:
        if idx > 0 and seq[idx - 1] == HASANTA:
            return True
        if idx + 1 < len(seq) and seq[idx + 1] == HASANTA:
            return True
        if idx + 2 < len(seq) and seq[idx + 1] == "\u200d" and seq[idx + 2] == HASANTA:
            return True
    return False


# ---------------------------------------------------------------------------
# Linguistic Feature Classifier
# ---------------------------------------------------------------------------


def _same_stop_series(a: str, b: str) -> bool:
    for series in STOP_SERIES:
        if a in series and b in series:
            return True
    return False


def _token_coarse_category(ch: str) -> str:
    if not ch:
        return "EMPTY"
    if len(ch) > 1:
        if HASANTA in ch:
            return "CONJUNCT"
        return _token_coarse_category(ch[0])
    if ch.isspace():
        return "WS"
    if is_ws_or_punct(ch):
        return "PUNCT"
    if ch == HASANTA or ch in ZW_CHARS:
        return "VIRAMA"
    if ch in MATRA_VOWEL_SIGNS:
        return "MATRA"
    if ch in INDEPENDENT_VOWELS:
        return "VOWEL"
    if ch in BENGALI_CONSONANTS:
        return "CONS"
    if ch in {CHANDRABINDU, ANUSVARA, VISARGA}:
        return "SIGN"
    if is_latin_char(ch):
        return "LATIN"
    if is_ascii_digit(ch) or ch in BENGALI_DIGITS:
        return "DIGIT"
    return "OTHER"


def _sub_tie_cost(a: str, b: str) -> int:
    """Secondary tie-break penalty used ONLY when integer Levenshtein distance is tied."""
    ca, cb = _token_coarse_category(a), _token_coarse_category(b)
    if ca == cb:
        if (a in SIBILANTS and b in SIBILANTS) or (a in NASAL_CHARS and b in NASAL_CHARS):
            return 0
        if (a in RETROFLEX_STOPS and b in DENTAL_STOPS) or (a in DENTAL_STOPS and b in RETROFLEX_STOPS):
            return 0
        if _same_stop_series(a, b):
            return 0
        if (a in NUKTA_FLAP_CHARS or b in NUKTA_FLAP_CHARS) and (
            a in BENGALI_CONSONANTS and b in BENGALI_CONSONANTS
        ):
            return 0
        return 1
    if {ca, cb} == {"WS", "PUNCT"}:
        return 2
    if {ca, cb} == {"MATRA", "VOWEL"}:
        return 2
    if "WS" in (ca, cb):
        return 8
    if "PUNCT" in (ca, cb):
        return 7
    if "VIRAMA" in (ca, cb):
        return 6
    if "MATRA" in (ca, cb):
        return 5
    return 4


def classify_bangla_edit(
    op: str,
    ref_tok: str,
    hyp_tok: str,
    *,
    ref_seq: Sequence[str] = (),
    hyp_seq: Sequence[str] = (),
    ref_idx: int = -1,
    hyp_idx: int = -1,
) -> str:
    """Classify a single non-EQ edit (SUB, DEL, or INS) into one of 9 Bengali linguistic classes."""
    if op == "EQ":
        raise ValueError("classify_bangla_edit expects a non-EQ edit operation")

    # Grapheme-cluster token fallback: decompose multi-character akshara tokens cleanly
    if len(ref_tok) > 1 or len(hyp_tok) > 1:
        if any(is_latin_char(c) for c in ref_tok + hyp_tok):
            return "latin_codeswitch"
        if HASANTA in ref_tok or HASANTA in hyp_tok or KHANDA_TA in ref_tok or KHANDA_TA in hyp_tok:
            return "virama_conjunct"
        if ref_tok and hyp_tok and ref_tok[0] == hyp_tok[0]:
            # Same base consonant, differing diacritics/matras/nasals
            diff_chars = set(ref_tok[1:]) ^ set(hyp_tok[1:])
            if diff_chars & MATRA_VOWEL_SIGNS:
                return "matra_vowel_sign"
            if diff_chars & NASAL_CHARS:
                return "nasal_chandrabindu"
        base_r = ref_tok[0] if ref_tok else ""
        base_h = hyp_tok[0] if hyp_tok else ""
        return classify_bangla_edit(op, base_r, base_h)

    rc, hc = ref_tok, hyp_tok

    # 1. Latin / Banglish code-switching & mixed-script digits
    if is_latin_char(rc) or is_latin_char(hc):
        return "latin_codeswitch"
    if (is_ascii_digit(rc) and hc in BENGALI_DIGITS) or (is_ascii_digit(hc) and rc in BENGALI_DIGITS):
        return "latin_codeswitch"
    if (op == "DEL" and is_ascii_digit(rc)) or (op == "INS" and is_ascii_digit(hc)):
        return "latin_codeswitch"

    # 2. Pure whitespace / punctuation edits
    if (op == "DEL" and is_ws_or_punct(rc)) or (op == "INS" and is_ws_or_punct(hc)):
        return "whitespace_punct"
    if op == "SUB" and is_ws_or_punct(rc) and is_ws_or_punct(hc):
        return "whitespace_punct"

    # 3. Direct virama / hasanta / khanda-ta / joiner edits
    if rc in (HASANTA, KHANDA_TA) or hc in (HASANTA, KHANDA_TA) or rc in ZW_CHARS or hc in ZW_CHARS:
        return "virama_conjunct"

    # 4. Dependent vowel sign (matra) edits
    if rc in MATRA_VOWEL_SIGNS or hc in MATRA_VOWEL_SIGNS:
        return "matra_vowel_sign"

    # 5. Substitutions: prioritize exact phonological contrasts
    if op == "SUB":
        if (
            (rc in SIBILANTS and hc in SIBILANTS)
            or (rc in SIBILANTS and hc in {"চ", "ছ"})
            or (hc in SIBILANTS and rc in {"চ", "ছ"})
        ):
            return "sibilant_merger"
        if (rc in RETROFLEX_STOPS and hc in DENTAL_STOPS) or (rc in DENTAL_STOPS and hc in RETROFLEX_STOPS):
            return "nukta_flap_retroflex"
        if rc in NUKTA_FLAP_CHARS or hc in NUKTA_FLAP_CHARS:
            return "nukta_flap_retroflex"
        if (rc == "র" and hc in (RETROFLEX_STOPS | DENTAL_STOPS | {"ল", "য"})) or (
            hc == "র" and rc in (RETROFLEX_STOPS | DENTAL_STOPS | {"ল", "য"})
        ):
            return "nukta_flap_retroflex"
        if _same_stop_series(rc, hc):
            return "aspiration_voicing"
        if rc in NASAL_CHARS or hc in NASAL_CHARS:
            return "nasal_chandrabindu"
        if rc in SIBILANTS or hc in SIBILANTS:
            return "sibilant_merger"
        if (rc in ASPIRATED_STOPS and hc in ASPIRATED_STOPS) or (
            (rc in ASPIRATED_STOPS and hc == "হ") or (hc in ASPIRATED_STOPS and rc == "হ")
        ):
            return "aspiration_voicing"
        if is_ws_or_punct(rc) or is_ws_or_punct(hc):
            return "whitespace_punct"
        if (ref_seq and is_conjunct_position(ref_seq, ref_idx)) or (
            hyp_seq and is_conjunct_position(hyp_seq, hyp_idx)
        ):
            return "virama_conjunct"
        if rc == "র" or hc == "র" or rc in RETROFLEX_STOPS or hc in RETROFLEX_STOPS:
            return "nukta_flap_retroflex"
        return "other_grapheme"

    # 6. Insertions / deletions of non-matra, non-hasanta, non-ws tokens
    ch = rc if op == "DEL" else hc
    in_conj = (
        (bool(ref_seq) and is_conjunct_position(ref_seq, ref_idx))
        if op == "DEL"
        else (bool(hyp_seq) and is_conjunct_position(hyp_seq, hyp_idx))
    )
    if in_conj:
        return "virama_conjunct"
    if ch in NUKTA_FLAP_CHARS or ch in RETROFLEX_STOPS or ch == "র":
        return "nukta_flap_retroflex"
    if ch in NASAL_CHARS:
        return "nasal_chandrabindu"
    if ch in SIBILANTS:
        return "sibilant_merger"
    if ch in ASPIRATED_STOPS:
        return "aspiration_voicing"
    return "other_grapheme"


# ---------------------------------------------------------------------------
# Exact Minimal-Edit Levenshtein Alignment with Linguistic Tie-Breaking
# ---------------------------------------------------------------------------


def align_bangla_sequences(
    ref: str,
    hyp: str,
    *,
    unit: str = "char",
    normalize: bool = True,
) -> AlignmentResult:
    """Align ``ref`` and ``hyp`` via exact minimal-edit Levenshtein DP.

    Uses lexicographic ``(edit_distance, linguistic_tie_cost)`` DP states so
    that ``result.distance`` is mathematically guaranteed to equal standard
    unit-cost Levenshtein distance while eliminating cross-category tie artifacts
    (such as aligning whitespace with consonants when DEL+INS achieves identical
    edit distance).

    Args:
        ref: Reference Bangla/mixed-script string.
        hyp: Hypothesis string from ASR, OCR, Sense, or Voice round-trip.
        unit: ``"char"`` (canonical NFC + composed-nukta codepoints) or
            ``"grapheme"`` (Bengali akshara clusters).
        normalize: Apply ``normalize_bangla_text`` before alignment.
    """
    if unit not in ("char", "grapheme"):
        raise ValueError(f"Unsupported alignment unit {unit!r}; expected 'char' or 'grapheme'")

    ref_norm = normalize_bangla_text(ref) if normalize else str(ref)
    hyp_norm = normalize_bangla_text(hyp) if normalize else str(hyp)

    if unit == "char":
        ref_seq: list[str] = list(ref_norm)
        hyp_seq: list[str] = list(hyp_norm)
    else:
        ref_seq = segment_bangla_graphemes(ref_norm, normalize=False)
        hyp_seq = segment_bangla_graphemes(hyp_norm, normalize=False)

    n, m = len(ref_seq), len(hyp_seq)
    inf = (10**9, 10**9)
    dp = [[inf] * (m + 1) for _ in range(n + 1)]
    bt = [[0] * (m + 1) for _ in range(n + 1)]  # 0=EQ/SUB, 1=DEL, 2=INS
    dp[0][0] = (0, 0)
    for i in range(1, n + 1):
        dp[i][0] = (i, i * 2)
        bt[i][0] = 1
    for j in range(1, m + 1):
        dp[0][j] = (j, j * 2)
        bt[0][j] = 2

    for i in range(1, n + 1):
        rt = ref_seq[i - 1]
        dp_prev = dp[i - 1]
        dp_cur = dp[i]
        bt_cur = bt[i]
        for j in range(1, m + 1):
            ht = hyp_seq[j - 1]
            if rt == ht:
                cand_diag = dp_prev[j - 1]
            else:
                cand_diag = (dp_prev[j - 1][0] + 1, dp_prev[j - 1][1] + _sub_tie_cost(rt, ht))
            cand_del = (dp_prev[j][0] + 1, dp_prev[j][1] + 2)
            cand_ins = (dp_cur[j - 1][0] + 1, dp_cur[j - 1][1] + 2)

            best = cand_diag
            op_code = 0
            if cand_del < best:
                best = cand_del
                op_code = 1
            if cand_ins < best:
                best = cand_ins
                op_code = 2
            dp_cur[j] = best
            bt_cur[j] = op_code

    raw_ops: list[tuple[str, str, str, int, int]] = []
    i, j = n, m
    while i > 0 or j > 0:
        code = bt[i][j]
        if code == 0:
            rt, ht = ref_seq[i - 1], hyp_seq[j - 1]
            raw_ops.append(("EQ" if rt == ht else "SUB", rt, ht, i - 1, j - 1))
            i -= 1
            j -= 1
        elif code == 1:
            raw_ops.append(("DEL", ref_seq[i - 1], "", i - 1, j))
            i -= 1
        else:
            raw_ops.append(("INS", "", hyp_seq[j - 1], i, j - 1))
            j -= 1
    raw_ops.reverse()

    class_counts: dict[str, int] = {k: 0 for k in LINGUISTIC_CLASSES}
    ops: list[EditOp] = []
    subs = dels = ins = eqs = 0
    conj_ref = conj_ok = non_conj_ref = non_conj_ok = 0

    for op_name, rt, ht, ri, hi in raw_ops:
        if unit == "char":
            in_conj_ref = is_conjunct_position(ref_seq, ri) if op_name in ("EQ", "SUB", "DEL") else False
            in_conj_hyp = is_conjunct_position(hyp_seq, hi) if op_name in ("SUB", "INS") else False
        else:
            in_conj_ref = (HASANTA in rt or KHANDA_TA in rt) if op_name in ("EQ", "SUB", "DEL") else False
            in_conj_hyp = (HASANTA in ht or KHANDA_TA in ht) if op_name in ("SUB", "INS") else False

        if op_name in ("EQ", "SUB", "DEL"):
            if in_conj_ref:
                conj_ref += 1
                if op_name == "EQ":
                    conj_ok += 1
            else:
                non_conj_ref += 1
                if op_name == "EQ":
                    non_conj_ok += 1

        if op_name == "EQ":
            eqs += 1
            ops.append(EditOp("EQ", rt, ht, ri, hi, None, in_conj_ref))
        else:
            if op_name == "SUB":
                subs += 1
            elif op_name == "DEL":
                dels += 1
            else:
                ins += 1
            err_cls = classify_bangla_edit(
                op_name,
                rt,
                ht,
                ref_seq=ref_seq if unit == "char" else (),
                hyp_seq=hyp_seq if unit == "char" else (),
                ref_idx=ri,
                hyp_idx=hi,
            )
            class_counts[err_cls] += 1
            ops.append(EditOp(op_name, rt, ht, ri, hi, err_cls, in_conj_ref or in_conj_hyp))

    dist = dp[n][m][0]
    cer_pct = 0.0 if n == 0 and m == 0 else (100.0 if n == 0 else round(100.0 * dist / n, 2))

    return AlignmentResult(
        ref_norm=ref_norm,
        hyp_norm=hyp_norm,
        unit=unit,
        distance=dist,
        ref_len=n,
        hyp_len=m,
        cer_pct=cer_pct,
        ops=tuple(ops),
        class_counts=class_counts,
        substitutions=subs,
        deletions=dels,
        insertions=ins,
        matches=eqs,
        conjunct_ref_chars=conj_ref,
        conjunct_correct=conj_ok,
        non_conjunct_ref_chars=non_conj_ref,
        non_conjunct_correct=non_conj_ok,
    )


def _extract_word_context(text: str, char_idx: int) -> str:
    """Return the complete whitespace-delimited word (or adjacent word pair for space edits)."""
    if not text or char_idx < 0 or char_idx >= len(text):
        return ""
    if text[char_idx].isspace():
        # Expand to full preceding and following words without slicing mid-word/mid-matra
        left_end = char_idx
        while left_end > 0 and text[left_end - 1].isspace():
            left_end -= 1
        left_start = left_end
        while left_start > 0 and not text[left_start - 1].isspace():
            left_start -= 1
        right_start = char_idx
        while right_start < len(text) and text[right_start].isspace():
            right_start += 1
        right_end = right_start
        while right_end < len(text) and not text[right_end].isspace():
            right_end += 1
        lw = text[left_start:left_end].strip(",.;:?!।\"'()[]")
        rw = text[right_start:right_end].strip(",.;:?!।\"'()[]")
        return f"{lw} {rw}".strip()
    lo = char_idx
    while lo > 0 and not text[lo - 1].isspace():
        lo -= 1
    hi = char_idx + 1
    while hi < len(text) and not text[hi].isspace():
        hi += 1
    return text[lo:hi].strip(",.;:?!।\"'()[]")


# ---------------------------------------------------------------------------
# Corpus & Modality Aggregation
# ---------------------------------------------------------------------------


def _pct(num: int | float, den: int | float, digits: int = 2) -> float:
    if den <= 0:
        return 0.0
    return round(100.0 * float(num) / float(den), digits)


def analyze_corpus(
    pairs: Sequence[tuple[str, str]],
    *,
    name: str = "",
    modality: str = "",
    source: str = "",
    top_k: int = 15,
    max_highlights: int = 6,
) -> dict[str, Any]:
    """Compute full linguistic error anatomy across a corpus of ``(ref, hyp)`` pairs."""
    class_counts: dict[str, int] = {k: 0 for k in LINGUISTIC_CLASSES}
    total_ref_chars = 0
    total_hyp_chars = 0
    total_edits = 0
    total_subs = 0
    total_dels = 0
    total_ins = 0
    exact_matches = 0

    conj_ref = 0
    conj_ok = 0
    non_conj_ref = 0
    non_conj_ok = 0

    total_ref_graphemes = 0
    total_grapheme_edits = 0

    sub_counter: Counter[tuple[str, str, str]] = Counter()
    sub_examples: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    del_counter: Counter[tuple[str, str]] = Counter()
    ins_counter: Counter[tuple[str, str]] = Counter()
    highlights: list[dict[str, Any]] = []

    for idx, (ref_raw, hyp_raw) in enumerate(pairs):
        al = align_bangla_sequences(ref_raw, hyp_raw, unit="char", normalize=True)
        gal = align_bangla_sequences(ref_raw, hyp_raw, unit="grapheme", normalize=True)

        total_ref_chars += al.ref_len
        total_hyp_chars += al.hyp_len
        total_edits += al.distance
        total_subs += al.substitutions
        total_dels += al.deletions
        total_ins += al.insertions
        if al.distance == 0:
            exact_matches += 1

        conj_ref += al.conjunct_ref_chars
        conj_ok += al.conjunct_correct
        non_conj_ref += al.non_conjunct_ref_chars
        non_conj_ok += al.non_conjunct_correct

        total_ref_graphemes += gal.ref_len
        total_grapheme_edits += gal.distance

        for k, v in al.class_counts.items():
            class_counts[k] += v

        word_pairs_seen: list[str] = []
        for op in al.ops:
            if op.op == "SUB" and op.error_class is not None:
                key = (op.ref_token, op.hyp_token, op.error_class)
                sub_counter[key] += 1
                rw = _extract_word_context(al.ref_norm, op.ref_idx)
                hw = _extract_word_context(al.hyp_norm, op.hyp_idx)
                if rw and hw and rw != hw:
                    pair_str = f"{rw} -> {hw}"
                    if pair_str not in sub_examples[key] and len(sub_examples[key]) < 3:
                        sub_examples[key].append(pair_str)
                    if pair_str not in word_pairs_seen and len(word_pairs_seen) < 4:
                        word_pairs_seen.append(pair_str)
            elif op.op == "DEL" and op.error_class is not None:
                del_counter[(op.ref_token, op.error_class)] += 1
                rw = _extract_word_context(al.ref_norm, op.ref_idx)
                hw = _extract_word_context(al.hyp_norm, min(op.hyp_idx, max(0, len(al.hyp_norm) - 1)))
                if rw and hw and rw != hw:
                    pair_str = f"{rw} -> {hw}"
                    if pair_str not in word_pairs_seen and len(word_pairs_seen) < 4:
                        word_pairs_seen.append(pair_str)
            elif op.op == "INS" and op.error_class is not None:
                ins_counter[(op.hyp_token, op.error_class)] += 1

        if al.distance > 0:
            dom_cls = max(
                LINGUISTIC_CLASSES,
                key=lambda c: (al.class_counts[c], -LINGUISTIC_CLASSES.index(c)),
            )
            highlights.append(
                {
                    "index": idx,
                    "ref": al.ref_norm,
                    "hyp": al.hyp_norm,
                    "edits": al.distance,
                    "ref_chars": al.ref_len,
                    "cer_pct": al.cer_pct,
                    "dominant_class": dom_cls,
                    "class_counts": {k: v for k, v in al.class_counts.items() if v > 0},
                    "word_diffs": word_pairs_seen,
                }
            )

    class_shares_pct = {k: _pct(class_counts[k], total_edits) for k in LINGUISTIC_CLASSES}

    conj_acc = _pct(conj_ok, conj_ref) if conj_ref > 0 else 100.0
    non_conj_acc = _pct(non_conj_ok, non_conj_ref) if non_conj_ref > 0 else 100.0
    conj_penalty_pp = round(conj_acc - non_conj_acc, 2) if conj_ref > 0 and non_conj_ref > 0 else 0.0

    # Deterministic tie-breaking: count desc, ref_token asc, hyp_token asc, class asc
    sorted_subs = sorted(sub_counter.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1], kv[0][2]))
    top_confusions = [
        {
            "ref": rt,
            "hyp": ht,
            "display_ref": display_bangla_token(rt),
            "display_hyp": display_bangla_token(ht),
            "ref_codepoint": f"U+{ord(rt):04X}" if len(rt) == 1 else "",
            "hyp_codepoint": f"U+{ord(ht):04X}" if len(ht) == 1 else "",
            "error_class": ec,
            "count": int(cnt),
            "share_of_subs_pct": _pct(cnt, total_subs),
            "examples": sub_examples[(rt, ht, ec)],
        }
        for (rt, ht, ec), cnt in sorted_subs[:top_k]
    ]

    sorted_dels = sorted(del_counter.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
    top_deletions = [
        {
            "char": ch,
            "display": display_bangla_token(ch),
            "codepoint": f"U+{ord(ch):04X}" if len(ch) == 1 else "",
            "error_class": ec,
            "count": int(cnt),
            "share_of_dels_pct": _pct(cnt, total_dels),
        }
        for (ch, ec), cnt in sorted_dels[: min(10, top_k)]
    ]

    sorted_ins = sorted(ins_counter.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
    top_insertions = [
        {
            "char": ch,
            "display": display_bangla_token(ch),
            "codepoint": f"U+{ord(ch):04X}" if len(ch) == 1 else "",
            "error_class": ec,
            "count": int(cnt),
            "share_of_ins_pct": _pct(cnt, total_ins),
        }
        for (ch, ec), cnt in sorted_ins[: min(10, top_k)]
    ]

    # Pick informative non-trivial highlights (preferring realistic 2%..45% CER examples first)
    highlights_sorted = sorted(
        highlights,
        key=lambda h: (0 if 1.0 <= h["cer_pct"] <= 45.0 else 1, -len(h["word_diffs"]), -h["edits"], h["index"]),
    )

    return {
        "name": name,
        "modality": modality,
        "source": source,
        "n_pairs": len(pairs),
        "exact_matches": exact_matches,
        "exact_match_pct": _pct(exact_matches, len(pairs)),
        "ref_chars": total_ref_chars,
        "hyp_chars": total_hyp_chars,
        "total_edits": total_edits,
        "substitutions": total_subs,
        "deletions": total_dels,
        "insertions": total_ins,
        "sample_cer_pct": _pct(total_edits, total_ref_chars),
        "grapheme_stats": {
            "ref_graphemes": total_ref_graphemes,
            "grapheme_edits": total_grapheme_edits,
            "grapheme_error_rate_pct": _pct(total_grapheme_edits, total_ref_graphemes),
        },
        "conjunct_stats": {
            "conjunct_ref_chars": conj_ref,
            "conjunct_correct": conj_ok,
            "conjunct_accuracy_pct": conj_acc,
            "non_conjunct_ref_chars": non_conj_ref,
            "non_conjunct_correct": non_conj_ok,
            "non_conjunct_accuracy_pct": non_conj_acc,
            "conjunct_penalty_pp": conj_penalty_pp,
        },
        "class_counts": class_counts,
        "class_shares_pct": class_shares_pct,
        "top_confusions": top_confusions,
        "top_deletions": top_deletions,
        "top_insertions": top_insertions,
        "sample_error_highlights": highlights_sorted[:max_highlights],
    }


def rank_linguistic_vulnerabilities(class_counts: dict[str, int]) -> list[dict[str, Any]]:
    """Rank the 9 linguistic error classes by descending edit share."""
    total = sum(int(class_counts.get(k, 0)) for k in LINGUISTIC_CLASSES)
    ranked = sorted(
        LINGUISTIC_CLASSES,
        key=lambda k: (-int(class_counts.get(k, 0)), LINGUISTIC_CLASSES.index(k)),
    )
    out: list[dict[str, Any]] = []
    for rank_idx, key in enumerate(ranked, 1):
        cnt = int(class_counts.get(key, 0))
        meta = CLASS_METADATA[key]
        out.append(
            {
                "rank": rank_idx,
                "class_id": key,
                "label": meta["label"],
                "short_label": meta["short_label"],
                "bangla_tag": meta["bangla_tag"],
                "edits": cnt,
                "share_pct": _pct(cnt, total),
                "description": meta["description"],
            }
        )
    return out


# ---------------------------------------------------------------------------
# Cross-Modal Telemetry Diagnostics Extractors (Zero Fabricated Numbers)
# ---------------------------------------------------------------------------


def analyze_live_sense_probes(probes: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Audit the 16 live ONNX Sense 10-mode / 5-dialect probes structurally."""
    rows: list[dict[str, Any]] = []
    nfc_valid = 0
    dialect_total = 0
    dialect_region_matched = 0
    repetition_flagged: list[str] = []

    for probe in probes:
        pid = str(probe.get("id") or "")
        mode = str(probe.get("mode") or "")
        src = str(probe.get("src") or "")
        out = str(probe.get("output") or "")
        is_nfc = bool(probe.get("valid_nfc", unicodedata.normalize("NFC", out) == out))
        if is_nfc:
            nfc_valid += 1

        bn_chars = sum(1 for c in out if is_bengali_char(c))
        lat_chars = sum(1 for c in out if is_latin_char(c))
        virama_count = out.count(HASANTA)

        tokens = out.split()
        max_consecutive_rep = 1 if tokens else 0
        run = 1
        for idx in range(1, len(tokens)):
            if tokens[idx] == tokens[idx - 1]:
                run += 1
                if run > max_consecutive_rep:
                    max_consecutive_rep = run
            else:
                run = 1

        has_rep_loop = max_consecutive_rep >= 3
        if has_rep_loop:
            repetition_flagged.append(pid)

        expected_region = probe.get("region")
        pred_region, bn_part, en_part = parse_dialect_output(out) if mode == "<dialect>" else (None, out, "")
        region_match: bool | None = None
        if mode == "<dialect>" and expected_region:
            dialect_total += 1
            region_match = str(pred_region) == str(expected_region)
            if region_match:
                dialect_region_matched += 1

        rows.append(
            {
                "id": pid,
                "mode": mode,
                "tag": str(probe.get("tag") or ""),
                "src": src,
                "output": out,
                "valid_nfc": is_nfc,
                "bengali_chars": bn_chars,
                "latin_chars": lat_chars,
                "virama_count": virama_count,
                "max_consecutive_token_repeat": max_consecutive_rep,
                "repetition_loop_detected": has_rep_loop,
                "expected_region": expected_region,
                "predicted_region": pred_region,
                "region_match": region_match,
                "bangla_body": bn_part if mode == "<dialect>" else None,
                "english_gloss": en_part if mode == "<dialect>" else None,
                "latency_ms": float(probe.get("latency_ms", 0.0)),
                "tokens_per_sec": float(probe.get("tokens_per_sec", 0.0)),
            }
        )

    return {
        "source": "results/telemetry/live_showcase_v1.json#sense.probes",
        "total_probes": len(rows),
        "nfc_valid_count": nfc_valid,
        "nfc_valid_pct": _pct(nfc_valid, len(rows)),
        "dialect_probes_total": dialect_total,
        "dialect_region_matched": dialect_region_matched,
        "dialect_region_accuracy_pct": _pct(dialect_region_matched, dialect_total),
        "repetition_loop_probe_ids": repetition_flagged,
        "probes": rows,
    }


def extract_voice_phonological_diagnostics(
    voice_v2: dict[str, Any],
    voice_v2_reeval: dict[str, Any],
    voice_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract live Voice v2.0 phonological contrast recall, locale splits, and lesion impacts."""
    untrunc = voice_v2_reeval.get("bangla_asr_untruncated") or {}
    whisper = voice_v2_reeval.get("whisper_turbo_untruncated") or {}

    contrasts_table: list[dict[str, Any]] = []
    human_ov = (untrunc.get("human_studio_ref") or {}).get("overall") or {}
    lite_ov = (untrunc.get("lite_v2_safe_int8") or {}).get("overall") or {}
    pro_ov = (untrunc.get("pro_a_safe_int8") or {}).get("overall") or {}
    wh_pro_ov = (whisper.get("pro_a_safe_int8") or {}).get("overall") or {}
    wh_hum_ov = (whisper.get("human_studio_ref") or {}).get("overall") or {}

    lesion = voice_v2.get("lesion_sweep") or {}
    les_base = (lesion.get("baseline") or {}).get("contrast_accuracy_pct") or {}
    les_enc = ((lesion.get("ablations") or {}).get("mute_encoder_attentions") or {}).get("contrast_accuracy_pct") or {}
    les_ac = ((lesion.get("ablations") or {}).get("mute_acoustic_1_to_3_conv_ffn") or {}).get(
        "contrast_accuracy_pct"
    ) or {}

    for key in VOICE_CONTRAST_ORDER:
        meta = VOICE_CONTRAST_META[key]
        h_acc = float((human_ov.get("contrast_accuracy_pct") or {}).get(key, 0.0))
        l_acc = float((lite_ov.get("contrast_accuracy_pct") or {}).get(key, 0.0))
        p_acc = float((pro_ov.get("contrast_accuracy_pct") or {}).get(key, 0.0))
        w_p_acc = float((wh_pro_ov.get("contrast_accuracy_pct") or {}).get(key, 0.0))
        w_h_acc = float((wh_hum_ov.get("contrast_accuracy_pct") or {}).get(key, 0.0))
        n_tok = int((pro_ov.get("contrast_counts") or {}).get(key, 0))

        base_l = float(les_base.get(key, 0.0))
        enc_drop = round(float(les_enc.get(key, 0.0)) - base_l, 2) if key in les_enc and key in les_base else None
        ac_drop = round(float(les_ac.get(key, 0.0)) - base_l, 2) if key in les_ac and key in les_base else None

        contrasts_table.append(
            {
                "contrast_id": key,
                "label": meta["label"],
                "glyph": meta["glyph"],
                "ipa": meta["ipa"],
                "n_tokens": n_tok,
                "pro_safe_int8_pct": p_acc,
                "lite_safe_int8_pct": l_acc,
                "human_studio_ref_pct": h_acc,
                "pro_minus_human_pp": round(p_acc - h_acc, 2),
                "whisper_pro_pct": w_p_acc,
                "whisper_human_pct": w_h_acc,
                "lesion_mute_encoder_attn_delta_pp": enc_drop,
                "lesion_mute_acoustic_conv_delta_pp": ac_drop,
            }
        )

    by_locale: dict[str, dict[str, Any]] = {}
    for loc in ("bn-IN", "bn-BD"):
        pro_loc = ((untrunc.get("pro_a_safe_int8") or {}).get("by_locale") or {}).get(loc) or {}
        hum_loc = ((untrunc.get("human_studio_ref") or {}).get("by_locale") or {}).get(loc) or {}
        by_locale[loc] = {
            "n_sentences": int(pro_loc.get("n_sentences", 0)),
            "pro_per_pct": float(pro_loc.get("per_pct", 0.0)),
            "human_per_pct": float(hum_loc.get("per_pct", 0.0)),
            "pro_retroflex_flap_pct": float((pro_loc.get("contrast_accuracy_pct") or {}).get("retroflex_flap", 0.0)),
            "human_retroflex_flap_pct": float((hum_loc.get("contrast_accuracy_pct") or {}).get("retroflex_flap", 0.0)),
            "pro_retroflex_d_pct": float((pro_loc.get("contrast_accuracy_pct") or {}).get("retroflex_d", 0.0)),
            "pro_dental_d_pct": float((pro_loc.get("contrast_accuracy_pct") or {}).get("dental_d", 0.0)),
        }

    # Analyze the 4 untruncated BanglaASR sample transcripts for each system
    transcript_comparison: dict[str, Any] = {}
    for sys_key in ("pro_a_safe_int8", "lite_v2_safe_int8", "human_studio_ref"):
        samples = (untrunc.get(sys_key) or {}).get("sample_transcripts") or []
        pairs = [(str(x["ref"]), str(x["hyp"])) for x in samples]
        transcript_comparison[sys_key] = analyze_corpus(
            pairs,
            name=f"voice_reeval_bangla_asr:{sys_key}",
            modality="voice",
            source=f"results/telemetry/voice_v2_reeval.json#bangla_asr_untruncated.{sys_key}.sample_transcripts",
            top_k=10,
            max_highlights=4,
        )

    # Hard-contrast 10x10 phoneme confusion from voice_summary.json if present
    hard_contrast_confusions: list[dict[str, Any]] = []
    if isinstance(voice_summary, dict) and isinstance(voice_summary.get("phoneme_confusion"), dict):
        pc = voice_summary["phoneme_confusion"]
        labels = list(pc.get("labels") or [])
        mat = pc.get("matrix") or []
        for i, row in enumerate(mat):
            if i >= len(labels):
                break
            row_tot = sum(int(v) for v in row)
            if row_tot <= 0:
                continue
            for j, val in enumerate(row):
                if i != j and int(val) > 0 and j < len(labels):
                    hard_contrast_confusions.append(
                        {
                            "ref_phone": labels[i],
                            "hyp_phone": labels[j],
                            "count": int(val),
                            "row_total": row_tot,
                            "row_error_pct": _pct(int(val), row_tot),
                        }
                    )
        hard_contrast_confusions.sort(key=lambda r: (-r["count"], -r["row_error_pct"], r["ref_phone"]))

    return {
        "source": "results/telemetry/voice_v2_reeval.json & results/telemetry/voice_v2.json",
        "n_sentences": int(pro_ov.get("n_sentences", 0)),
        "total_contrast_tokens": sum(c["n_tokens"] for c in contrasts_table),
        "overall_per_pct": {
            "pro_a_safe_int8": float(pro_ov.get("per_pct", 0.0)),
            "lite_v2_safe_int8": float(lite_ov.get("per_pct", 0.0)),
            "human_studio_ref": float(human_ov.get("per_pct", 0.0)),
            "whisper_pro_a_safe_int8": float(wh_pro_ov.get("per_pct", 0.0)),
        },
        "contrasts": contrasts_table,
        "by_locale": by_locale,
        "lesion_sweep_n": int(lesion.get("n_sentences", 0)),
        "bangla_asr_transcript_anatomy": transcript_comparison,
        "v03_hard_contrast_top_confusions": hard_contrast_confusions[:10],
    }


def extract_sense_dialect_diagnostics(sense_v2: dict[str, Any]) -> dict[str, Any]:
    """Extract live Sense v2.0 5-dialect morphological difficulty and 10-mode telemetry."""
    bmarks = sense_v2.get("benchmarks") or {}
    v_bn = bmarks.get("vashantor_dialect_bn") or {}
    v_bl = bmarks.get("vashantor_dialect_bl") or {}
    v_b4 = ((sense_v2.get("advanced_ablations") or {}).get("beam_search_eval") or {}).get(
        "vashantor_dialect_bn_beam4"
    ) or {}
    loop2 = sense_v2.get("loop2_region_per_region_pct") or {}

    regions: list[dict[str, Any]] = []
    for reg in VASHANTOR_REGIONS:
        r_bn = (v_bn.get("by_region") or {}).get(reg) or {}
        r_bl = (v_bl.get("by_region") or {}).get(reg) or {}
        r_b4 = (v_b4.get("by_region") or {}).get(reg) or {}
        bn_cer = float(r_bn.get("cer_pct", 0.0))
        bl_cer = float(r_bl.get("cer_pct", 0.0))
        regions.append(
            {
                "region": reg,
                "n_bn": int(r_bn.get("n", 0)),
                "bn_cer_pct": bn_cer,
                "bn_beam4_cer_pct": float(r_b4.get("cer_pct", 0.0)),
                "bn_wer_pct": float(r_bn.get("wer_pct", 0.0)),
                "bn_chrf2": float(r_bn.get("chrf2", 0.0)),
                "bl_cer_pct": bl_cer,
                "bl_wer_pct": float(r_bl.get("wer_pct", 0.0)),
                "romanization_penalty_pp": round(bl_cer - bn_cer, 2),
                "region_acc_bn_pct": float(r_bn.get("region_acc_pct", 0.0)),
                "region_acc_bl_pct": float(r_bl.get("region_acc_pct", 0.0)),
                "loop2_probe_acc_pct": float(loop2.get(reg, 0.0)),
            }
        )
    regions.sort(key=lambda r: (-r["bn_cer_pct"], r["region"]))

    new_modes = sense_v2.get("new_modes_v2_benchmarks") or {}
    mode_rows: list[dict[str, Any]] = []
    for label, blk in (
        ("<bn> BanglaTLit", bmarks.get("banglatlit_bn")),
        ("<bn> Aksharantar", bmarks.get("aksharantar_bn")),
        ("<mix> Code-Mix", bmarks.get("code_mix")),
        ("<fix> ASR/OCR Fix", bmarks.get("asr_fix")),
        ("<dialect> Vashantor BN", v_bn),
        ("<dialect> Vashantor BL", v_bl),
        ("<punct> Punctuation", new_modes.get("<punct>")),
        ("<norm> Spoken Norm", new_modes.get("<norm>")),
        ("<register> Register", new_modes.get("<register>")),
        ("<en> Bangla->EN", new_modes.get("<en>")),
        ("<roman> Romanize", new_modes.get("<roman>")),
        ("<g2p> Neural G2P", new_modes.get("<g2p>")),
    ):
        if isinstance(blk, dict) and blk:
            mode_rows.append(
                {
                    "task": label,
                    "n": int(blk.get("n", 0)),
                    "cer_pct": float(blk.get("cer_pct", 0.0)),
                    "wer_pct": float(blk.get("wer_pct", 0.0)),
                    "exact_pct": float(blk.get("exact_pct", 0.0)),
                    "chrf2": float(blk.get("chrf2", 0.0)),
                }
            )

    return {
        "source": "results/telemetry/sense_v2.json",
        "overall_vashantor_bn_cer_pct": float(v_bn.get("cer_pct", 0.0)),
        "overall_vashantor_bl_cer_pct": float(v_bl.get("cer_pct", 0.0)),
        "overall_region_acc_bn_pct": float(v_bn.get("region_acc_pct", 0.0)),
        "loop2_overall_region_acc_pct": float(sense_v2.get("loop2_region_id_acc_pct", 0.0)),
        "by_region": regions,
        "ten_mode_summary": mode_rows,
    }


def extract_read_ocr_diagnostics(read_v1: dict[str, Any]) -> dict[str, Any]:
    """Extract live Read v2.1 5-split OCR accuracy vs Tesseract 5 ben baseline."""
    fp32 = read_v1.get("benchmarks_fp32") or {}
    int8 = read_v1.get("benchmarks_int8") or {}
    tess = read_v1.get("tesseract_ben_baseline") or {}
    rows: list[dict[str, Any]] = []
    for sp in (
        "ui_screenshots",
        "printed_multifont",
        "bengali_ocr_synthetic_test",
        "wild_camera_printed",
        "bn_htrd_handwritten",
    ):
        f_blk = fp32.get(sp) or {}
        i_blk = int8.get(sp) or {}
        t_blk = tess.get(sp) or {}
        i_ms = float(i_blk.get("ms_per_line_1t", 0.0))
        t_ms = float(t_blk.get("ms_per_line", 0.0))
        i_cer = float(i_blk.get("cer_pct", 0.0))
        t_cer = float(t_blk.get("cer_pct", 0.0))
        rows.append(
            {
                "split": sp,
                "n": int(i_blk.get("n", f_blk.get("n", 0))),
                "fp32_cer_pct": float(f_blk.get("cer_pct", 0.0)),
                "int8_cer_pct": i_cer,
                "int8_exact_pct": float(i_blk.get("exact_pct", 0.0)),
                "tesseract_cer_pct": t_cer,
                "tesseract_exact_pct": float(t_blk.get("exact_pct", 0.0)),
                "cer_reduction_vs_tesseract_pp": round(i_cer - t_cer, 2),
                "int8_ms_per_line": i_ms,
                "tesseract_ms_per_line": t_ms,
                "speedup_x": round(t_ms / i_ms, 2) if i_ms > 0 else 0.0,
            }
        )
    return {
        "source": "results/telemetry/read_v1.json",
        "experiment_id": str(read_v1.get("experiment_id") or ""),
        "total_mb": float((read_v1.get("onnx_export") or {}).get("total_mb", 0.0)),
        "splits": rows,
    }


# ---------------------------------------------------------------------------
# Master Report Builder (100% Live Committed Telemetry)
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required committed telemetry artifact missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _sanitize_finite(obj: Any) -> Any:
    """Recursively verify all floats are finite (for strict JSON allow_nan=False)."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float encountered in report payload: {obj!r}")
        return obj
    if isinstance(obj, dict):
        return {str(k): _sanitize_finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_finite(v) for v in obj]
    return obj


def build_bangla_error_anatomy_report(repo_root: Path | str) -> dict[str, Any]:
    """Build the complete deterministic Bangla Linguistic Error Anatomy JSON report."""
    root = Path(repo_root)
    tdir = root / "results" / "telemetry"

    input_provenance: dict[str, dict[str, Any]] = {}
    for rel in sorted(TELEMETRY_INPUT_REL_PATHS):
        p = root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Expected committed telemetry input missing: {rel}")
        input_provenance[rel] = {
            "bytes": p.stat().st_size,
            "sha256": _sha256_file(p),
        }

    ear_v1 = _load_json(tdir / "ear_v1.json")
    live_showcase = _load_json(tdir / "live_showcase_v1.json")
    read_v1 = _load_json(tdir / "read_v1.json")
    sense_v2 = _load_json(tdir / "sense_v2.json")
    voice_v2 = _load_json(tdir / "voice_v2.json")
    voice_v2_reeval = _load_json(tdir / "voice_v2_reeval.json")

    voice_summary_path = root / "results" / "voice_summary.json"
    voice_summary = _load_json(voice_summary_path) if voice_summary_path.is_file() else None

    # -----------------------------------------------------------------------
    # 1. Collect Primary Non-Overlapping Held-Out & Live Corpora
    # -----------------------------------------------------------------------
    primary_split_specs: list[tuple[str, str, str, list[tuple[str, str]]]] = [
        # Ear v1.3 held-out splits (full 8 examples/split from Beam-8 primary decoder)
        (
            "ear_subakko_bd",
            "ear",
            "results/telemetry/ear_v1.json#benchmarks_fp32_beam8.subakko_bd_test.examples",
            [
                (str(x["ref"]), str(x["hyp"]))
                for x in (ear_v1["benchmarks_fp32_beam8"]["subakko_bd_test"]["examples"])
            ],
        ),
        (
            "ear_indictts_in",
            "ear",
            "results/telemetry/ear_v1.json#benchmarks_fp32_beam8.indictts_in_test.examples",
            [
                (str(x["ref"]), str(x["hyp"]))
                for x in (ear_v1["benchmarks_fp32_beam8"]["indictts_in_test"]["examples"])
            ],
        ),
        (
            "ear_fleurs_bn",
            "ear",
            "results/telemetry/ear_v1.json#benchmarks_fp32_beam8.fleurs_bn_test.examples",
            [
                (str(x["ref"]), str(x["hyp"]))
                for x in (ear_v1["benchmarks_fp32_beam8"]["fleurs_bn_test"]["examples"])
            ],
        ),
        (
            "live_voice_to_ear",
            "ear",
            "results/telemetry/live_showcase_v1.json#ear.voice_to_ear_roundtrip",
            [
                (str(x["ref"]), str(x["beam8"]))
                for x in (live_showcase["ear"]["voice_to_ear_roundtrip"])
            ],
        ),
        # Read v2.1 held-out OCR splits (full 8 examples/split; 100% identical to INT8 on matched 6/split)
        (
            "read_ui_screenshots",
            "read",
            "results/telemetry/read_v1.json#benchmarks_fp32.ui_screenshots.examples",
            [(str(x["ref"]), str(x["hyp"])) for x in read_v1["benchmarks_fp32"]["ui_screenshots"]["examples"]],
        ),
        (
            "read_printed_multifont",
            "read",
            "results/telemetry/read_v1.json#benchmarks_fp32.printed_multifont.examples",
            [(str(x["ref"]), str(x["hyp"])) for x in read_v1["benchmarks_fp32"]["printed_multifont"]["examples"]],
        ),
        (
            "read_synthetic_test",
            "read",
            "results/telemetry/read_v1.json#benchmarks_fp32.bengali_ocr_synthetic_test.examples",
            [
                (str(x["ref"]), str(x["hyp"]))
                for x in read_v1["benchmarks_fp32"]["bengali_ocr_synthetic_test"]["examples"]
            ],
        ),
        (
            "read_wild_camera",
            "read",
            "results/telemetry/read_v1.json#benchmarks_fp32.wild_camera_printed.examples",
            [(str(x["ref"]), str(x["hyp"])) for x in read_v1["benchmarks_fp32"]["wild_camera_printed"]["examples"]],
        ),
        (
            "read_bn_htrd_handwritten",
            "read",
            "results/telemetry/read_v1.json#benchmarks_fp32.bn_htrd_handwritten.examples",
            [(str(x["ref"]), str(x["hyp"])) for x in read_v1["benchmarks_fp32"]["bn_htrd_handwritten"]["examples"]],
        ),
        (
            "live_read_ocr_specimens",
            "read",
            "results/telemetry/live_showcase_v1.json#read.samples",
            [(str(x["ground_truth"]), str(x["pred_final"])) for x in live_showcase["read"]["samples"]],
        ),
        # Sense v2.0 held-out benchmarks (Standard Bangla body extracted for Vashantor dialects)
        (
            "sense_banglatlit_bn",
            "sense",
            "results/telemetry/sense_v2.json#benchmarks.banglatlit_bn.examples",
            [(str(x["ref"]), str(x["hyp"])) for x in sense_v2["benchmarks"]["banglatlit_bn"]["examples"]],
        ),
        (
            "sense_aksharantar_bn",
            "sense",
            "results/telemetry/sense_v2.json#benchmarks.aksharantar_bn.examples",
            [(str(x["ref"]), str(x["hyp"])) for x in sense_v2["benchmarks"]["aksharantar_bn"]["examples"]],
        ),
        (
            "sense_code_mix",
            "sense",
            "results/telemetry/sense_v2.json#benchmarks.code_mix.examples",
            [(str(x["ref"]), str(x["hyp"])) for x in sense_v2["benchmarks"]["code_mix"]["examples"]],
        ),
        (
            "sense_asr_fix",
            "sense",
            "results/telemetry/sense_v2.json#benchmarks.asr_fix.examples",
            [(str(x["ref"]), str(x["hyp"])) for x in sense_v2["benchmarks"]["asr_fix"]["examples"]],
        ),
        (
            "sense_vashantor_bn",
            "sense",
            "results/telemetry/sense_v2.json#benchmarks.vashantor_dialect_bn.examples",
            [
                (parse_dialect_output(str(x["ref"]))[1], parse_dialect_output(str(x["hyp"]))[1])
                for x in sense_v2["benchmarks"]["vashantor_dialect_bn"]["examples"]
            ],
        ),
        (
            "sense_vashantor_bl",
            "sense",
            "results/telemetry/sense_v2.json#benchmarks.vashantor_dialect_bl.examples",
            [
                (parse_dialect_output(str(x["ref"]))[1], parse_dialect_output(str(x["hyp"]))[1])
                for x in sense_v2["benchmarks"]["vashantor_dialect_bl"]["examples"]
            ],
        ),
        # Voice v2.0 Pro-A SF+ untruncated BanglaASR transcripts
        (
            "voice_pro_asr_reeval",
            "voice",
            "results/telemetry/voice_v2_reeval.json#bangla_asr_untruncated.pro_a_safe_int8.sample_transcripts",
            [
                (str(x["ref"]), str(x["hyp"]))
                for x in voice_v2_reeval["bangla_asr_untruncated"]["pro_a_safe_int8"]["sample_transcripts"]
            ],
        ),
    ]

    per_split: dict[str, dict[str, Any]] = {}
    by_modality_pairs: dict[str, list[tuple[str, str]]] = defaultdict(list)
    all_primary_pairs: list[tuple[str, str]] = []

    for split_id, mod, src, pairs in primary_split_specs:
        per_split[split_id] = analyze_corpus(pairs, name=split_id, modality=mod, source=src, top_k=12)
        by_modality_pairs[mod].extend(pairs)
        all_primary_pairs.extend(pairs)

    by_modality: dict[str, dict[str, Any]] = {}
    for mod in ("ear", "read", "sense", "voice"):
        by_modality[mod] = analyze_corpus(
            by_modality_pairs[mod],
            name=f"modality_{mod}",
            modality=mod,
            source=f"Primary committed {mod} examples",
            top_k=15,
        )

    aggregate = analyze_corpus(
        all_primary_pairs,
        name="all_modalities_primary",
        modality="all",
        source="Non-overlapping primary corpus across Ear v1.3, Read v2.1, Sense v2.0, Voice v2.0 & Live Showcase",
        top_k=20,
        max_highlights=10,
    )

    vulnerability_ranking = rank_linguistic_vulnerabilities(aggregate["class_counts"])
    modality_vulnerability_ranking = {
        mod: rank_linguistic_vulnerabilities(by_modality[mod]["class_counts"])
        for mod in ("ear", "read", "sense", "voice")
    }

    # -----------------------------------------------------------------------
    # 2. Ear Streaming INT8 Decoder Ablation & Read FP32-vs-INT8 Parity
    # -----------------------------------------------------------------------
    ear_decoder_ablation: dict[str, Any] = {}
    for arm_key, label in (
        ("benchmarks_streaming_int8", "streaming_int8_greedy"),
        ("benchmarks_streaming_int8_beam8", "streaming_int8_beam8"),
        ("benchmarks_streaming_int8_beam8_lm", "streaming_int8_beam8_lm"),
    ):
        arm_pairs: list[tuple[str, str]] = []
        for sp in ("subakko_bd_test", "indictts_in_test", "fleurs_bn_test"):
            arm_pairs.extend([(str(x["ref"]), str(x["hyp"])) for x in ear_v1[arm_key][sp]["examples"]])
        ear_decoder_ablation[label] = analyze_corpus(
            arm_pairs,
            name=label,
            modality="ear",
            source=f"results/telemetry/ear_v1.json#{arm_key}",
            top_k=10,
            max_highlights=4,
        )

    # Exact FP32-vs-INT8 character parity audit on matched held-out examples
    read_matched_total = 0
    read_matched_identical = 0
    for sp in (
        "ui_screenshots",
        "printed_multifont",
        "bengali_ocr_synthetic_test",
        "wild_camera_printed",
        "bn_htrd_handwritten",
    ):
        fp_ex = read_v1["benchmarks_fp32"][sp]["examples"]
        i8_ex = read_v1["benchmarks_int8"][sp]["examples"]
        for a, b in zip(fp_ex, i8_ex):
            read_matched_total += 1
            if normalize_bangla_text(a["hyp"]) == normalize_bangla_text(b["hyp"]):
                read_matched_identical += 1

    ear_matched_total = 0
    ear_matched_identical = 0
    for sp in ("subakko_bd_test", "indictts_in_test", "fleurs_bn_test"):
        fp_ex = ear_v1["benchmarks_fp32_beam8"][sp]["examples"]
        i8_ex = ear_v1["benchmarks_streaming_int8_beam8"][sp]["examples"]
        for a, b in zip(fp_ex, i8_ex):
            ear_matched_total += 1
            if normalize_bangla_text(a["hyp"]) == normalize_bangla_text(b["hyp"]):
                ear_matched_identical += 1

    quantization_example_parity = {
        "read_fp32_vs_int8_matched_examples": read_matched_total,
        "read_identical_examples": read_matched_identical,
        "read_identical_pct": _pct(read_matched_identical, read_matched_total),
        "ear_fp32_vs_stream_int8_beam8_matched_examples": ear_matched_total,
        "ear_identical_examples": ear_matched_identical,
        "ear_identical_pct": _pct(ear_matched_identical, ear_matched_total),
    }

    # -----------------------------------------------------------------------
    # 3. Cross-Modal Structural Diagnostics (Voice, Sense, Read, Live Probes)
    # -----------------------------------------------------------------------
    voice_diag = extract_voice_phonological_diagnostics(voice_v2, voice_v2_reeval, voice_summary)
    sense_diag = extract_sense_dialect_diagnostics(sense_v2)
    read_diag = extract_read_ocr_diagnostics(read_v1)
    live_sense_audit = analyze_live_sense_probes(live_showcase["sense"]["probes"])

    # Headline summary for fast downstream consumption (docs + SVG chart)
    top_vuln = vulnerability_ranking[0]
    conj_vuln = next(v for v in vulnerability_ranking if v["class_id"] == "virama_conjunct")
    hardest_voice_contrast = min(voice_diag["contrasts"], key=lambda c: c["pro_safe_int8_pct"])
    hardest_dialect = sense_diag["by_region"][0]
    easiest_dialect = sense_diag["by_region"][-1]

    headline = {
        "total_primary_pairs": aggregate["n_pairs"],
        "total_ref_chars": aggregate["ref_chars"],
        "total_edits": aggregate["total_edits"],
        "aggregate_sample_cer_pct": aggregate["sample_cer_pct"],
        "aggregate_grapheme_error_rate_pct": aggregate["grapheme_stats"]["grapheme_error_rate_pct"],
        "top_error_class_id": top_vuln["class_id"],
        "top_error_class_label": top_vuln["label"],
        "top_error_class_share_pct": top_vuln["share_pct"],
        "conjunct_error_share_pct": conj_vuln["share_pct"],
        "aggregate_conjunct_acc_pct": aggregate["conjunct_stats"]["conjunct_accuracy_pct"],
        "aggregate_non_conjunct_acc_pct": aggregate["conjunct_stats"]["non_conjunct_accuracy_pct"],
        "read_conjunct_penalty_pp": by_modality["read"]["conjunct_stats"]["conjunct_penalty_pp"],
        "ear_fleurs_conjunct_penalty_pp": per_split["ear_fleurs_bn"]["conjunct_stats"]["conjunct_penalty_pp"],
        "live_roundtrip_conjunct_penalty_pp": per_split["live_voice_to_ear"]["conjunct_stats"]["conjunct_penalty_pp"],
        "hardest_voice_contrast": hardest_voice_contrast["contrast_id"],
        "hardest_voice_contrast_pro_pct": hardest_voice_contrast["pro_safe_int8_pct"],
        "hardest_voice_contrast_whisper_pct": hardest_voice_contrast["whisper_pro_pct"],
        "hardest_dialect_region": hardest_dialect["region"],
        "hardest_dialect_bn_cer_pct": hardest_dialect["bn_cer_pct"],
        "easiest_dialect_region": easiest_dialect["region"],
        "easiest_dialect_bn_cer_pct": easiest_dialect["bn_cer_pct"],
    }

    payload: dict[str, Any] = {
        "schema_version": 1,
        "generator": "scripts/run_bangla_error_anatomy.py",
        "normalization": "Unicode NFC + composed Bengali nukta (U+09DC/U+09DD/U+09DF)",
        "linguistic_taxonomy": {k: CLASS_METADATA[k] for k in LINGUISTIC_CLASSES},
        "input_provenance": input_provenance,
        "headline": headline,
        "aggregate": aggregate,
        "vulnerability_ranking": vulnerability_ranking,
        "by_modality": by_modality,
        "modality_vulnerability_ranking": modality_vulnerability_ranking,
        "per_split": per_split,
        "ear_decoder_ablation": ear_decoder_ablation,
        "quantization_example_parity": quantization_example_parity,
        "voice_phonological_diagnostics": voice_diag,
        "sense_dialect_diagnostics": sense_diag,
        "read_ocr_diagnostics": read_diag,
        "live_sense_probe_audit": live_sense_audit,
    }
    return _sanitize_finite(payload)


__all__ = [
    "AlignmentResult",
    "CLASS_METADATA",
    "EditOp",
    "LINGUISTIC_CLASSES",
    "VASHANTOR_REGIONS",
    "VOICE_CONTRAST_META",
    "VOICE_CONTRAST_ORDER",
    "align_bangla_sequences",
    "analyze_corpus",
    "analyze_live_sense_probes",
    "build_bangla_error_anatomy_report",
    "classify_bangla_edit",
    "display_bangla_token",
    "extract_read_ocr_diagnostics",
    "extract_sense_dialect_diagnostics",
    "extract_voice_phonological_diagnostics",
    "is_conjunct_position",
    "normalize_bangla_text",
    "parse_dialect_output",
    "rank_linguistic_vulnerabilities",
    "segment_bangla_graphemes",
]
