"""Bangla phonological front-end: Unicode Bangla -> phoneme tokens + prosodic weight."""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import hashlib, json, re, unicodedata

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
SYMBOLS = SPECIALS + PUNCTUATION + PHONES  # Append-only: order locked to checkpoints.
SYMBOL_TO_ID = {s: i for i, s in enumerate(SYMBOLS)}
PHONE_SET = frozenset(PHONES)
PHONE_IDS = frozenset(SYMBOL_TO_ID[p] for p in PHONES) | {SYMBOL_TO_ID[UNK]}
VOWEL_SET = frozenset(VOWELS)
NASAL_VOWEL_MAP = {v: v + "~" for v in ORAL_VOWELS[:7]}
VOICELESS = frozenset(("k", "c", "w", "t", "p", "S", "s"))
WEIGHT_NONE, WEIGHT_LIGHT, WEIGHT_HEAVY = 0, 1, 2

_CONS_NO_H = frozenset(CONSONANTS) - {"h"}
_NO_SP_AFTER = frozenset((BOS, SP, *PUNCTUATION))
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
        if src in s: s = s.replace(src, dst)
    return s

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
_PIECE_RE = re.compile(r"(\s+|[" + re.escape("".join(_MARKS_TO_TOKEN)) + r"])")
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
    """Convert non-negative integer to natural spoken Bengali words."""
    if n < 0: return "মাইনাস " + number_to_bangla(-n)
    if n < 100: return _BN_NUMS_0_99[n]
    parts = []
    for unit, name in ((10_000_000, "কোটি"), (100_000, "লক্ষ"), (1_000, "হাজার"), (100, "শো")):
        if n >= unit:
            q, n = divmod(n, unit)
            parts.append(_BN_NUMS_0_99[q] + "শো" if unit == 100 and q < 10 else f"{number_to_bangla(q)} {name}")
    if n: parts.append(_BN_NUMS_0_99[n])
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
    def __len__(self) -> int: return len(self.ids)

def frontend_identity() -> dict:
    return {"frontend": "shobdo-bn", "frontend_version": FRONTEND_VERSION, "symbols": list(SYMBOLS)}

_FINGERPRINT = hashlib.sha256(json.dumps(frontend_identity(), sort_keys=True, ensure_ascii=False).encode()).hexdigest()

def frontend_fingerprint() -> str:
    return _FINGERPRINT

def normalize_bangla(text: str) -> str:
    """Canonicalize Bengali Unicode, compose nukta letters, expand digits, normalize punctuation."""
    if not text.isascii():
        text = unicodedata.normalize("NFC", text)
        if _NUKTA in text: text = _compose_nukta(text)
    if "।।" in text: text = text.replace("।।", "॥")
    if "||" in text: text = text.replace("||", "॥")
    if _ZWJ in text or _ZWNJ in text:
        text = text.replace(_RY_SEQ, "\uE000").replace(_ZWJ, "").replace(_ZWNJ, "").replace("\uE000", _RY_SEQ)
    return " ".join(_QUOTE_RE.sub("", _NUM_RE.sub(_expand_num_match, text)).split())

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
                        clist.append(word[i + 1]); i += 2
                    else:
                        hasanta_end, i = True, i + 1; break
                cons = tuple(clist)
            vsign = None
            if not hasanta_end and i < n and word[i] in _VOWEL_SIGNS:
                vsign, i = word[i], i + 1
            nasal = i < n and word[i] == _CHANDRABINDU
            if nasal: i += 1
            if not is_ry and i < n and word[i] == _NUKTA: i += 1
            units.append(("C", cons, vsign, hasanta_end, nasal, is_ry, word[start:i]))
        elif ch in _INDEPENDENT_VOWELS:
            start, i = i, i + 1
            nasal = i < n and word[i] == _CHANDRABINDU
            if nasal: i += 1
            units.append(("V", ch, None, False, nasal, False, word[start:i]))
        elif (ck := _CODA_KIND.get(ch)) is not None:
            units.append((ck, (), None, True, False, False, ch)); i += 1
        elif ch == _CHANDRABINDU:
            if units:
                u = units[-1]; units[-1] = (*u[:4], True, u[5], u[6])
            i += 1
        elif ch in _SKIP_CHARS:
            i += 1
        else:
            unknown.append(ch); units.append(("U", (), None, False, False, False, ch)); i += 1
    return units, unknown

def _nasalize_last(phones: list[str]) -> None:
    for idx in range(len(phones) - 1, -1, -1):
        if (nv := NASAL_VOWEL_MAP.get(phones[idx])) is not None:
            phones[idx] = nv; return

def _has_high(u: tuple) -> bool:
    return (u[0] == "V" and u[1] in _HIGH_VOWELS) or (u[0] == "C" and u[2] in _HIGH_VSIGNS)

def _has_ksha_gya(u: tuple) -> bool:
    return u[0] == "C" and len(u[1]) >= 2 and u[1][:2] in (("ক", "ষ"), ("জ", "ঞ"))

def _analyze_word(word: str, mode: str, trace: list[dict] | None) -> tuple[list[str], list[int], list[str]]:
    if _NUKTA in word: word = _compose_nukta(word)
    units, unknown = _segment_aksharas(word)
    if not units: return [], [], unknown
    phones, vowel_positions, n_units, is_phon, prev_dropped = [], [], len(units), mode == "phonological", False

    for idx, (kind, val, vsign, hasanta_end, nasal, ry_special, raw) in enumerate(units):
        is_first, is_last = idx == 0, idx == n_units - 1
        next_u = units[idx + 1] if idx + 1 < n_units else None
        prev_u = units[idx - 1] if idx > 0 else None
        if kind in ("U", "M"):
            phones.append(UNK if kind == "U" else "N"); prev_dropped = False; continue
        if kind == "K":
            phones.append("t"); prev_dropped = False
            if trace is not None: trace.append({"unit": raw, "rule": "khanda_ta", "detail": "ৎ -> coda /t/ (no schwa)"})
            continue
        if kind == "H":
            prev_dropped = False
            if is_phon and next_u is not None and next_u[0] == "C" and next_u[1]:
                base = _CONSONANTS[next_u[1][0]][0]; phones.append(base)
                if trace is not None: trace.append({"unit": raw, "rule": "visarga_gemination", "detail": f"ঃ geminates following /{base}/"})
            else:
                phones.append("h")
            continue

        geminated_prev_nasal = dropped_here = False
        if kind == "V":
            v_seq = list(_INDEPENDENT_VOWELS[val])
            if is_phon:
                if val == "অ" and ((next_u is not None and (_has_high(next_u) or _has_ksha_gya(next_u))) or word in _MONO_RAISE_O_WORDS):
                    v_seq = ["o"]
                    if trace is not None: trace.append({"unit": raw, "rule": "vowel_harmony", "detail": "অ -> /o/ before high vowel or ক্ষ/জ্ঞ"})
                elif val == "এ" and is_first and (word in _LOWER_AE_EXACT or word.startswith(_LOWER_AE_PREF3)) and not (next_u is not None and _has_high(next_u)):
                    v_seq = ["E"]
                    if trace is not None: trace.append({"unit": raw, "rule": "ae_lowering", "detail": "এ -> /æ/ (open front lowering)"})
        else:
            cons, force_ae = val, False
            if len(cons) == 1:
                if is_phon and cons[0] == "\u09df" and vsign is not None and phones and phones[-1] in VOWEL_SET:
                    if trace is not None: trace.append({"unit": raw, "rule": "intervocalic_y_hiatus", "detail": "silent intervocalic orthographic য় glide"})
                else:
                    phones.extend(_CONS_EMIT[cons[0]])
            elif not is_phon:
                for c in cons: phones.extend(_CONS_EMIT[c])
            elif ry_special:
                phones.extend(("r", "y")); force_ae = vsign in (None, "\u09be")
                if trace is not None: trace.append({"unit": raw, "rule": "ry_cluster", "detail": "র‍্য -> /r y æ/"})
            elif (spec := _SPECIAL_CONJ.get(cons)) is not None:
                p_init, p_med, sp_nasal, tr_init, tr_med = spec
                phones.extend(p_init if is_first else p_med)
                if sp_nasal: nasal = True
                if is_first and ((cons == ("জ", "ঞ") and vsign == "\u09be") or (cons == ("হ", "য") and vsign in (None, "\u09be"))): force_ae = True
                if trace is not None and (td := (tr_init if is_first else tr_med)): trace.append({"unit": raw, "rule": td[0], "detail": td[1]})
            elif len(cons) == 2 and cons[1] in _PHALA_META and cons[0] != "র":
                c0, ph = cons
                tag, glyph = _PHALA_META[ph]
                if is_first:
                    phones.extend(_CONS_EMIT[c0])
                    if ph == "য" and vsign in (None, "\u09be"):
                        if next_u is not None and _has_high(next_u):
                            vsign = "\u09c7"
                            if trace is not None: trace.append({"unit": raw, "rule": "jophola_initial_raised", "detail": f"initial {c0}্য before high vowel -> /e/"})
                        else:
                            force_ae = True
                            if trace is not None: trace.append({"unit": raw, "rule": "jophola_initial_ae", "detail": f"initial {c0}্য -> /æ/"})
                    elif ph == "ব" and trace is not None:
                        trace.append({"unit": raw, "rule": "bophola_initial", "detail": f"initial {c0}্ব -> silent ব"})
                    elif ph == "ম":
                        nasal = True
                        if trace is not None: trace.append({"unit": raw, "rule": "mophola_initial", "detail": f"initial {c0}্ম -> silent ম + nasalization"})
                elif ph == "ব" and (c0 in _B_PHALA_KEEP_B or (c0 == "দ" and word.startswith("উদ"))):
                    phones.extend(_CONS_EMIT[c0]); phones.append("b")
                elif ph == "ম" and c0 in _M_PHALA_KEEP_M:
                    phones.extend(_CONS_EMIT[c0]); phones.append("m")
                elif prev_u is not None and prev_u[3]:
                    phones.extend(_CONS_EMIT[c0])
                    if ph == "ম": nasal = True
                    if trace is not None: trace.append({"unit": raw, "rule": f"{tag}_post_coda", "detail": f"post-coda {c0}{glyph} -> non-geminate"})
                else:
                    phones.extend(_CONS_GEM[c0])
                    if ph == "ম": nasal = geminated_prev_nasal = True
                    if trace is not None:
                        trace.append({"unit": raw, "rule": f"{tag}_geminate", "detail": f"medial {c0}{glyph} -> geminate /{_CONSONANTS[c0][0] * 2}/{' + nasalization' if ph == 'ম' else ''}"})
            else:
                emit_c = cons
                if len(cons) >= 3 and (cons[-1] == "য" or (cons[-1] == "ব" and cons[-2] not in _B_PHALA_KEEP_B)):
                    if cons[-1] == "য" and is_first and vsign in (None, "\u09be"): force_ae = True
                    emit_c = cons[:-1]
                last_ci = len(emit_c) - 1
                for ci, c in enumerate(emit_c):
                    if ci < last_ci and ((c in ("স", "শ") and emit_c[ci + 1] in _S_DENTAL_FOLLOW) or (c == "স" and emit_c[ci + 1] in _S_STOP_FOLLOW)):
                        phones.append("s")
                    elif ci < last_ci and _CONSONANTS[c][1] and emit_c[ci + 1] not in ("র", "ল"):
                        phones.append(_CONSONANTS[c][0])
                    else:
                        phones.extend(_CONS_EMIT[c])

            v_seq = []
            if hasanta_end: pass
            elif force_ae: v_seq = ["E"]
            elif vsign is not None:
                v_seq = list(_VOWEL_SIGNS[vsign])
                if is_phon and vsign == "\u09c7" and is_first and (word in _LOWER_AE_EXACT or word.startswith(_LOWER_AE_PREF3)) and not (next_u is not None and _has_high(next_u)):
                    v_seq = ["E"]
                    if trace is not None: trace.append({"unit": raw, "rule": "ae_lowering", "detail": "ে -> /æ/ (front-low stem)"})
            elif not is_phon: v_seq = ["O"]
            else:
                drop_schwa = raise_o = False
                if is_last and not is_first:
                    if len(cons) >= 2 or (prev_u is not None and prev_u[0] == "H"):
                        raise_o = True
                        if trace is not None: trace.append({"unit": raw, "rule": "final_schwa_kept_conjunct", "detail": "kept final /o/ after consonant cluster or visarga"})
                    elif cons == ("হ",): raise_o = True
                    elif word in _FINAL_O_WORDS:
                        raise_o = True
                        if trace is not None: trace.append({"unit": raw, "rule": "final_schwa_lexical", "detail": f"kept final /o/ in lexicalized '{word}'"})
                    else:
                        drop_schwa = True
                        if trace is not None:
                            det = "dropped word-final schwa after য়" if (cons == ("\u09df",) and prev_u is not None and prev_u[0] == "C" and prev_u[2] is None) else f"অ-লোপ: dropped word-final schwa on {raw}"
                            trace.append({"unit": raw, "rule": "schwa_deletion_final", "detail": det})
                elif idx == n_units - 2 and not is_first and len(cons) == 1 and cons != ("হ",) and (prev_u is None or prev_u[0] != "H") and next_u[0] == "V" and next_u[1] in ("ও", "ই"):
                    drop_schwa = True
                    if trace is not None: trace.append({"unit": raw, "rule": "schwa_deletion_enclitic", "detail": f"অ-লোপ: dropped schwa before enclitic {next_u[1]}"})
                elif not is_first and not is_last and not prev_dropped and n_units >= 3 and len(cons) == 1 and not prev_u[3] and prev_u[0] in ("V", "C") and next_u[0] == "C" and len(next_u[1]) == 1 and next_u[2] is not None and (
                    (idx == 1 and (prev_u[0] == "V" or prev_u[2] is not None or n_units >= 4 or (next_u[2] in "\u09c7\u09bf\u09cb" and (next_u[1][0] == "ছ" or (cons[0] in "রল\u09dc" and next_u[1][0] in "তবল")))))
                    or (idx >= 2 and not (next_u[2] == "\u09c7" and next_u[1][0] not in "দকছবল" and (idx == n_units - 2 or (idx == n_units - 3 and units[-1][0] == "C" and units[-1][1] == ("র",) and units[-1][2] is None))))
                ):
                    drop_schwa = True
                    if trace is not None: trace.append({"unit": raw, "rule": "schwa_deletion_medial", "detail": f"অ-লোপ: dropped medial schwa in {raw}"})
                if not drop_schwa:
                    if next_u is not None and (_has_high(next_u) or _has_ksha_gya(next_u)):
                        raise_o = True
                        if trace is not None: trace.append({"unit": raw, "rule": "vowel_harmony", "detail": f"স্বরসঙ্গতি: {raw} অ -> /o/ before high vowel/ক্ষ/জ্ঞ"})
                    elif is_first and len(cons) >= 2 and cons[1] == "র":
                        raise_o = True
                        if trace is not None: trace.append({"unit": raw, "rule": "rphola_raise_o", "detail": f"initial র-ফলা raises {raw} অ -> /o/"})
                    elif is_first and word in _MONO_RAISE_O_WORDS:
                        raise_o = True
                        if trace is not None: trace.append({"unit": raw, "rule": "lexical_raise_o", "detail": f"raised অ -> /o/ in '{word}'"})
                    elif not is_first and is_last: raise_o = True
                    v_seq = ["o"] if raise_o else ["O"]
            if is_phon and not v_seq and len(cons) == 1 and _CONSONANTS[cons[0]][1]:
                phones.pop()
                if trace is not None: trace.append({"unit": raw, "rule": "coda_deaspiration", "detail": f"coda deaspiration on {raw}"})
            dropped_here = not v_seq and not hasanta_end

        prev_dropped = dropped_here
        if nasal and v_seq: _nasalize_last(v_seq)
        elif (nasal or geminated_prev_nasal) and not v_seq: _nasalize_last(phones)
        if v_seq:
            closed = next_u is not None and (next_u[0] in ("K", "M") or (next_u[0] == "C" and len(next_u[1]) >= 2))
            for p in v_seq:
                phones.append(p)
                if p in VOWEL_SET: vowel_positions.append((len(phones) - 1, closed))

    weights = [WEIGHT_NONE] * len(phones)
    n_v = len(vowel_positions)
    for syl_i, (v_idx, is_closed) in enumerate(vowel_positions):
        next_v = vowel_positions[syl_i + 1][0] if syl_i + 1 < n_v else len(phones)
        coda = sum(1 for k in range(v_idx + 1, next_v) if phones[k] in _CONS_NO_H)
        weights[v_idx] = WEIGHT_HEAVY if (is_closed or syl_i == 0 or coda >= 2 or (syl_i == n_v - 1 and coda >= 1)) else WEIGHT_LIGHT
    return phones, weights, unknown

@lru_cache(maxsize=65536)
def _word_cached(word: str, mode: str) -> tuple[tuple[str, ...], tuple[int, ...], tuple[int, ...], tuple[str, ...], bool]:
    phones, weights, unknown = _analyze_word(word, mode, None)
    return tuple(phones), tuple(SYMBOL_TO_ID.get(s, _UNK_ID) for s in phones), tuple(weights), tuple(unknown), any(s in PHONE_SET for s in phones)

def word_to_phonemes(word: str, mode: str = "phonological", trace: list[dict] | None = None) -> tuple[list[str], list[int], list[str]]:
    """Convert one normalized Bengali word to ``(phones, weights, unknown)``."""
    if trace is not None: return _analyze_word(word, mode, trace)
    phones, _, weights, unknown, _ = _word_cached(word, mode)
    return list(phones), list(weights), list(unknown)

def phonemize(text: str, mode: str = "phonological") -> Phonemized:
    """Convert Bangla text into model token IDs, prosodic weights, and unknown characters."""
    cleaned = normalize_bangla(text)
    if not cleaned: raise ValueError("nothing to pronounce")
    symbols, ids, weights, unknown, has_phone = [BOS], [_BOS_ID], [WEIGHT_NONE], [], False
    marks_get, marks_id, no_sp, wc = _MARKS_TO_TOKEN.get, _MARKS_TO_ID, _NO_SP_AFTER, _word_cached
    for piece in _PIECE_RE.split(cleaned):
        if not piece: continue
        if piece == " ":
            if symbols[-1] not in no_sp:
                symbols.append(SP); ids.append(_SP_ID); weights.append(WEIGHT_NONE)
        elif (tok := marks_get(piece)) is not None:
            if symbols[-1] == SP: symbols.pop(); ids.pop(); weights.pop()
            if symbols[-1] != tok and symbols[-1] != BOS:
                symbols.append(tok); ids.append(marks_id[piece]); weights.append(WEIGHT_NONE)
        else:
            wp, wi, ww, wu, wh = wc(piece, mode)
            if wu: unknown.extend(wu)
            if wp:
                symbols.extend(wp); ids.extend(wi); weights.extend(ww)
                if wh: has_phone = True
    if symbols[-1] == SP: symbols.pop(); ids.pop(); weights.pop()
    if not has_phone: raise ValueError("nothing to pronounce")
    symbols.append(EOS); ids.append(_EOS_ID); weights.append(WEIGHT_NONE)
    return Phonemized(tuple(symbols), tuple(ids), tuple(weights), tuple(unknown))

def trace_text(text: str) -> dict:
    """Return word-by-word phonological derivation comparing naive vs phonological reading."""
    cleaned = normalize_bangla(text)
    words_out = []
    for piece in _PIECE_RE.split(cleaned):
        if not piece or piece == " " or piece in _MARKS_TO_TOKEN: continue
        events: list[dict] = []
        p_phones, p_weights, p_unk = _analyze_word(piece, "phonological", events)
        n_phones = list(_word_cached(piece, "naive")[0])
        words_out.append({"word": piece, "naive": n_phones, "phonological": p_phones, "weights": p_weights, "changed": p_phones != n_phones, "rules": events, "unknown": p_unk})
    full = phonemize(cleaned, mode="phonological")
    return {"normalized": cleaned, "symbols": list(full.symbols), "weights": list(full.weight), "words": words_out}
