"""Bangla Linguistic Error Anatomy & Phonological Diagnostics Engine (pure Python stdlib)."""

from __future__ import annotations
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib, json, math, re, unicodedata
from pathlib import Path
from typing import Any, Sequence

HASANTA, NUKTA, KHANDA_TA, CHANDRABINDU, ANUSVARA, VISARGA = "\u09cd", "\u09bc", "\u09ce", "\u0981", "\u0982", "\u0983"
ZW_CHARS: frozenset[str] = frozenset({"\u200c", "\u200d"})
_NUKTA_COMPOSE: tuple[tuple[str, str], ...] = (("\u09a1\u09bc", "\u09dc"), ("\u09a2\u09bc", "\u09dd"), ("\u09af\u09bc", "\u09df"))
MATRA_VOWEL_SIGNS: frozenset[str] = frozenset("\u09be\u09bf\u09c0\u09c1\u09c2\u09c3\u09c4\u09c7\u09c8\u09cb\u09cc\u09d7")
INDEPENDENT_VOWELS: frozenset[str] = frozenset("অআইঈউঊঋঌএঐওঔ")
BENGALI_CONSONANTS: frozenset[str] = frozenset("কখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহ\u09dc\u09dd\u09df\u09ce")
BENGALI_DIGITS: frozenset[str] = frozenset("০১২৩৪৫৬৭৮৯")
NUKTA_FLAP_CHARS: frozenset[str] = frozenset({"\u09dc", "\u09dd", "\u09df", NUKTA})
RETROFLEX_STOPS, DENTAL_STOPS, SIBILANTS = frozenset("টঠডঢ"), frozenset("তথদধ"), frozenset("শষস")
NASAL_CHARS: frozenset[str] = frozenset({CHANDRABINDU, ANUSVARA, "ঙ", "ঞ", "ণ", "ন", "ম"})
COMBINING_SIGNS: frozenset[str] = MATRA_VOWEL_SIGNS | frozenset({HASANTA, NUKTA, CHANDRABINDU, ANUSVARA, VISARGA})
STOP_SERIES: tuple[frozenset[str], ...] = (frozenset("কখগঘ"), frozenset("চছজঝ"), frozenset("টঠডঢ"), frozenset("তথদধ"), frozenset("পফবভ"))
ALL_STOPS, ASPIRATED_STOPS, VOICED_STOPS = frozenset().union(*STOP_SERIES), frozenset("খঘছঝঠঢথধফভ"), frozenset("গঘজঝডঢদধবভ")
_PUNCT_CHARS: frozenset[str] = frozenset("।॥.,!?;:'\"()-–/\\|@%…‘’“”[]{}*+~`^=_<>#&$")

LINGUISTIC_CLASSES: tuple[str, ...] = (
    "virama_conjunct", "matra_vowel_sign", "nukta_flap_retroflex", "nasal_chandrabindu",
    "sibilant_merger", "aspiration_voicing", "latin_codeswitch", "whitespace_punct", "other_grapheme",
)
_CLASS_META_TUPLES = (
    ("virama_conjunct", "Conjuncts / Hasanta", "Conjuncts", "যুক্তাক্ষর / ◌্", "Hasanta (U+09CD), khanda-ta (U+09CE), ZWNJ/ZWJ, and consonant cluster breaks/epenthesis"),
    ("matra_vowel_sign", "Matra Vowel Signs", "Matras", "কার (◌া-◌ৌ)", "Dependent vowel signs (U+09BE..U+09CC), including left-rendered i/e/oi-kars and i/ii length"),
    ("nukta_flap_retroflex", "Nukta / Flap / Retroflex", "Nukta/Retroflex", "ড় ঢ় য় র / ট-ত", "Retroflex flaps (ড়/ঢ়), glide য়, alveolar র, and retroflex-vs-dental stop place swaps"),
    ("nasal_chandrabindu", "Nasals / Chandrabindu", "Nasals", "◌ঁ ◌ং ঙ ঞ ণ ন ম", "Vowel nasalization (chandrabindu), anusvara, dental-retroflex nasal merger, and n/l swaps"),
    ("sibilant_merger", "Sibilant Merger", "Sibilants", "শ ষ স", "Bengali three-way sibilant merger (/sh/ for শ/ষ/স) and sibilant-affricate confusions"),
    ("aspiration_voicing", "Aspiration / Voicing", "Asp/Voicing", "ক/খ, গ/ঘ, দ/ধ", "Laryngeal stop/affricate aspiration and voicing contrasts at matched place of articulation"),
    ("latin_codeswitch", "Latin Code-Switch", "Code-Switch", "ASCII / Banglish", "ASCII Latin token corruptions, script leakage, and ASCII-vs-Bengali numeral swaps"),
    ("whitespace_punct", "Whitespace / Punct", "Space/Punct", "শব্দসীমা / । ,", "Word segmentation splits/merges, danda (।), comma, ellipsis, and hyphenation drift"),
    ("other_grapheme", "Other Graphemes", "Other", "স্বরবর্ণ / অন্যান্য", "Independent vowels, non-contrastive Bengali consonant swaps (e.g. জ/য), and digits"),
)
CLASS_METADATA: dict[str, dict[str, str]] = {k: {"label": l, "short_label": sl, "bangla_tag": bt, "description": d} for k, l, sl, bt, d in _CLASS_META_TUPLES}
VOICE_CONTRAST_ORDER: tuple[str, ...] = ("retroflex_flap", "retroflex_d", "retroflex_t", "alveolar_r", "dental_t", "dental_d")
VOICE_CONTRAST_META: dict[str, dict[str, str]] = {
    "retroflex_flap": {"label": "Retroflex Flap", "glyph": "ড়", "ipa": "/ɽ/"},
    "retroflex_d": {"label": "Retroflex Voiced", "glyph": "ড", "ipa": "/ɖ/"},
    "retroflex_t": {"label": "Retroflex Voiceless", "glyph": "ট", "ipa": "/ʈ/"},
    "alveolar_r": {"label": "Alveolar Tap/Trill", "glyph": "র", "ipa": "/r/"},
    "dental_t": {"label": "Dental Voiceless", "glyph": "ত", "ipa": "/t̪/"},
    "dental_d": {"label": "Dental Voiced", "glyph": "দ", "ipa": "/d̪/"},
}
VASHANTOR_REGIONS: tuple[str, ...] = ("Chittagong", "Noakhali", "Sylhet", "Barishal", "Mymensingh")
TELEMETRY_INPUT_REL_PATHS: tuple[str, ...] = (
    "results/telemetry/ear_v1.json", "results/telemetry/live_showcase_v1.json", "results/telemetry/read_v1.json",
    "results/telemetry/sense_v2.json", "results/telemetry/voice_v2.json", "results/telemetry/voice_v2_reeval.json",
)


@dataclass(frozen=True)
class EditOp:
    op: str; ref_token: str; hyp_token: str; ref_idx: int; hyp_idx: int; error_class: str | None = None; in_conjunct: bool = False
    def as_dict(self) -> dict[str, Any]:
        return {"op": self.op, "ref_token": self.ref_token, "hyp_token": self.hyp_token, "ref_idx": self.ref_idx,
                "hyp_idx": self.hyp_idx, "error_class": self.error_class, "in_conjunct": self.in_conjunct}


@dataclass(frozen=True)
class AlignmentResult:
    ref_norm: str; hyp_norm: str; unit: str; distance: int; ref_len: int; hyp_len: int; cer_pct: float; ops: tuple[EditOp, ...]
    class_counts: dict[str, int]; substitutions: int; deletions: int; insertions: int; matches: int
    conjunct_ref_chars: int; conjunct_correct: int; non_conjunct_ref_chars: int; non_conjunct_correct: int


def normalize_bangla_text(text: str, *, collapse_whitespace: bool = True) -> str:
    """Apply canonical Bengali NFC + composed-nukta normalization."""
    if not text: return ""
    out = unicodedata.normalize("NFC", str(text))
    if NUKTA in out:
        for d, c in _NUKTA_COMPOSE: out = out.replace(d, c)
    return re.sub(r"\s+", " ", out).strip() if collapse_whitespace else out


def parse_dialect_output(text: str) -> tuple[str | None, str, str]:
    raw = str(text or "").strip(); m = re.match(r"^\[([^\]]+)\]\s*(.*)$", raw)
    region, rest = (m.group(1).strip(), m.group(2).strip()) if m else (None, raw)
    if " | " in rest: bn, en = rest.split(" | ", 1); return region, bn.strip(), en.strip()
    return region, rest, ""


def is_bengali_char(ch: str) -> bool: return bool(ch) and "\u0980" <= ch <= "\u09ff"
def is_latin_char(ch: str) -> bool: return bool(ch) and (("A" <= ch <= "Z") or ("a" <= ch <= "z"))
def is_ascii_digit(ch: str) -> bool: return bool(ch) and ("0" <= ch <= "9")
def is_ws_or_punct(ch: str) -> bool: return bool(ch) and (ch.isspace() or ch in _PUNCT_CHARS or ch == "\u2014" or unicodedata.category(ch).startswith(("P", "Z")))


def display_bangla_token(token: str) -> str:
    if not token: return "<eps>"
    if token == " ": return "<sp>"
    if len(token) == 1 and token in COMBINING_SIGNS: return "\u25cc" + token
    return ("<ZWNJ>" if token == "\u200c" else "<ZWJ>") if token in ZW_CHARS else token


def segment_bangla_graphemes(text: str, *, normalize: bool = True) -> list[str]:
    """Segment Bengali text into orthographic akshara / grapheme clusters."""
    s = normalize_bangla_text(text) if normalize else str(text)
    if not s: return []
    clusters, i, n = [], 0, len(s)
    while i < n:
        if (ch := s[i]) in BENGALI_CONSONANTS:
            buf = [ch]; i += 1
            if i < n and s[i] == NUKTA: buf.append(s[i]); i += 1
            while i < n:
                if s[i] == HASANTA:
                    buf.append(s[i]); i += 1
                    if i < n and s[i] in ZW_CHARS: buf.append(s[i]); i += 1
                elif s[i] == "\u200d" and i + 1 < n and s[i + 1] == HASANTA:
                    buf.extend((s[i], s[i + 1])); i += 2
                else: break
                if i < n and s[i] in BENGALI_CONSONANTS:
                    buf.append(s[i]); i += 1
                    if i < n and s[i] == NUKTA: buf.append(s[i]); i += 1
                else: break
            while i < n and (s[i] in MATRA_VOWEL_SIGNS or s[i] in {CHANDRABINDU, ANUSVARA, VISARGA} or s[i] in ZW_CHARS):
                buf.append(s[i]); i += 1
            clusters.append("".join(buf))
        elif ch in INDEPENDENT_VOWELS:
            buf = [ch]; i += 1
            while i < n and s[i] in {CHANDRABINDU, ANUSVARA, VISARGA}: buf.append(s[i]); i += 1
            clusters.append("".join(buf))
        else: clusters.append(ch); i += 1
    return clusters


def is_conjunct_position(seq: Sequence[str], idx: int) -> bool:
    if not (0 <= idx < len(seq)): return False
    c = seq[idx]
    if c == HASANTA or c in ZW_CHARS or c == KHANDA_TA: return True
    return c in BENGALI_CONSONANTS and ((idx > 0 and seq[idx - 1] == HASANTA) or (idx + 1 < len(seq) and seq[idx + 1] == HASANTA) or (idx + 2 < len(seq) and seq[idx + 1] == "\u200d" and seq[idx + 2] == HASANTA))


def _same_stop_series(a: str, b: str) -> bool: return any(a in s and b in s for s in STOP_SERIES)


def _token_coarse_category(ch: str) -> str:
    if not ch: return "EMPTY"
    if len(ch) > 1: return "CONJUNCT" if HASANTA in ch else _token_coarse_category(ch[0])
    if ch.isspace(): return "WS"
    if is_ws_or_punct(ch): return "PUNCT"
    if ch == HASANTA or ch in ZW_CHARS: return "VIRAMA"
    if ch in MATRA_VOWEL_SIGNS: return "MATRA"
    if ch in INDEPENDENT_VOWELS: return "VOWEL"
    if ch in BENGALI_CONSONANTS: return "CONS"
    if ch in {CHANDRABINDU, ANUSVARA, VISARGA}: return "SIGN"
    if is_latin_char(ch): return "LATIN"
    return "DIGIT" if (is_ascii_digit(ch) or ch in BENGALI_DIGITS) else "OTHER"


def _sub_tie_cost(a: str, b: str) -> int:
    ca, cb = _token_coarse_category(a), _token_coarse_category(b)
    if ca == cb:
        if (a in SIBILANTS and b in SIBILANTS) or (a in NASAL_CHARS and b in NASAL_CHARS) or (a in RETROFLEX_STOPS and b in DENTAL_STOPS) or (a in DENTAL_STOPS and b in RETROFLEX_STOPS) or _same_stop_series(a, b) or ((a in NUKTA_FLAP_CHARS or b in NUKTA_FLAP_CHARS) and a in BENGALI_CONSONANTS and b in BENGALI_CONSONANTS):
            return 0
        return 1
    if {ca, cb} in ({"WS", "PUNCT"}, {"MATRA", "VOWEL"}): return 2
    for tag, pen in (("WS", 8), ("PUNCT", 7), ("VIRAMA", 6), ("MATRA", 5)):
        if tag in (ca, cb): return pen
    return 4


def classify_bangla_edit(op: str, ref_tok: str, hyp_tok: str, *, ref_seq: Sequence[str] = (), hyp_seq: Sequence[str] = (), ref_idx: int = -1, hyp_idx: int = -1) -> str:
    if op == "EQ": raise ValueError("classify_bangla_edit expects a non-EQ edit operation")
    if len(ref_tok) > 1 or len(hyp_tok) > 1:
        if any(is_latin_char(c) for c in ref_tok + hyp_tok): return "latin_codeswitch"
        if HASANTA in ref_tok or HASANTA in hyp_tok or KHANDA_TA in ref_tok or KHANDA_TA in hyp_tok: return "virama_conjunct"
        if ref_tok and hyp_tok and ref_tok[0] == hyp_tok[0]:
            diff = set(ref_tok[1:]) ^ set(hyp_tok[1:])
            if diff & MATRA_VOWEL_SIGNS: return "matra_vowel_sign"
            if diff & NASAL_CHARS: return "nasal_chandrabindu"
        return classify_bangla_edit(op, ref_tok[:1], hyp_tok[:1])
    rc, hc = ref_tok, hyp_tok
    if is_latin_char(rc) or is_latin_char(hc) or (is_ascii_digit(rc) and hc in BENGALI_DIGITS) or (is_ascii_digit(hc) and rc in BENGALI_DIGITS) or (op == "DEL" and is_ascii_digit(rc)) or (op == "INS" and is_ascii_digit(hc)):
        return "latin_codeswitch"
    if (op == "DEL" and is_ws_or_punct(rc)) or (op == "INS" and is_ws_or_punct(hc)) or (op == "SUB" and is_ws_or_punct(rc) and is_ws_or_punct(hc)):
        return "whitespace_punct"
    if rc in (HASANTA, KHANDA_TA) or hc in (HASANTA, KHANDA_TA) or rc in ZW_CHARS or hc in ZW_CHARS: return "virama_conjunct"
    if rc in MATRA_VOWEL_SIGNS or hc in MATRA_VOWEL_SIGNS: return "matra_vowel_sign"
    if op == "SUB":
        if (rc in SIBILANTS and hc in SIBILANTS) or (rc in SIBILANTS and hc in {"চ", "ছ"}) or (hc in SIBILANTS and rc in {"চ", "ছ"}): return "sibilant_merger"
        if (rc in RETROFLEX_STOPS and hc in DENTAL_STOPS) or (rc in DENTAL_STOPS and hc in RETROFLEX_STOPS) or rc in NUKTA_FLAP_CHARS or hc in NUKTA_FLAP_CHARS or (rc == "র" and hc in (RETROFLEX_STOPS | DENTAL_STOPS | {"ল", "য"})) or (hc == "র" and rc in (RETROFLEX_STOPS | DENTAL_STOPS | {"ল", "য"})):
            return "nukta_flap_retroflex"
        if _same_stop_series(rc, hc): return "aspiration_voicing"
        if rc in NASAL_CHARS or hc in NASAL_CHARS: return "nasal_chandrabindu"
        if rc in SIBILANTS or hc in SIBILANTS: return "sibilant_merger"
        if (rc in ASPIRATED_STOPS and hc in ASPIRATED_STOPS) or (rc in ASPIRATED_STOPS and hc == "হ") or (hc in ASPIRATED_STOPS and rc == "হ"): return "aspiration_voicing"
        if is_ws_or_punct(rc) or is_ws_or_punct(hc): return "whitespace_punct"
        if (ref_seq and is_conjunct_position(ref_seq, ref_idx)) or (hyp_seq and is_conjunct_position(hyp_seq, hyp_idx)): return "virama_conjunct"
        if rc == "র" or hc == "র" or rc in RETROFLEX_STOPS or hc in RETROFLEX_STOPS: return "nukta_flap_retroflex"
        return "other_grapheme"
    ch = rc if op == "DEL" else hc
    if (bool(ref_seq) and is_conjunct_position(ref_seq, ref_idx)) if op == "DEL" else (bool(hyp_seq) and is_conjunct_position(hyp_seq, hyp_idx)):
        return "virama_conjunct"
    if ch in NUKTA_FLAP_CHARS or ch in RETROFLEX_STOPS or ch == "র": return "nukta_flap_retroflex"
    if ch in NASAL_CHARS: return "nasal_chandrabindu"
    if ch in SIBILANTS: return "sibilant_merger"
    return "aspiration_voicing" if ch in ASPIRATED_STOPS else "other_grapheme"


def align_bangla_sequences(ref: str, hyp: str, *, unit: str = "char", normalize: bool = True) -> AlignmentResult:
    if unit not in ("char", "grapheme"): raise ValueError(f"Unsupported alignment unit {unit!r}; expected 'char' or 'grapheme'")
    rn, hn = normalize_bangla_text(ref) if normalize else str(ref), normalize_bangla_text(hyp) if normalize else str(hyp)
    rseq, hseq = (list(rn), list(hn)) if unit == "char" else (segment_bangla_graphemes(rn, normalize=False), segment_bangla_graphemes(hn, normalize=False))
    n, m = len(rseq), len(hseq)
    dp = [[(10**9, 10**9)] * (m + 1) for _ in range(n + 1)]; bt = [[0] * (m + 1) for _ in range(n + 1)]; dp[0][0] = (0, 0)
    for i in range(1, n + 1): dp[i][0], bt[i][0] = (i, i * 2), 1
    for j in range(1, m + 1): dp[0][j], bt[0][j] = (j, j * 2), 2
    for i in range(1, n + 1):
        rt, dp_p, dp_c, bt_c = rseq[i - 1], dp[i - 1], dp[i], bt[i]
        for j in range(1, m + 1):
            ht = hseq[j - 1]
            c_diag = dp_p[j - 1] if rt == ht else (dp_p[j - 1][0] + 1, dp_p[j - 1][1] + _sub_tie_cost(rt, ht))
            c_del, c_ins = (dp_p[j][0] + 1, dp_p[j][1] + 2), (dp_c[j - 1][0] + 1, dp_c[j - 1][1] + 2)
            best, code = c_diag, 0
            if c_del < best: best, code = c_del, 1
            if c_ins < best: best, code = c_ins, 2
            dp_c[j], bt_c[j] = best, code
    raw_ops, i, j = [], n, m
    while i > 0 or j > 0:
        if (code := bt[i][j]) == 0: rt, ht = rseq[i - 1], hseq[j - 1]; raw_ops.append(("EQ" if rt == ht else "SUB", rt, ht, i - 1, j - 1)); i -= 1; j -= 1
        elif code == 1: raw_ops.append(("DEL", rseq[i - 1], "", i - 1, j)); i -= 1
        else: raw_ops.append(("INS", "", hseq[j - 1], i, j - 1)); j -= 1
    raw_ops.reverse()
    cc, ops = {k: 0 for k in LINGUISTIC_CLASSES}, []
    subs = dels = ins = eqs = conj_ref = conj_ok = nconj_ref = nconj_ok = 0
    for opn, rt, ht, ri, hi in raw_ops:
        icr = (is_conjunct_position(rseq, ri) if unit == "char" else (HASANTA in rt or KHANDA_TA in rt)) if opn in ("EQ", "SUB", "DEL") else False
        ich = (is_conjunct_position(hseq, hi) if unit == "char" else (HASANTA in ht or KHANDA_TA in ht)) if opn in ("SUB", "INS") else False
        if opn in ("EQ", "SUB", "DEL"):
            if icr: conj_ref += 1; conj_ok += int(opn == "EQ")
            else: nconj_ref += 1; nconj_ok += int(opn == "EQ")
        if opn == "EQ": eqs += 1; ops.append(EditOp("EQ", rt, ht, ri, hi, None, icr))
        else:
            if opn == "SUB": subs += 1
            elif opn == "DEL": dels += 1
            else: ins += 1
            ec = classify_bangla_edit(opn, rt, ht, ref_seq=rseq if unit == "char" else (), hyp_seq=hseq if unit == "char" else (), ref_idx=ri, hyp_idx=hi)
            cc[ec] += 1; ops.append(EditOp(opn, rt, ht, ri, hi, ec, icr or ich))
    dist = dp[n][m][0]
    cer = 0.0 if n == 0 and m == 0 else (100.0 if n == 0 else round(100.0 * dist / n, 2))
    return AlignmentResult(rn, hn, unit, dist, n, m, cer, tuple(ops), cc, subs, dels, ins, eqs, conj_ref, conj_ok, nconj_ref, nconj_ok)


def _extract_word_context(text: str, char_idx: int) -> str:
    if not text or not (0 <= char_idx < len(text)): return ""
    strip_c = ",.;:?!।\"'()[]"
    if text[char_idx].isspace():
        le = char_idx
        while le > 0 and text[le - 1].isspace(): le -= 1
        ls = le
        while ls > 0 and not text[ls - 1].isspace(): ls -= 1
        rs = char_idx
        while rs < len(text) and text[rs].isspace(): rs += 1
        re_ = rs
        while re_ < len(text) and not text[re_].isspace(): re_ += 1
        return f"{text[ls:le].strip(strip_c)} {text[rs:re_].strip(strip_c)}".strip()
    lo, hi = char_idx, char_idx + 1
    while lo > 0 and not text[lo - 1].isspace(): lo -= 1
    while hi < len(text) and not text[hi].isspace(): hi += 1
    return text[lo:hi].strip(strip_c)


def _pct(num: int | float, den: int | float, digits: int = 2) -> float: return 0.0 if den <= 0 else round(100.0 * float(num) / float(den), digits)


def analyze_corpus(pairs: Sequence[tuple[str, str]], *, name: str = "", modality: str = "", source: str = "", top_k: int = 15, max_highlights: int = 6) -> dict[str, Any]:
    cc, sub_c, sub_ex, del_c, ins_c, hls = {k: 0 for k in LINGUISTIC_CLASSES}, Counter(), defaultdict(list), Counter(), Counter(), []
    trc = thc = te = ts = td = ti = em = cref = cok = ncref = ncok = trg = tge = 0
    for idx, (rr, hr) in enumerate(pairs):
        al, gal = align_bangla_sequences(rr, hr, unit="char", normalize=True), align_bangla_sequences(rr, hr, unit="grapheme", normalize=True)
        trc += al.ref_len; thc += al.hyp_len; te += al.distance; ts += al.substitutions; td += al.deletions; ti += al.insertions
        if al.distance == 0: em += 1
        cref += al.conjunct_ref_chars; cok += al.conjunct_correct; ncref += al.non_conjunct_ref_chars; ncok += al.non_conjunct_correct
        trg += gal.ref_len; tge += gal.distance
        for k, v in al.class_counts.items(): cc[k] += v
        wps: list[str] = []
        for op in al.ops:
            if op.op == "SUB" and op.error_class is not None:
                key = (op.ref_token, op.hyp_token, op.error_class); sub_c[key] += 1
                rw, hw = _extract_word_context(al.ref_norm, op.ref_idx), _extract_word_context(al.hyp_norm, op.hyp_idx)
                if rw and hw and rw != hw:
                    ps = f"{rw} -> {hw}"
                    if ps not in sub_ex[key] and len(sub_ex[key]) < 3: sub_ex[key].append(ps)
                    if ps not in wps and len(wps) < 4: wps.append(ps)
            elif op.op == "DEL" and op.error_class is not None:
                del_c[(op.ref_token, op.error_class)] += 1
                rw, hw = _extract_word_context(al.ref_norm, op.ref_idx), _extract_word_context(al.hyp_norm, min(op.hyp_idx, max(0, len(al.hyp_norm) - 1)))
                if rw and hw and rw != hw and (ps := f"{rw} -> {hw}") not in wps and len(wps) < 4: wps.append(ps)
            elif op.op == "INS" and op.error_class is not None: ins_c[(op.hyp_token, op.error_class)] += 1
        if al.distance > 0:
            dom = max(LINGUISTIC_CLASSES, key=lambda c: (al.class_counts[c], -LINGUISTIC_CLASSES.index(c)))
            hls.append({"index": idx, "ref": al.ref_norm, "hyp": al.hyp_norm, "edits": al.distance, "ref_chars": al.ref_len,
                        "cer_pct": al.cer_pct, "dominant_class": dom, "class_counts": {k: v for k, v in al.class_counts.items() if v > 0}, "word_diffs": wps})
    ca, nca = (_pct(cok, cref) if cref > 0 else 100.0), (_pct(ncok, ncref) if ncref > 0 else 100.0)
    def _unary(cnts: Counter[tuple[str, str]], tot: int, key: str) -> list[dict[str, Any]]:
        return [{"char": c, "display": display_bangla_token(c), "codepoint": f"U+{ord(c):04X}" if len(c) == 1 else "", "error_class": ec, "count": int(n), key: _pct(n, tot)}
                for (c, ec), n in sorted(cnts.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))[: min(10, top_k)]]
    top_c = [{"ref": r, "hyp": h, "display_ref": display_bangla_token(r), "display_hyp": display_bangla_token(h),
              "ref_codepoint": f"U+{ord(r):04X}" if len(r) == 1 else "", "hyp_codepoint": f"U+{ord(h):04X}" if len(h) == 1 else "",
              "error_class": ec, "count": int(c), "share_of_subs_pct": _pct(c, ts), "examples": sub_ex[(r, h, ec)]}
             for (r, h, ec), c in sorted(sub_c.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1], kv[0][2]))[:top_k]]
    hls_s = sorted(hls, key=lambda h: (0 if 1.0 <= h["cer_pct"] <= 45.0 else 1, -len(h["word_diffs"]), -h["edits"], h["index"]))
    return {
        "name": name, "modality": modality, "source": source, "n_pairs": len(pairs), "exact_matches": em, "exact_match_pct": _pct(em, len(pairs)),
        "ref_chars": trc, "hyp_chars": thc, "total_edits": te, "substitutions": ts, "deletions": td, "insertions": ti, "sample_cer_pct": _pct(te, trc),
        "grapheme_stats": {"ref_graphemes": trg, "grapheme_edits": tge, "grapheme_error_rate_pct": _pct(tge, trg)},
        "conjunct_stats": {"conjunct_ref_chars": cref, "conjunct_correct": cok, "conjunct_accuracy_pct": ca, "non_conjunct_ref_chars": ncref,
                           "non_conjunct_correct": ncok, "non_conjunct_accuracy_pct": nca, "conjunct_penalty_pp": round(ca - nca, 2) if cref > 0 and ncref > 0 else 0.0},
        "class_counts": cc, "class_shares_pct": {k: _pct(cc[k], te) for k in LINGUISTIC_CLASSES},
        "top_confusions": top_c, "top_deletions": _unary(del_c, td, "share_of_dels_pct"), "top_insertions": _unary(ins_c, ti, "share_of_ins_pct"),
        "sample_error_highlights": hls_s[:max_highlights],
    }


def rank_linguistic_vulnerabilities(class_counts: dict[str, int]) -> list[dict[str, Any]]:
    tot = sum(int(class_counts.get(k, 0)) for k in LINGUISTIC_CLASSES)
    ranked = sorted(LINGUISTIC_CLASSES, key=lambda k: (-int(class_counts.get(k, 0)), LINGUISTIC_CLASSES.index(k)))
    return [{"rank": ri, "class_id": k, "label": CLASS_METADATA[k]["label"], "short_label": CLASS_METADATA[k]["short_label"],
             "bangla_tag": CLASS_METADATA[k]["bangla_tag"], "edits": int(class_counts.get(k, 0)), "share_pct": _pct(int(class_counts.get(k, 0)), tot),
             "description": CLASS_METADATA[k]["description"]} for ri, k in enumerate(ranked, 1)]


def analyze_live_sense_probes(probes: Sequence[dict[str, Any]]) -> dict[str, Any]:
    rows, nfcv, dtot, dmatch, reps = [], 0, 0, 0, []
    for p in probes:
        pid, mode, src, out = str(p.get("id") or ""), str(p.get("mode") or ""), str(p.get("src") or ""), str(p.get("output") or "")
        isnfc = bool(p.get("valid_nfc", unicodedata.normalize("NFC", out) == out)); nfcv += int(isnfc)
        toks = out.split(); maxr = run = 1 if toks else 0
        for idx in range(1, len(toks)):
            run = (run + 1) if toks[idx] == toks[idx - 1] else 1
            if run > maxr: maxr = run
        if loop := maxr >= 3: reps.append(pid)
        ereg, (preg, bnp, enp) = p.get("region"), parse_dialect_output(out) if mode == "<dialect>" else (None, out, "")
        rmatch = None
        if mode == "<dialect>" and ereg:
            dtot += 1; rmatch = str(preg) == str(ereg); dmatch += int(rmatch)
        rows.append({"id": pid, "mode": mode, "tag": str(p.get("tag") or ""), "src": src, "output": out, "valid_nfc": isnfc,
                     "bengali_chars": sum(1 for c in out if is_bengali_char(c)), "latin_chars": sum(1 for c in out if is_latin_char(c)),
                     "virama_count": out.count(HASANTA), "max_consecutive_token_repeat": maxr, "repetition_loop_detected": loop,
                     "expected_region": ereg, "predicted_region": preg, "region_match": rmatch,
                     "bangla_body": bnp if mode == "<dialect>" else None, "english_gloss": enp if mode == "<dialect>" else None,
                     "latency_ms": float(p.get("latency_ms", 0.0)), "tokens_per_sec": float(p.get("tokens_per_sec", 0.0))})
    return {"source": "results/telemetry/live_showcase_v1.json#sense.probes", "total_probes": len(rows), "nfc_valid_count": nfcv,
            "nfc_valid_pct": _pct(nfcv, len(rows)), "dialect_probes_total": dtot, "dialect_region_matched": dmatch,
            "dialect_region_accuracy_pct": _pct(dmatch, dtot), "repetition_loop_probe_ids": reps, "probes": rows}


def extract_voice_phonological_diagnostics(voice_v2: dict[str, Any], voice_v2_reeval: dict[str, Any], voice_summary: dict[str, Any] | None = None) -> dict[str, Any]:
    untr, whisp = voice_v2_reeval.get("bangla_asr_untruncated") or {}, voice_v2_reeval.get("whisper_turbo_untruncated") or {}
    hov, lov, pov = (untr.get("human_studio_ref") or {}).get("overall") or {}, (untr.get("lite_v2_safe_int8") or {}).get("overall") or {}, (untr.get("pro_a_safe_int8") or {}).get("overall") or {}
    wpov, whov = (whisp.get("pro_a_safe_int8") or {}).get("overall") or {}, (whisp.get("human_studio_ref") or {}).get("overall") or {}
    les = voice_v2.get("lesion_sweep") or {}; abls = les.get("ablations") or {}
    lbase, lenc, lac = (les.get("baseline") or {}).get("contrast_accuracy_pct") or {}, (abls.get("mute_encoder_attentions") or {}).get("contrast_accuracy_pct") or {}, (abls.get("mute_acoustic_1_to_3_conv_ffn") or {}).get("contrast_accuracy_pct") or {}
    ctbl = []
    for k in VOICE_CONTRAST_ORDER:
        m = VOICE_CONTRAST_META[k]; h_a, p_a, bl = float((hov.get("contrast_accuracy_pct") or {}).get(k, 0.0)), float((pov.get("contrast_accuracy_pct") or {}).get(k, 0.0)), float(lbase.get(k, 0.0))
        ctbl.append({"contrast_id": k, "label": m["label"], "glyph": m["glyph"], "ipa": m["ipa"], "n_tokens": int((pov.get("contrast_counts") or {}).get(k, 0)),
                     "pro_safe_int8_pct": p_a, "lite_safe_int8_pct": float((lov.get("contrast_accuracy_pct") or {}).get(k, 0.0)), "human_studio_ref_pct": h_a,
                     "pro_minus_human_pp": round(p_a - h_a, 2), "whisper_pro_pct": float((wpov.get("contrast_accuracy_pct") or {}).get(k, 0.0)),
                     "whisper_human_pct": float((whov.get("contrast_accuracy_pct") or {}).get(k, 0.0)),
                     "lesion_mute_encoder_attn_delta_pp": round(float(lenc.get(k, 0.0)) - bl, 2) if k in lenc and k in lbase else None,
                     "lesion_mute_acoustic_conv_delta_pp": round(float(lac.get(k, 0.0)) - bl, 2) if k in lac and k in lbase else None})
    bloc = {}
    for loc in ("bn-IN", "bn-BD"):
        pl, hl = ((untr.get("pro_a_safe_int8") or {}).get("by_locale") or {}).get(loc) or {}, ((untr.get("human_studio_ref") or {}).get("by_locale") or {}).get(loc) or {}
        bloc[loc] = {"n_sentences": int(pl.get("n_sentences", 0)), "pro_per_pct": float(pl.get("per_pct", 0.0)), "human_per_pct": float(hl.get("per_pct", 0.0)),
                     "pro_retroflex_flap_pct": float((pl.get("contrast_accuracy_pct") or {}).get("retroflex_flap", 0.0)),
                     "human_retroflex_flap_pct": float((hl.get("contrast_accuracy_pct") or {}).get("retroflex_flap", 0.0)),
                     "pro_retroflex_d_pct": float((pl.get("contrast_accuracy_pct") or {}).get("retroflex_d", 0.0)),
                     "pro_dental_d_pct": float((pl.get("contrast_accuracy_pct") or {}).get("dental_d", 0.0))}
    tc = {sk: analyze_corpus([(str(x["ref"]), str(x["hyp"])) for x in (untr.get(sk) or {}).get("sample_transcripts") or []],
                             name=f"voice_reeval_bangla_asr:{sk}", modality="voice", source=f"results/telemetry/voice_v2_reeval.json#bangla_asr_untruncated.{sk}.sample_transcripts", top_k=10, max_highlights=4)
          for sk in ("pro_a_safe_int8", "lite_v2_safe_int8", "human_studio_ref")}
    hcc = []
    if isinstance(voice_summary, dict) and isinstance(pc := voice_summary.get("phoneme_confusion"), dict):
        lbls, mat = list(pc.get("labels") or []), pc.get("matrix") or []
        for i, row in enumerate(mat[: len(lbls)]):
            if (rtot := sum(int(v) for v in row)) <= 0: continue
            for j, val in enumerate(row[: len(lbls)]):
                if i != j and int(val) > 0: hcc.append({"ref_phone": lbls[i], "hyp_phone": lbls[j], "count": int(val), "row_total": rtot, "row_error_pct": _pct(int(val), rtot)})
        hcc.sort(key=lambda r: (-r["count"], -r["row_error_pct"], r["ref_phone"]))
    return {"source": "results/telemetry/voice_v2_reeval.json & results/telemetry/voice_v2.json", "n_sentences": int(pov.get("n_sentences", 0)),
            "total_contrast_tokens": sum(c["n_tokens"] for c in ctbl),
            "overall_per_pct": {"pro_a_safe_int8": float(pov.get("per_pct", 0.0)), "lite_v2_safe_int8": float(lov.get("per_pct", 0.0)),
                                "human_studio_ref": float(hov.get("per_pct", 0.0)), "whisper_pro_a_safe_int8": float(wpov.get("per_pct", 0.0))},
            "contrasts": ctbl, "by_locale": bloc, "lesion_sweep_n": int(les.get("n_sentences", 0)),
            "bangla_asr_transcript_anatomy": tc, "v03_hard_contrast_top_confusions": hcc[:10]}


def extract_sense_dialect_diagnostics(sense_v2: dict[str, Any]) -> dict[str, Any]:
    bm = sense_v2.get("benchmarks") or {}; vbn, vbl = bm.get("vashantor_dialect_bn") or {}, bm.get("vashantor_dialect_bl") or {}
    vb4 = ((sense_v2.get("advanced_ablations") or {}).get("beam_search_eval") or {}).get("vashantor_dialect_bn_beam4") or {}
    loop2, regs = sense_v2.get("loop2_region_per_region_pct") or {}, []
    for reg in VASHANTOR_REGIONS:
        rbn, rbl, rb4 = (vbn.get("by_region") or {}).get(reg) or {}, (vbl.get("by_region") or {}).get(reg) or {}, (vb4.get("by_region") or {}).get(reg) or {}
        bc, lc = float(rbn.get("cer_pct", 0.0)), float(rbl.get("cer_pct", 0.0))
        regs.append({"region": reg, "n_bn": int(rbn.get("n", 0)), "bn_cer_pct": bc, "bn_beam4_cer_pct": float(rb4.get("cer_pct", 0.0)),
                     "bn_wer_pct": float(rbn.get("wer_pct", 0.0)), "bn_chrf2": float(rbn.get("chrf2", 0.0)), "bl_cer_pct": lc,
                     "bl_wer_pct": float(rbl.get("wer_pct", 0.0)), "romanization_penalty_pp": round(lc - bc, 2),
                     "region_acc_bn_pct": float(rbn.get("region_acc_pct", 0.0)), "region_acc_bl_pct": float(rbl.get("region_acc_pct", 0.0)), "loop2_probe_acc_pct": float(loop2.get(reg, 0.0))})
    regs.sort(key=lambda r: (-r["bn_cer_pct"], r["region"]))
    nm = sense_v2.get("new_modes_v2_benchmarks") or {}
    specs = (("<bn> BanglaTLit", bm.get("banglatlit_bn")), ("<bn> Aksharantar", bm.get("aksharantar_bn")), ("<mix> Code-Mix", bm.get("code_mix")),
             ("<fix> ASR/OCR Fix", bm.get("asr_fix")), ("<dialect> Vashantor BN", vbn), ("<dialect> Vashantor BL", vbl),
             ("<punct> Punctuation", nm.get("<punct>")), ("<norm> Spoken Norm", nm.get("<norm>")), ("<register> Register", nm.get("<register>")),
             ("<en> Bangla->EN", nm.get("<en>")), ("<roman> Romanize", nm.get("<roman>")), ("<g2p> Neural G2P", nm.get("<g2p>")))
    mrows = [{"task": lbl, "n": int(b.get("n", 0)), "cer_pct": float(b.get("cer_pct", 0.0)), "wer_pct": float(b.get("wer_pct", 0.0)),
              "exact_pct": float(b.get("exact_pct", 0.0)), "chrf2": float(b.get("chrf2", 0.0))} for lbl, b in specs if isinstance(b, dict) and b]
    return {"source": "results/telemetry/sense_v2.json", "overall_vashantor_bn_cer_pct": float(vbn.get("cer_pct", 0.0)),
            "overall_vashantor_bl_cer_pct": float(vbl.get("cer_pct", 0.0)), "overall_region_acc_bn_pct": float(vbn.get("region_acc_pct", 0.0)),
            "loop2_overall_region_acc_pct": float(sense_v2.get("loop2_region_id_acc_pct", 0.0)), "by_region": regs, "ten_mode_summary": mrows}


def extract_read_ocr_diagnostics(read_v1: dict[str, Any]) -> dict[str, Any]:
    fp, i8, tess, rows = read_v1.get("benchmarks_fp32") or {}, read_v1.get("benchmarks_int8") or {}, read_v1.get("tesseract_ben_baseline") or {}, []
    for sp in ("ui_screenshots", "printed_multifont", "bengali_ocr_synthetic_test", "wild_camera_printed", "bn_htrd_handwritten"):
        fb, ib, tb = fp.get(sp) or {}, i8.get(sp) or {}, tess.get(sp) or {}
        ims, tms, icer, tcer = float(ib.get("ms_per_line_1t", 0.0)), float(tb.get("ms_per_line", 0.0)), float(ib.get("cer_pct", 0.0)), float(tb.get("cer_pct", 0.0))
        rows.append({"split": sp, "n": int(ib.get("n", fb.get("n", 0))), "fp32_cer_pct": float(fb.get("cer_pct", 0.0)), "int8_cer_pct": icer,
                     "int8_exact_pct": float(ib.get("exact_pct", 0.0)), "tesseract_cer_pct": tcer, "tesseract_exact_pct": float(tb.get("exact_pct", 0.0)),
                     "cer_reduction_vs_tesseract_pp": round(icer - tcer, 2), "int8_ms_per_line": ims, "tesseract_ms_per_line": tms,
                     "speedup_x": round(tms / ims, 2) if ims > 0 else 0.0})
    return {"source": "results/telemetry/read_v1.json", "experiment_id": str(read_v1.get("experiment_id") or ""),
            "total_mb": float((read_v1.get("onnx_export") or {}).get("total_mb", 0.0)), "splits": rows}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""): h.update(ch)
    return h.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file(): raise FileNotFoundError(f"Required committed telemetry artifact missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _sanitize_finite(obj: Any) -> Any:
    if isinstance(obj, float):
        if not math.isfinite(obj): raise ValueError(f"Non-finite float encountered in report payload: {obj!r}")
        return obj
    if isinstance(obj, dict): return {str(k): _sanitize_finite(v) for k, v in obj.items()}
    return [_sanitize_finite(v) for v in obj] if isinstance(obj, (list, tuple)) else obj


def build_bangla_error_anatomy_report(repo_root: Path | str) -> dict[str, Any]:
    root = Path(repo_root); tdir = root / "results" / "telemetry"; prov = {}
    for rel in sorted(TELEMETRY_INPUT_REL_PATHS):
        if not (p := root / rel).is_file(): raise FileNotFoundError(f"Expected committed telemetry input missing: {rel}")
        prov[rel] = {"bytes": p.stat().st_size, "sha256": _sha256_file(p)}
    ear_v1, live, read_v1, sense_v2, voice_v2, voice_reeval = [_load_json(tdir / fn) for fn in ("ear_v1.json", "live_showcase_v1.json", "read_v1.json", "sense_v2.json", "voice_v2.json", "voice_v2_reeval.json")]
    voice_summary = _load_json(vs_p) if (vs_p := root / "results" / "voice_summary.json").is_file() else None
    specs = [
        ("ear_subakko_bd", "ear", "results/telemetry/ear_v1.json#benchmarks_fp32_beam8.subakko_bd_test.examples", [(str(x["ref"]), str(x["hyp"])) for x in ear_v1["benchmarks_fp32_beam8"]["subakko_bd_test"]["examples"]]),
        ("ear_indictts_in", "ear", "results/telemetry/ear_v1.json#benchmarks_fp32_beam8.indictts_in_test.examples", [(str(x["ref"]), str(x["hyp"])) for x in ear_v1["benchmarks_fp32_beam8"]["indictts_in_test"]["examples"]]),
        ("ear_fleurs_bn", "ear", "results/telemetry/ear_v1.json#benchmarks_fp32_beam8.fleurs_bn_test.examples", [(str(x["ref"]), str(x["hyp"])) for x in ear_v1["benchmarks_fp32_beam8"]["fleurs_bn_test"]["examples"]]),
        ("live_voice_to_ear", "ear", "results/telemetry/live_showcase_v1.json#ear.voice_to_ear_roundtrip", [(str(x["ref"]), str(x["beam8"])) for x in live["ear"]["voice_to_ear_roundtrip"]]),
        *[("read_" + k, "read", f"results/telemetry/read_v1.json#benchmarks_fp32.{src_k}.examples", [(str(x["ref"]), str(x["hyp"])) for x in read_v1["benchmarks_fp32"][src_k]["examples"]])
          for k, src_k in (("ui_screenshots", "ui_screenshots"), ("printed_multifont", "printed_multifont"), ("synthetic_test", "bengali_ocr_synthetic_test"), ("wild_camera", "wild_camera_printed"), ("bn_htrd_handwritten", "bn_htrd_handwritten"))],
        ("live_read_ocr_specimens", "read", "results/telemetry/live_showcase_v1.json#read.samples", [(str(x["ground_truth"]), str(x["pred_final"])) for x in live["read"]["samples"]]),
        *[(f"sense_{k}", "sense", f"results/telemetry/sense_v2.json#benchmarks.{k}.examples", [(str(x["ref"]), str(x["hyp"])) for x in sense_v2["benchmarks"][k]["examples"]]) for k in ("banglatlit_bn", "aksharantar_bn", "code_mix", "asr_fix")],
        *[("sense_" + sk.replace("dialect_", ""), "sense", f"results/telemetry/sense_v2.json#benchmarks.{sk}.examples", [(parse_dialect_output(str(x["ref"]))[1], parse_dialect_output(str(x["hyp"]))[1]) for x in sense_v2["benchmarks"][sk]["examples"]]) for sk in ("vashantor_dialect_bn", "vashantor_dialect_bl")],
        ("voice_pro_asr_reeval", "voice", "results/telemetry/voice_v2_reeval.json#bangla_asr_untruncated.pro_a_safe_int8.sample_transcripts", [(str(x["ref"]), str(x["hyp"])) for x in voice_reeval["bangla_asr_untruncated"]["pro_a_safe_int8"]["sample_transcripts"]]),
    ]
    per_split, by_mod_p, all_p = {}, defaultdict(list), []
    for sid, mod, src, pairs in specs:
        per_split[sid] = analyze_corpus(pairs, name=sid, modality=mod, source=src, top_k=12); by_mod_p[mod].extend(pairs); all_p.extend(pairs)
    by_mod = {m: analyze_corpus(by_mod_p[m], name=f"modality_{m}", modality=m, source=f"Primary committed {m} examples", top_k=15) for m in ("ear", "read", "sense", "voice")}
    agg = analyze_corpus(all_p, name="all_modalities_primary", modality="all", source="Non-overlapping primary corpus across Ear v1.3, Read v2.1, Sense v2.0, Voice v2.0 & Live Showcase", top_k=20, max_highlights=10)
    vuln = rank_linguistic_vulnerabilities(agg["class_counts"])
    mod_vuln = {m: rank_linguistic_vulnerabilities(by_mod[m]["class_counts"]) for m in ("ear", "read", "sense", "voice")}
    ear_abl = {lbl: analyze_corpus([p for sp in ("subakko_bd_test", "indictts_in_test", "fleurs_bn_test") for p in [(str(x["ref"]), str(x["hyp"])) for x in ear_v1[ak][sp]["examples"]]], name=lbl, modality="ear", source=f"results/telemetry/ear_v1.json#{ak}", top_k=10, max_highlights=4)
               for ak, lbl in (("benchmarks_streaming_int8", "streaming_int8_greedy"), ("benchmarks_streaming_int8_beam8", "streaming_int8_beam8"), ("benchmarks_streaming_int8_beam8_lm", "streaming_int8_beam8_lm"))}
    r_tot = r_id = e_tot = e_id = 0
    for sp in ("ui_screenshots", "printed_multifont", "bengali_ocr_synthetic_test", "wild_camera_printed", "bn_htrd_handwritten"):
        for a, b in zip(read_v1["benchmarks_fp32"][sp]["examples"], read_v1["benchmarks_int8"][sp]["examples"]):
            r_tot += 1; r_id += int(normalize_bangla_text(a["hyp"]) == normalize_bangla_text(b["hyp"]))
    for sp in ("subakko_bd_test", "indictts_in_test", "fleurs_bn_test"):
        for a, b in zip(ear_v1["benchmarks_fp32_beam8"][sp]["examples"], ear_v1["benchmarks_streaming_int8_beam8"][sp]["examples"]):
            e_tot += 1; e_id += int(normalize_bangla_text(a["hyp"]) == normalize_bangla_text(b["hyp"]))
    v_diag, s_diag, r_diag, l_audit = extract_voice_phonological_diagnostics(voice_v2, voice_reeval, voice_summary), extract_sense_dialect_diagnostics(sense_v2), extract_read_ocr_diagnostics(read_v1), analyze_live_sense_probes(live["sense"]["probes"])
    top_v, conj_v = vuln[0], next(v for v in vuln if v["class_id"] == "virama_conjunct")
    hc, hd, ed = min(v_diag["contrasts"], key=lambda c: c["pro_safe_int8_pct"]), s_diag["by_region"][0], s_diag["by_region"][-1]
    return _sanitize_finite({
        "schema_version": 1, "generator": "scripts/run_bangla_error_anatomy.py", "normalization": "Unicode NFC + composed Bengali nukta (U+09DC/U+09DD/U+09DF)",
        "linguistic_taxonomy": {k: CLASS_METADATA[k] for k in LINGUISTIC_CLASSES}, "input_provenance": prov,
        "headline": {"total_primary_pairs": agg["n_pairs"], "total_ref_chars": agg["ref_chars"], "total_edits": agg["total_edits"],
                     "aggregate_sample_cer_pct": agg["sample_cer_pct"], "aggregate_grapheme_error_rate_pct": agg["grapheme_stats"]["grapheme_error_rate_pct"],
                     "top_error_class_id": top_v["class_id"], "top_error_class_label": top_v["label"], "top_error_class_share_pct": top_v["share_pct"],
                     "conjunct_error_share_pct": conj_v["share_pct"], "aggregate_conjunct_acc_pct": agg["conjunct_stats"]["conjunct_accuracy_pct"],
                     "aggregate_non_conjunct_acc_pct": agg["conjunct_stats"]["non_conjunct_accuracy_pct"], "read_conjunct_penalty_pp": by_mod["read"]["conjunct_stats"]["conjunct_penalty_pp"],
                     "ear_fleurs_conjunct_penalty_pp": per_split["ear_fleurs_bn"]["conjunct_stats"]["conjunct_penalty_pp"], "live_roundtrip_conjunct_penalty_pp": per_split["live_voice_to_ear"]["conjunct_stats"]["conjunct_penalty_pp"],
                     "hardest_voice_contrast": hc["contrast_id"], "hardest_voice_contrast_pro_pct": hc["pro_safe_int8_pct"], "hardest_voice_contrast_whisper_pct": hc["whisper_pro_pct"],
                     "hardest_dialect_region": hd["region"], "hardest_dialect_bn_cer_pct": hd["bn_cer_pct"], "easiest_dialect_region": ed["region"], "easiest_dialect_bn_cer_pct": ed["bn_cer_pct"]},
        "aggregate": agg, "vulnerability_ranking": vuln, "by_modality": by_mod, "modality_vulnerability_ranking": mod_vuln, "per_split": per_split,
        "ear_decoder_ablation": ear_abl, "quantization_example_parity": {"read_fp32_vs_int8_matched_examples": r_tot, "read_identical_examples": r_id, "read_identical_pct": _pct(r_id, r_tot),
                                                                          "ear_fp32_vs_stream_int8_beam8_matched_examples": e_tot, "ear_identical_examples": e_id, "ear_identical_pct": _pct(e_id, e_tot)},
        "voice_phonological_diagnostics": v_diag, "sense_dialect_diagnostics": s_diag, "read_ocr_diagnostics": r_diag, "live_sense_probe_audit": l_audit,
    })


__all__ = [
    "AlignmentResult", "CLASS_METADATA", "EditOp", "LINGUISTIC_CLASSES", "VASHANTOR_REGIONS", "VOICE_CONTRAST_META", "VOICE_CONTRAST_ORDER",
    "align_bangla_sequences", "analyze_corpus", "analyze_live_sense_probes", "build_bangla_error_anatomy_report", "classify_bangla_edit",
    "display_bangla_token", "extract_read_ocr_diagnostics", "extract_sense_dialect_diagnostics", "extract_voice_phonological_diagnostics",
    "is_conjunct_position", "normalize_bangla_text", "parse_dialect_output", "rank_linguistic_vulnerabilities", "segment_bangla_graphemes",
]
