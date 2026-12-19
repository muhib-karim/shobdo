"""Pure-Python Bengali ASR word/char alignment, error anatomy, and curriculum weighting."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
import json
import math
from pathlib import Path
import re
from typing import Any, Sequence

from shobdo_v3.postprocess import canonicalize_bangla_unicode

_NUKTA_COMPOSE_PAIRS: tuple[tuple[str, str], ...] = (
    ("\u09a1\u09bc", "\u09dc"),  # ড + ় -> ড়
    ("\u09a2\u09bc", "\u09dd"),  # ঢ + ় -> ঢ়
    ("\u09af\u09bc", "\u09df"),  # য + ় -> য়
)
_NUKTA_FOLD_MAP: dict[str, str] = {
    "\u09dc": "\u09a1",  # ড় -> ড
    "\u09dd": "\u09a2",  # ঢ় -> ঢ
    "\u09df": "\u09af",  # য় -> য
}
_CHANDRABINDU = "\u0981"
_VIRAMA = "\u09cd"
_SIBILANTS = frozenset(("\u09b8", "\u09b6", "\u09b7"))  # স শ ষ
_MATRAS = frozenset((
    "\u09be", "\u09bf", "\u09c0", "\u09c1", "\u09c2", "\u09c3",
    "\u09c4", "\u09c7", "\u09c8", "\u09cb", "\u09cc", "\u09d7",
))
_STOP_ROWS: tuple[frozenset[str], ...] = (
    frozenset(("\u0995", "\u0996", "\u0997", "\u0998")),  # ক খ গ ঘ
    frozenset(("\u099a", "\u099b", "\u099c", "\u099d")),  # চ ছ জ ঝ
    frozenset(("\u099f", "\u09a0", "\u09a1", "\u09a2", "\u09dc", "\u09dd")),  # ট ঠ ড ঢ ড় ঢ়
    frozenset(("\u09a4", "\u09a5", "\u09a6", "\u09a7")),  # ত থ দ ধ
    frozenset(("\u09aa", "\u09ab", "\u09ac", "\u09ad")),  # প ফ ব ভ
)
_STOP_CHAR_TO_ROW: dict[str, int] = {
    ch: idx for idx, grp in enumerate(_STOP_ROWS) for ch in grp
}
_RETROFLEX_DENTAL_PAIRS: frozenset[tuple[str, str]] = frozenset(
    pair
    for a, b in (
        ("\u099f", "\u09a4"),  # ট ত
        ("\u09a0", "\u09a5"),  # ঠ থ
        ("\u09a1", "\u09a6"),  # ড দ
        ("\u09a2", "\u09a7"),  # ঢ ধ
        ("\u09a3", "\u09a8"),  # ণ ন
        ("\u09dc", "\u09b0"),  # ড় র
        ("\u09dd", "\u09b0"),  # ঢ় র
    )
    for pair in ((a, b), (b, a))
)
_RETROFLEX_DENTAL_CHARS: frozenset[str] = frozenset(a for a, _ in _RETROFLEX_DENTAL_PAIRS)
_CURATED_BANGLA_LOANWORDS: tuple[str, ...] = (
    "ফোন", "মোবাইল", "স্মার্টফোন", "ইন্টারনেট", "ডাক্তার", "হাসপাতাল", "প্রেসক্রিপশন",
    "ট্যাবলেট", "ক্যাপসুল", "সিরাপ", "বিকাশ", "অ্যাকাউন্ট", "পাসওয়ার্ড", "ওটিপি",
    "ইমেইল", "ওয়েবসাইট", "সিস্টেম", "মডেল", "ডাটা", "ডেটা", "ফাইল", "ভিডিও", "অডিও",
    "ক্যামেরা", "মাইক্রোফোন", "অ্যাপ", "সার্ভার", "স্ক্রিন", "মেসেজ", "নোট", "অফিস",
    "স্কুল", "কলেজ", "ইউনিভার্সিটি", "পুলিশ", "ট্রেন", "বাস", "টিকিট", "ব্যাংক", "এটিএম",
    "কার্ড", "নেটওয়ার্ক", "ওয়াইফাই", "ব্লুটুথ", "ব্যাটারি", "চার্জার", "সফটওয়্যার",
    "হার্ডওয়্যার", "কম্পিউটার", "ল্যাপটপ", "প্রিন্টার", "ডাউনলোড", "আপলোড", "লিঙ্ক",
    "লিংক", "গ্রুপ", "চ্যানেল", "প্রোজেক্ট", "রিপোর্ট", "টেস্ট", "চেক", "ক্লিক",
    "অর্ডার", "ডেলিভারি", "বিল", "রিসিপ্ট", "সাপোর্ট", "হটলাইন", "কাস্টমার", "সার্ভিস",
)
_ASCII_LATIN_RE = re.compile(r"[A-Za-z]")
_EDGE_PUNCT_RE = re.compile(
    r"^[^\w\u0980-\u09ff\u200c\u200d]+|[^\w\u0980-\u09ff\u200c\u200d]+$"
)

_DEFAULT_SOURCE_WEIGHTS: dict[str, float] = {
    "ben10": 0.24,
    "subakko": 0.22,
    "shrutilipi": 0.16,
    "telecom": 0.14,
    "common_voice": 0.10,
    "banglish": 0.08,
    "fleurs_train": 0.06,
}

_SPLIT_TO_SOURCE_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("ben10", "dialect"), "ben10"),
    (("noisy", "telecom", "noise", "5db", "8khz", "telephony"), "telecom"),
    (("subak",), "subakko"),
    (("commonvoice", "common_voice", "cv22", "cv"), "common_voice"),
    (("fleurs",), "fleurs_train"),
    (("banglish", "codemix", "code_mix", "mix"), "banglish"),
    (("shrutilipi",), "shrutilipi"),
    (("indictts",), "indictts"),
    (("pseudo",), "pseudo"),
)


def align_words(
    ref_tokens: list[str],
    hyp_tokens: list[str],
) -> tuple[int, int, int, int, list[tuple[str | None, str | None, str]]]:
    """Align reference and hypothesis word token lists via Levenshtein DP.

    Returns ``(substitutions, deletions, insertions, hits, ops)`` where each op is
    ``(ref_tok_or_none, hyp_tok_or_none, "hit" | "sub" | "del" | "ins")``.
    """
    n = len(ref_tokens)
    m = len(hyp_tokens)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    bp = [[0] * (m + 1) for _ in range(n + 1)]  # 0=diag, 1=del(up), 2=ins(left)

    for i in range(1, n + 1):
        dp[i][0] = i
        bp[i][0] = 1
    for j in range(1, m + 1):
        dp[0][j] = j
        bp[0][j] = 2

    for i in range(1, n + 1):
        r_tok = ref_tokens[i - 1]
        row = dp[i]
        prev_row = dp[i - 1]
        bp_row = bp[i]
        for j in range(1, m + 1):
            cost = 0 if r_tok == hyp_tokens[j - 1] else 1
            c_diag = prev_row[j - 1] + cost
            c_del = prev_row[j] + 1
            c_ins = row[j - 1] + 1
            if c_diag <= c_del and c_diag <= c_ins:
                row[j] = c_diag
                bp_row[j] = 0
            elif c_del <= c_ins:
                row[j] = c_del
                bp_row[j] = 1
            else:
                row[j] = c_ins
                bp_row[j] = 2

    ops_rev: list[tuple[str | None, str | None, str]] = []
    subs = dels = inss = hits = 0
    i, j = n, m
    while i > 0 or j > 0:
        move = bp[i][j]
        if i > 0 and j > 0 and move == 0:
            r_tok = ref_tokens[i - 1]
            h_tok = hyp_tokens[j - 1]
            if r_tok == h_tok:
                hits += 1
                ops_rev.append((r_tok, h_tok, "hit"))
            else:
                subs += 1
                ops_rev.append((r_tok, h_tok, "sub"))
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or move == 1):
            dels += 1
            ops_rev.append((ref_tokens[i - 1], None, "del"))
            i -= 1
        else:
            inss += 1
            ops_rev.append((None, hyp_tokens[j - 1], "ins"))
            j -= 1

    ops_rev.reverse()
    return subs, dels, inss, hits, ops_rev


def _char_edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i, ch_a in enumerate(a, 1):
        curr = [i] + [0] * m
        for j, ch_b in enumerate(b, 1):
            cost = 0 if ch_a == ch_b else 1
            c_diag = prev[j - 1] + cost
            c_del = prev[j] + 1
            c_ins = curr[j - 1] + 1
            curr[j] = c_diag if (c_diag <= c_del and c_diag <= c_ins) else (c_del if c_del <= c_ins else c_ins)
        prev = curr
    return prev[m]


def _compose_nukta(text: str) -> str:
    out = text
    if "\u09bc" in out:
        for src, dst in _NUKTA_COMPOSE_PAIRS:
            if src in out:
                out = out.replace(src, dst)
    return out


@lru_cache(maxsize=1)
def _load_bangla_loanwords() -> frozenset[str]:
    words: set[str] = {canonicalize_bangla_unicode(w) for w in _CURATED_BANGLA_LOANWORDS}
    lex_path = Path(__file__).resolve().parents[1] / "shobdo_norm" / "en_bn_lexicon.json"
    if lex_path.is_file():
        try:
            data = json.loads(lex_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                for section in ("words", "acronyms_word"):
                    mapping = data.get(section)
                    if isinstance(mapping, dict):
                        for val in mapping.values():
                            if isinstance(val, str):
                                norm = canonicalize_bangla_unicode(val)
                                if norm:
                                    words.add(norm)
        except Exception:
            pass
    return frozenset(w for w in words if w)


def _align_chars(ref_word: str, hyp_word: str) -> list[tuple[str | None, str | None, str]]:
    rw = _compose_nukta(ref_word)
    hw = _compose_nukta(hyp_word)
    n, m = len(rw), len(hw)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    bp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
        bp[i][0] = 1
    for j in range(1, m + 1):
        dp[0][j] = j
        bp[0][j] = 2
    for i in range(1, n + 1):
        rc = rw[i - 1]
        for j in range(1, m + 1):
            hc = hw[j - 1]
            c_diag = dp[i - 1][j - 1] + (0 if rc == hc else 1)
            c_del = dp[i - 1][j] + 1
            c_ins = dp[i][j - 1] + 1
            if c_diag <= c_del and c_diag <= c_ins:
                dp[i][j] = c_diag
                bp[i][j] = 0
            elif c_del <= c_ins:
                dp[i][j] = c_del
                bp[i][j] = 1
            else:
                dp[i][j] = c_ins
                bp[i][j] = 2
    ops: list[tuple[str | None, str | None, str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        move = bp[i][j]
        if i > 0 and j > 0 and move == 0:
            rc, hc = rw[i - 1], hw[j - 1]
            ops.append((rc, hc, "hit" if rc == hc else "sub"))
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or move == 1):
            ops.append((rw[i - 1], None, "del"))
            i -= 1
        else:
            ops.append((None, hw[j - 1], "ins"))
            j -= 1
    ops.reverse()
    return ops


def _count_nukta_confusions_in_word_pair(ref_word: str, hyp_word: str) -> int:
    count = 0
    for rc, hc, op in _align_chars(ref_word, hyp_word):
        if op == "sub" and rc is not None and hc is not None:
            if _NUKTA_FOLD_MAP.get(rc, rc) == _NUKTA_FOLD_MAP.get(hc, hc) and (
                rc in _NUKTA_FOLD_MAP or hc in _NUKTA_FOLD_MAP
            ):
                count += 1
    return count


def _score_word_pair_linguistics(ref_word: str, hyp_word: str) -> tuple[int, int, int, int, int]:
    """Return ``(nukta, sibilant, matra, aspiration_voicing, retroflex_dental)`` counts."""
    nukta = sib = matra = asp = ret_dent = 0
    for rc, hc, op in _align_chars(ref_word, hyp_word):
        if op == "hit":
            continue
        if op == "sub" and rc is not None and hc is not None:
            if _NUKTA_FOLD_MAP.get(rc, rc) == _NUKTA_FOLD_MAP.get(hc, hc) and (
                rc in _NUKTA_FOLD_MAP or hc in _NUKTA_FOLD_MAP
            ):
                nukta += 1
            if rc in _SIBILANTS and hc in _SIBILANTS:
                sib += 1
            row_r = _STOP_CHAR_TO_ROW.get(rc)
            row_h = _STOP_CHAR_TO_ROW.get(hc)
            if row_r is not None and row_r == row_h:
                # Exclude pure nukta fold pairs (e.g. ড <-> ড়) from stop confusion.
                if _NUKTA_FOLD_MAP.get(rc, rc) != _NUKTA_FOLD_MAP.get(hc, hc):
                    asp += 1
            if (rc, hc) in _RETROFLEX_DENTAL_PAIRS:
                ret_dent += 1
        if (rc is not None and rc in _MATRAS) or (hc is not None and hc in _MATRAS):
            matra += 1
    return nukta, sib, matra, asp, ret_dent


def _strip_edge_punct(tok: str) -> str:
    return _EDGE_PUNCT_RE.sub("", tok)


def _has_repetition_burst(tokens: Sequence[str], max_ngram: int = 3, min_repeats: int = 3) -> bool:
    total = len(tokens)
    for ng in range(1, max_ngram + 1):
        if total < ng * min_repeats:
            continue
        for idx in range(total - ng * min_repeats + 1):
            pat = tokens[idx : idx + ng]
            if all(tokens[idx + k * ng : idx + (k + 1) * ng] == pat for k in range(1, min_repeats)):
                return True
    return False


def _pct(num: int, den: int, *, empty_value: float = 0.0) -> float:
    if den <= 0:
        return empty_value if num == 0 else 100.0
    val = (float(num) / float(den)) * 100.0
    return round(val, 2) if math.isfinite(val) else 0.0


def analyze_asr_errors(
    pairs: list[tuple[str, str]],
    *,
    split_name: str = "custom",
) -> dict[str, Any]:
    """Analyze Bangla ASR error anatomy with a 9-class linguistic taxonomy."""
    raw_ref_total = 0
    raw_err_total = 0
    canon_ref_total = 0
    sub_total = del_total = ins_total = 0
    ref_char_total = 0
    char_err_total = 0

    nukta_confusion_count = 0
    chandrabindu_drop_count = 0
    juktakkhor_total = 0
    juktakkhor_hits = 0
    sibilant_confusion_count = 0
    sibilant_ref_total = 0
    matra_error_count = 0
    matra_ref_total = 0
    aspiration_voicing_count = 0
    stop_ref_total = 0
    retroflex_dental_count = 0
    retroflex_dental_ref_total = 0
    loanword_ref_tokens = 0
    loanword_err_tokens = 0
    loanwords = _load_bangla_loanwords()

    ref_latin_counter: Counter[str] = Counter()
    hyp_latin_counter: Counter[str] = Counter()
    repetition_burst_clips = 0
    empty_hyp_clips = 0

    for ref_raw_in, hyp_raw_in in pairs:
        ref_raw = str(ref_raw_in or "")
        hyp_raw = str(hyp_raw_in or "")

        r_raw_toks = ref_raw.split()
        h_raw_toks = hyp_raw.split()
        r_s, r_d, r_i, _, _ = align_words(r_raw_toks, h_raw_toks)
        raw_ref_total += len(r_raw_toks)
        raw_err_total += r_s + r_d + r_i

        ref_can = canonicalize_bangla_unicode(ref_raw)
        hyp_can = canonicalize_bangla_unicode(hyp_raw)
        if not hyp_can:
            empty_hyp_clips += 1

        r_can_toks = ref_can.split()
        h_can_toks = hyp_can.split()
        if _has_repetition_burst(h_can_toks, max_ngram=3, min_repeats=3):
            repetition_burst_clips += 1

        c_s, c_d, c_i, _, ops = align_words(r_can_toks, h_can_toks)
        canon_ref_total += len(r_can_toks)
        sub_total += c_s
        del_total += c_d
        ins_total += c_i

        ref_char_total += len(ref_can)
        char_err_total += _char_edit_distance(ref_can, hyp_can)
        for ch in ref_can:
            if ch in _SIBILANTS:
                sibilant_ref_total += 1
            if ch in _MATRAS:
                matra_ref_total += 1
            if ch in _STOP_CHAR_TO_ROW:
                stop_ref_total += 1
            if ch in _RETROFLEX_DENTAL_CHARS:
                retroflex_dental_ref_total += 1

        for r_tok, h_tok, op in ops:
            if r_tok is not None:
                if _VIRAMA in r_tok:
                    juktakkhor_total += 1
                    if op == "hit":
                        juktakkhor_hits += 1
                core_bn = _strip_edge_punct(r_tok)
                if core_bn and core_bn in loanwords:
                    loanword_ref_tokens += 1
                    if op != "hit":
                        loanword_err_tokens += 1
            if op == "sub" and r_tok is not None and h_tok is not None:
                nuk_c, sib_c, mat_c, asp_c, ret_c = _score_word_pair_linguistics(r_tok, h_tok)
                nukta_confusion_count += nuk_c
                sibilant_confusion_count += sib_c
                matra_error_count += mat_c
                aspiration_voicing_count += asp_c
                retroflex_dental_count += ret_c
                if _CHANDRABINDU in r_tok and _CHANDRABINDU not in h_tok:
                    chandrabindu_drop_count += 1
            elif op == "del" and r_tok is not None:
                matra_error_count += sum(1 for ch in r_tok if ch in _MATRAS)
                if _CHANDRABINDU in r_tok:
                    chandrabindu_drop_count += 1
            elif op == "ins" and h_tok is not None:
                matra_error_count += sum(1 for ch in h_tok if ch in _MATRAS)

        for tok in r_can_toks:
            core = _strip_edge_punct(tok).lower()
            if core and _ASCII_LATIN_RE.search(core):
                ref_latin_counter[core] += 1
        for tok in h_can_toks:
            core = _strip_edge_punct(tok).lower()
            if core and _ASCII_LATIN_RE.search(core):
                hyp_latin_counter[core] += 1

    canon_err_total = sub_total + del_total + ins_total
    raw_wer_pct = _pct(raw_err_total, raw_ref_total)
    canonical_wer_pct = _pct(canon_err_total, canon_ref_total)
    unicode_noise_delta_pp = round(raw_wer_pct - canonical_wer_pct, 2)
    cer_pct = _pct(char_err_total, ref_char_total)

    juktakkhor_accuracy_pct: float | None
    if juktakkhor_total > 0:
        juktakkhor_accuracy_pct = round((float(juktakkhor_hits) / float(juktakkhor_total)) * 100.0, 2)
    else:
        juktakkhor_accuracy_pct = None

    ref_lat_n = sum(ref_latin_counter.values())
    hyp_lat_n = sum(hyp_latin_counter.values())
    banglish_token_f1: float | None
    if ref_lat_n == 0 and hyp_lat_n == 0:
        banglish_token_f1 = None
    else:
        tp = sum((ref_latin_counter & hyp_latin_counter).values())
        banglish_token_f1 = round((2.0 * float(tp)) / float(ref_lat_n + hyp_lat_n), 4)

    sibilant_confusion_rate = _pct(sibilant_confusion_count, sibilant_ref_total)
    matra_error_rate = _pct(matra_error_count, matra_ref_total)
    aspiration_voicing_rate = _pct(aspiration_voicing_count, stop_ref_total)
    retroflex_dental_rate = _pct(retroflex_dental_count, retroflex_dental_ref_total)
    bangla_loanword_wer_pct: float | None = (
        round((float(loanword_err_tokens) / float(loanword_ref_tokens)) * 100.0, 2)
        if loanword_ref_tokens > 0
        else None
    )

    return {
        "split_name": str(split_name),
        "n_clips": len(pairs),
        "raw_wer_pct": raw_wer_pct,
        "canonical_wer_pct": canonical_wer_pct,
        "unicode_noise_delta_pp": unicode_noise_delta_pp,
        "cer_pct": cer_pct,
        "sub_rate_pct": _pct(sub_total, canon_ref_total),
        "del_rate_pct": _pct(del_total, canon_ref_total),
        "ins_rate_pct": _pct(ins_total, canon_ref_total),
        "nukta_confusion_count": nukta_confusion_count,
        "chandrabindu_drop_count": chandrabindu_drop_count,
        "juktakkhor_accuracy_pct": juktakkhor_accuracy_pct,
        "juktakkhor_total": juktakkhor_total,
        "banglish_token_f1": banglish_token_f1,
        "banglish_ref_tokens": ref_lat_n,
        "banglish_hyp_tokens": hyp_lat_n,
        "repetition_burst_clips": repetition_burst_clips,
        "empty_hyp_clips": empty_hyp_clips,
        "sibilant_confusion_count": sibilant_confusion_count,
        "sibilant_ref_total": sibilant_ref_total,
        "sibilant_confusion_rate": sibilant_confusion_rate,
        "matra_error_count": matra_error_count,
        "matra_ref_total": matra_ref_total,
        "matra_error_rate": matra_error_rate,
        "aspiration_voicing_count": aspiration_voicing_count,
        "stop_ref_total": stop_ref_total,
        "aspiration_voicing_rate": aspiration_voicing_rate,
        "retroflex_dental_count": retroflex_dental_count,
        "retroflex_dental_ref_total": retroflex_dental_ref_total,
        "retroflex_dental_rate": retroflex_dental_rate,
        "bangla_loanword_ref_tokens": loanword_ref_tokens,
        "bangla_loanword_err_tokens": loanword_err_tokens,
        "bangla_loanword_wer_pct": bangla_loanword_wer_pct,
    }


analyze_bangla_asr_errors = analyze_asr_errors


def _map_split_to_source(split_key: str) -> str:
    low = str(split_key or "").strip().lower()
    for needles, source_name in _SPLIT_TO_SOURCE_RULES:
        if any(needle in low for needle in needles):
            return source_name
    cleaned = re.sub(r"[^a-z0-9_]+", "_", low).strip("_")
    return cleaned or "subakko"


def _extract_split_error_mass(report: Any) -> tuple[float, float | None]:
    if isinstance(report, (int, float)) and not isinstance(report, bool):
        val = float(report)
        return (max(1.0, val) if math.isfinite(val) else 1.0), None
    if not isinstance(report, dict):
        return 1.0, None
    wer_val = 1.0
    for key in ("canonical_wer_pct", "wer_pct", "raw_wer_pct", "wer"):
        cand = report.get(key)
        if isinstance(cand, (int, float)) and not isinstance(cand, bool) and math.isfinite(float(cand)):
            wer_val = max(1.0, float(cand))
            break
    banglish_f1: float | None = None
    f1_cand = report.get("banglish_token_f1")
    if isinstance(f1_cand, (int, float)) and not isinstance(f1_cand, bool) and math.isfinite(float(f1_cand)):
        banglish_f1 = max(0.0, min(1.0, float(f1_cand)))
    return wer_val, banglish_f1


def _normalize_weights(raw_weights: dict[str, float]) -> dict[str, float]:
    positive = {k: max(1e-4, float(v)) for k, v in raw_weights.items() if math.isfinite(float(v)) and float(v) > 0.0}
    if not positive:
        positive = dict(_DEFAULT_SOURCE_WEIGHTS)
    total = sum(positive.values())
    norm = {k: round(v / total, 4) for k, v in sorted(positive.items(), key=lambda kv: (-kv[1], kv[0]))}
    diff = round(1.0 - sum(norm.values()), 4)
    if diff != 0.0 and norm:
        first_key = next(iter(norm))
        norm[first_key] = round(max(1e-4, norm[first_key] + diff), 4)
    return norm


def recommend_source_weights(split_reports: dict[str, dict[str, Any]]) -> dict[str, float]:
    """Convert per-split WER/error anatomy reports into normalized ``--source-weights``."""
    if not split_reports:
        return _normalize_weights(_DEFAULT_SOURCE_WEIGHTS)

    accum: dict[str, float] = {}
    banglish_boost = 0.0
    for split_key, report in split_reports.items():
        source_key = _map_split_to_source(split_key)
        mass, b_f1 = _extract_split_error_mass(report)
        accum[source_key] = max(accum.get(source_key, 0.0), mass)
        if b_f1 is not None and b_f1 < 1.0:
            banglish_boost = max(banglish_boost, (1.0 - b_f1) * 20.0)

    if banglish_boost > 0.0:
        accum["banglish"] = max(accum.get("banglish", 0.0), banglish_boost)

    return _normalize_weights(accum)


def _read_prediction_jsonl(path: Path | str) -> list[dict[str, str]]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Prediction JSONL not found: {p}")
    rows: list[dict[str, str]] = []
    for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        obj = json.loads(stripped)
        if not isinstance(obj, dict):
            raise ValueError(f"{p}:{lineno}: expected JSON object row")
        ref = obj.get("ref")
        if ref is None:
            ref = obj.get("reference", "")
        hyp = obj.get("hyp")
        if hyp is None:
            hyp = obj.get("hypothesis", obj.get("pred", obj.get("prediction", "")))
        uid = obj.get("id", obj.get("utt_id", ""))
        split = obj.get("split", "")
        rows.append({
            "id": str(uid) if uid is not None else "",
            "split": str(split) if split is not None else "",
            "ref": str(ref or ""),
            "hyp": str(hyp or ""),
        })
    if not rows:
        raise ValueError(f"Prediction JSONL is empty: {p}")
    return rows


def _per_utt_counts(rows: list[dict[str, str]]) -> tuple[list[int], list[int], list[int], list[int], list[bool]]:
    w_edits: list[int] = []
    w_lens: list[int] = []
    c_edits: list[int] = []
    c_lens: list[int] = []
    exact: list[bool] = []
    for row in rows:
        ref_can = canonicalize_bangla_unicode(row["ref"])
        hyp_can = canonicalize_bangla_unicode(row["hyp"])
        r_toks = ref_can.split()
        h_toks = hyp_can.split()
        subs, dels, inss, _, _ = align_words(r_toks, h_toks)
        we = subs + dels + inss
        w_edits.append(we)
        w_lens.append(len(r_toks))
        c_edits.append(_char_edit_distance(ref_can, hyp_can))
        c_lens.append(len(ref_can))
        exact.append(ref_can == hyp_can)
    return w_edits, w_lens, c_edits, c_lens, exact


def score_jsonl_predictions(
    preds_path: Path | str,
    baseline_path: Path | str | None = None,
    bootstrap: int = 2000,
    seed: int = 20261219,
) -> dict[str, Any]:
    """Score ASR JSONL predictions with ratio-of-sums bootstrap CIs, paired tests, and 9-class anatomy."""
    from bench.statistics import (
        corpus_paired_bootstrap_ci,
        mapsswe_test,
        mcnemar_exact_test,
        sanitize_finite,
    )

    rows_a = _read_prediction_jsonl(preds_path)
    pairs_a = [(r["ref"], r["hyp"]) for r in rows_a]
    we_a, wl_a, ce_a, cl_a, ex_a = _per_utt_counts(rows_a)
    if sum(wl_a) <= 0:
        raise ValueError("Total reference word count must be positive for WER scoring")
    if sum(cl_a) <= 0:
        raise ValueError("Total reference character count must be positive for CER scoring")

    wer_ci = corpus_paired_bootstrap_ci(we_a, wl_a, n_resamples=bootstrap, seed=seed)
    cer_ci = corpus_paired_bootstrap_ci(ce_a, cl_a, n_resamples=bootstrap, seed=seed)
    anatomy = analyze_bangla_asr_errors(pairs_a, split_name="overall")

    per_split: dict[str, dict[str, Any]] = {}
    split_groups: dict[str, list[dict[str, str]]] = {}
    for row in rows_a:
        sp = row["split"].strip()
        if sp:
            split_groups.setdefault(sp, []).append(row)
    for sp, srows in sorted(split_groups.items()):
        swe, swl, sce, scl, sex = _per_utt_counts(srows)
        per_split[sp] = {
            "n": len(srows),
            "wer_pct": round((sum(swe) / sum(swl)) * 100.0, 2) if sum(swl) > 0 else 0.0,
            "cer_pct": round((sum(sce) / sum(scl)) * 100.0, 2) if sum(scl) > 0 else 0.0,
            "exact_match_pct": round((sum(1 for x in sex if x) / len(sex)) * 100.0, 2),
        }

    report: dict[str, Any] = {
        "preds_path": str(preds_path),
        "n_clips": len(rows_a),
        "wer_pct": wer_ci["rate_pct"],
        "cer_pct": cer_ci["rate_pct"],
        "wer_ci_95": wer_ci,
        "cer_ci_95": cer_ci,
        "exact_match_pct": round((sum(1 for x in ex_a if x) / len(ex_a)) * 100.0, 2),
        "anatomy": anatomy,
        "per_split": per_split,
        "paired": None,
    }

    if baseline_path is not None:
        rows_b = _read_prediction_jsonl(baseline_path)
        ids_a = [r["id"] for r in rows_a]
        ids_b = [r["id"] for r in rows_b]
        if all(ids_a) and all(ids_b):
            map_b = {r["id"]: r for r in rows_b}
            missing = [uid for uid in ids_a if uid not in map_b]
            if missing:
                raise ValueError(f"Baseline JSONL missing {len(missing)} utterance IDs (first: {missing[0]!r})")
            aligned_b = [map_b[uid] for uid in ids_a]
        else:
            if len(rows_a) != len(rows_b):
                raise ValueError(f"Unaligned JSONL lengths: preds={len(rows_a)} vs baseline={len(rows_b)}")
            aligned_b = rows_b

        we_b, wl_b, ce_b, cl_b, ex_b = _per_utt_counts(aligned_b)
        if sum(wl_b) <= 0 or sum(cl_b) <= 0:
            raise ValueError("Baseline reference word/char lengths must be positive")
        wer_paired = corpus_paired_bootstrap_ci(we_a, wl_a, we_b, wl_b, n_resamples=bootstrap, seed=seed)
        cer_paired = corpus_paired_bootstrap_ci(ce_a, cl_a, ce_b, cl_b, n_resamples=bootstrap, seed=seed)
        report["paired"] = {
            "baseline_path": str(baseline_path),
            "wer_bootstrap": wer_paired,
            "cer_bootstrap": cer_paired,
            "mcnemar_exact": mcnemar_exact_test(ex_a, ex_b),
            "mapsswe": mapsswe_test(we_a, we_b),
        }

    return sanitize_finite(report)


def _tex_esc(text: str) -> str:
    rep = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(rep.get(ch, ch) for ch in str(text))


def format_score_latex(report: dict[str, Any], *, label: str | None = None) -> str:
    """Format ``score_jsonl_predictions`` output as a pure-ASCII booktabs LaTeX table."""
    wer_ci = report.get("wer_ci_95") or {}
    cer_ci = report.get("cer_ci_95") or {}
    anat = report.get("anatomy") or {}
    title = _tex_esc(label or Path(str(report.get("preds_path") or "predictions")).stem)
    lines = [
        r"\begin{tabular}{lr}",
        r"\toprule",
        f"Metric ({title}, $n={int(report.get('n_clips') or 0)}$) & Value \\\\",
        r"\midrule",
        (
            f"Corpus WER [95\\% CI] & {float(report.get('wer_pct') or 0.0):.2f}\\% "
            f"[{float(wer_ci.get('ci_low_pct') or 0.0):.2f}, {float(wer_ci.get('ci_high_pct') or 0.0):.2f}] \\\\"
        ),
        (
            f"Corpus CER [95\\% CI] & {float(report.get('cer_pct') or 0.0):.2f}\\% "
            f"[{float(cer_ci.get('ci_low_pct') or 0.0):.2f}, {float(cer_ci.get('ci_high_pct') or 0.0):.2f}] \\\\"
        ),
        f"Exact Match & {float(report.get('exact_match_pct') or 0.0):.2f}\\% \\\\",
    ]
    paired = report.get("paired")
    if isinstance(paired, dict):
        wp = paired.get("wer_bootstrap") or {}
        mc = paired.get("mcnemar_exact") or {}
        mp = paired.get("mapsswe") or {}
        lines.extend([
            r"\midrule",
            f"Paired $\\Delta$WER (A $-$ B) & {float(wp.get('diff_pct') or 0.0):+.2f} pp ($p={float(wp.get('p_value') or 1.0):.4g}$) \\\\",
            f"MAPSSWE ($z$) & {float(mp.get('z_score') or 0.0):+.3f} ($p={float(mp.get('p_value') or 1.0):.4g}$) \\\\",
            f"McNemar Exact ($b$/$c$) & {int(mc.get('b') or 0)}/{int(mc.get('c') or 0)} ($p={float(mc.get('p_value') or 1.0):.4g}$) \\\\",
        ])
    jk = anat.get("juktakkhor_accuracy_pct")
    bl = anat.get("banglish_token_f1")
    lw = anat.get("bangla_loanword_wer_pct")
    lines.extend([
        r"\midrule",
        f"Sibilant confusion rate & {float(anat.get('sibilant_confusion_rate') or 0.0):.2f}\\% \\\\",
        f"Matra error rate & {float(anat.get('matra_error_rate') or 0.0):.2f}\\% \\\\",
        f"Aspiration/voicing rate & {float(anat.get('aspiration_voicing_rate') or 0.0):.2f}\\% \\\\",
        f"Retroflex/dental rate & {float(anat.get('retroflex_dental_rate') or 0.0):.2f}\\% \\\\",
        f"Bangla loanword WER & {'--' if lw is None else f'{float(lw):.2f}\\%'} \\\\",
        f"Nukta confusions / Chandrabindu drops & {int(anat.get('nukta_confusion_count') or 0)} / {int(anat.get('chandrabindu_drop_count') or 0)} \\\\",
        f"Juktakkhor accuracy & {'--' if jk is None else f'{float(jk):.2f}\\%'} \\\\",
        f"Banglish token F1 & {'--' if bl is None else f'{float(bl):.4f}'} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ])
    return "\n".join(lines) + "\n"


__all__ = [
    "align_words",
    "analyze_asr_errors",
    "analyze_bangla_asr_errors",
    "format_score_latex",
    "recommend_source_weights",
    "score_jsonl_predictions",
]
