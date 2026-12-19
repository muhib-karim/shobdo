"""Pure-Python Bengali ASR word/char alignment, error anatomy, and curriculum weighting."""

from __future__ import annotations

from collections import Counter
import math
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


def _count_nukta_confusions_in_word_pair(ref_word: str, hyp_word: str) -> int:
    ref_word = _compose_nukta(ref_word)
    hyp_word = _compose_nukta(hyp_word)
    n, m = len(ref_word), len(hyp_word)
    if n == 0 or m == 0:
        return 0
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    bp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
        bp[i][0] = 1
    for j in range(1, m + 1):
        dp[0][j] = j
        bp[0][j] = 2
    for i in range(1, n + 1):
        rc = ref_word[i - 1]
        for j in range(1, m + 1):
            hc = hyp_word[j - 1]
            cost = 0 if rc == hc else 1
            c_diag = dp[i - 1][j - 1] + cost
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
    count = 0
    i, j = n, m
    while i > 0 or j > 0:
        move = bp[i][j]
        if i > 0 and j > 0 and move == 0:
            rc, hc = ref_word[i - 1], hyp_word[j - 1]
            if rc != hc:
                if _NUKTA_FOLD_MAP.get(rc, rc) == _NUKTA_FOLD_MAP.get(hc, hc) and (
                    rc in _NUKTA_FOLD_MAP or hc in _NUKTA_FOLD_MAP
                ):
                    count += 1
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or move == 1):
            i -= 1
        else:
            j -= 1
    return count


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
    """Analyze Bangla ASR error anatomy across ``(reference, hypothesis)`` pairs."""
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

        for r_tok, h_tok, op in ops:
            if r_tok is not None and _VIRAMA in r_tok:
                juktakkhor_total += 1
                if op == "hit":
                    juktakkhor_hits += 1
            if op == "sub" and r_tok is not None and h_tok is not None:
                nukta_confusion_count += _count_nukta_confusions_in_word_pair(r_tok, h_tok)
                if _CHANDRABINDU in r_tok and _CHANDRABINDU not in h_tok:
                    chandrabindu_drop_count += 1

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
    }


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


__all__ = [
    "align_words",
    "analyze_asr_errors",
    "recommend_source_weights",
]
