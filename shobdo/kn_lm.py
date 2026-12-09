"""Zero-dependency pure-Python Modified Kneser-Ney Interpolated 3-Gram + Character 4-Gram Backoff LM.

Designed for Shobdo Ear v1.4 streaming CTC N-best rescoring (< 1.5 MB gzipped compact JSON):
  - NFC + Bengali nukta normalization (matching `shobdo_ear.vocab.normalize_transcript_nfc`).
  - Modified Kneser-Ney (Chen & Goodman) 3-count discounting (`D1`, `D2`, `D3+`) with true
    lower-order continuation counts for interpolated bigrams and unigrams.
  - Length-normalized 4-gram character backoff LM trained on vocabulary word types so unseen
    out-of-domain proper nouns (e.g. zero-shot FLEURS-bn) are scored by Bengali/Banglish
    phonotactic naturalness instead of suffering a flat harsh OOV penalty.
  - Fast O(1) dictionary log-probability lookups and `rescore_ctc_nbest_with_kn_lm(...)`
    compatible with `shobdo_ear.decode` and `shobdo_ear.lm_rescore`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
import gzip
import json
import math
from pathlib import Path
import re
from typing import Any

from shobdo_ear.decode import ctc_confidence_metrics, ctc_greedy_decode, ctc_prefix_beam_decode
from shobdo_ear.frontend import _log_add
from shobdo_ear.vocab import normalize_transcript_nfc

BOS = "<s>"
EOS = "</s>"
CHAR_BOS = "^"
CHAR_EOS = "$"

DEFAULT_MAX_GZIP_BYTES = 1_480_000  # Strictly < 1.5 MB (1,500,000 B)
DEFAULT_MAX_UNIGRAMS = 30_000
DEFAULT_MAX_BIGRAMS = 45_000
DEFAULT_MAX_TRIGRAMS = 35_000
DEFAULT_CHAR_BACKOFF_WEIGHT = 0.70

_TOKEN_RE = re.compile(r"[\u0980-\u09ff]+|[a-z0-9]+(?:[-'][a-z0-9]+)*")
_GZIP_MAGIC = b"\x1f\x8b"
_LOG_MIN = -28.0
_BN_MATRAS = frozenset("\u09be\u09bf\u09c0\u09c1\u09c2\u09c3\u09c4\u09c7\u09c8\u09cb\u09cc\u09d7")
_BN_HASANTA = "\u09cd"
_BN_SIGNS = frozenset("\u0981\u0982\u0983")


def _bangla_orthography_penalty_per_char(word: str) -> float:
    """Return non-positive structural penalty per char for impossible Bengali CTC glitch clusters.

    Valid Bengali proper nouns, loanwords, and conjuncts incur 0.0 penalty; malformed CTC output
    (double hasanta, leading matra/hasanta, matra+hasanta, stacked matras, trailing hasanta)
    is penalized so OOV character backoff cleanly separates real OOV words from CTC gibberish.
    """
    if not word:
        return -4.0
    violations = 0.0
    if word[0] in _BN_MATRAS or word[0] == _BN_HASANTA or word[0] in _BN_SIGNS:
        violations += 1.5
    if word[-1] == _BN_HASANTA:
        violations += 1.0
    for prev_c, cur_c in zip(word, word[1:]):
        if prev_c == _BN_HASANTA and cur_c == _BN_HASANTA:
            violations += 2.5
        elif prev_c in _BN_MATRAS and cur_c == _BN_HASANTA:
            violations += 2.0
        elif prev_c in _BN_MATRAS and cur_c in _BN_MATRAS:
            violations += 2.0
        elif prev_c == _BN_HASANTA and cur_c in _BN_MATRAS:
            violations += 2.0
        elif prev_c in _BN_SIGNS and cur_c == _BN_HASANTA:
            violations += 1.5
    if violations <= 0.0:
        return 0.0
    return -min(6.0, 2.2 * violations / float(max(len(word), 1)))


def normalize_kn_text(text: str) -> str:
    """Normalize text with NFC + Bengali nukta canonicalization."""
    return normalize_transcript_nfc(str(text or ""))


def tokenize_kn_text(text: str) -> list[str]:
    """Tokenize NFC+nukta normalized Bangla + Banglish text into LM word tokens."""
    return _TOKEN_RE.findall(normalize_kn_text(text).lower())


def _estimate_mkn_discounts(counts: Iterable[int]) -> tuple[float, float, float]:
    """Estimate Chen-Goodman Modified Kneser-Ney discounts (D1, D2, D3+) safely."""
    n1 = n2 = n3 = n4 = 0
    for c in counts:
        if c == 1:
            n1 += 1
        elif c == 2:
            n2 += 1
        elif c == 3:
            n3 += 1
        elif c == 4:
            n4 += 1

    y = (n1 / float(n1 + 2 * n2)) if (n1 > 0 and n2 > 0) else 0.5
    y = min(max(y, 0.05), 0.95)

    d1 = (1.0 - 2.0 * y * (n2 / float(n1))) if (n1 > 0 and n2 > 0) else 0.50
    d2 = (2.0 - 3.0 * y * (n3 / float(n2))) if (n2 > 0 and n3 > 0) else 1.00
    d3 = (3.0 - 4.0 * y * (n4 / float(n3))) if (n3 > 0 and n4 > 0) else 1.50

    # Strict Chen-Goodman monotonicity and positivity bounds: 0 < D1 <= D2 <= D3+ < c
    d1 = min(max(d1, 0.15), 0.92)
    d2 = min(max(d2, max(d1, 0.35)), 1.85)
    d3 = min(max(d3, max(d2, 0.55)), 2.75)
    return (round(d1, 4), round(d2, 4), round(d3, 4))


def _discount_for_count(count: int, discounts: tuple[float, float, float]) -> float:
    if count <= 0:
        return 0.0
    if count == 1:
        return discounts[0]
    if count == 2:
        return discounts[1]
    return discounts[2]


def _safe_log(prob: float) -> float:
    if prob <= 1e-12:
        return _LOG_MIN
    if prob >= 1.0:
        return 0.0
    return math.log(prob)


class Char4GramBackoffLM:
    """Compact pure-Python 4-gram character Kneser-Ney/backoff LM for OOV word scoring."""

    def __init__(
        self,
        unigrams: Mapping[str, float] | None = None,
        n2: Mapping[str, Mapping[str, float]] | None = None,
        n3: Mapping[str, Mapping[str, float]] | None = None,
        n4: Mapping[str, Mapping[str, float]] | None = None,
        bo2: Mapping[str, float] | None = None,
        bo3: Mapping[str, float] | None = None,
        bo4: Mapping[str, float] | None = None,
        *,
        unk_char_logp: float = -7.5,
        ref_avg_logp: float = -2.2,
    ) -> None:
        self.unigrams: dict[str, float] = {str(k): float(v) for k, v in (unigrams or {}).items()}
        self.n2: dict[str, dict[str, float]] = {str(k): {str(c): float(v) for c, v in m.items()} for k, m in (n2 or {}).items()}
        self.n3: dict[str, dict[str, float]] = {str(k): {str(c): float(v) for c, v in m.items()} for k, m in (n3 or {}).items()}
        self.n4: dict[str, dict[str, float]] = {str(k): {str(c): float(v) for c, v in m.items()} for k, m in (n4 or {}).items()}
        self.bo2: dict[str, float] = {str(k): float(v) for k, v in (bo2 or {}).items()}
        self.bo3: dict[str, float] = {str(k): float(v) for k, v in (bo3 or {}).items()}
        self.bo4: dict[str, float] = {str(k): float(v) for k, v in (bo4 or {}).items()}
        self.unk_char_logp = float(unk_char_logp)
        self.ref_avg_logp = float(ref_avg_logp)

    @property
    def num_entries(self) -> int:
        return (
            len(self.unigrams)
            + sum(len(m) for m in self.n2.values())
            + sum(len(m) for m in self.n3.values())
            + sum(len(m) for m in self.n4.values())
        )

    def char_log_prob(self, ch: str, ctx: str) -> float:
        """O(1) interpolated backoff log-prob for character `ch` given up to 3 preceding chars."""
        if len(ctx) >= 3:
            c3 = ctx[-3:]
            row4 = self.n4.get(c3)
            if row4 is not None:
                hit = row4.get(ch)
                if hit is not None:
                    return hit
                return min(0.0, self.bo4.get(c3, 0.0) + self.char_log_prob(ch, c3[1:]))
            ctx = c3[1:]
        if len(ctx) == 2:
            row3 = self.n3.get(ctx)
            if row3 is not None:
                hit = row3.get(ch)
                if hit is not None:
                    return hit
                return min(0.0, self.bo3.get(ctx, 0.0) + self.char_log_prob(ch, ctx[1:]))
            ctx = ctx[1:]
        if len(ctx) == 1:
            row2 = self.n2.get(ctx)
            if row2 is not None:
                hit = row2.get(ch)
                if hit is not None:
                    return hit
                return min(0.0, self.bo2.get(ctx, 0.0) + self.unigrams.get(ch, self.unk_char_logp))
        return self.unigrams.get(ch, self.unk_char_logp)

    def avg_word_char_log_prob(self, word: str, *, max_order: int = 4) -> float:
        """Length-normalized average per-character log-prob over `^^^ + word + $`."""
        w = normalize_kn_text(word).lower()
        if not w:
            return self.unk_char_logp
        padded = CHAR_BOS + CHAR_BOS + CHAR_BOS + w + CHAR_EOS
        total = 0.0
        n_steps = len(w) + 1
        ctx_len = max(0, min(int(max_order) - 1, 3))
        for idx in range(3, 3 + n_steps):
            ctx = padded[idx - ctx_len : idx] if ctx_len > 0 else ""
            total += self.char_log_prob(padded[idx], ctx)
        return (total / float(n_steps)) + _bangla_orthography_penalty_per_char(w)

    def fit(
        self,
        word_counts: Mapping[str, int],
        *,
        max_n2: int = 1600,
        max_n3: int = 3500,
        max_n4: int = 6000,
    ) -> Char4GramBackoffLM:
        """Fit character 4-gram interpolated Kneser-Ney backoff LM from unique word types."""
        c1: Counter[str] = Counter()
        c2: Counter[tuple[str, str]] = Counter()
        c3: Counter[tuple[str, str]] = Counter()
        c4: Counter[tuple[str, str]] = Counter()

        words_list: list[str] = []
        for raw_w in word_counts:
            w = normalize_kn_text(raw_w).lower()
            if not w or w in (BOS, EOS):
                continue
            words_list.append(w)
            seq = CHAR_BOS + CHAR_BOS + CHAR_BOS + w + CHAR_EOS
            for i in range(3, len(seq)):
                ch = seq[i]
                c1[ch] += 1
                c2[(seq[i - 1], ch)] += 1
                c3[(seq[i - 2 : i], ch)] += 1
                c4[(seq[i - 3 : i], ch)] += 1

        if not c1:
            self.unigrams = {CHAR_EOS: -2.0}
            self.n2, self.n3, self.n4 = {}, {}, {}
            self.bo2, self.bo3, self.bo4 = {}, {}, {}
            self.unk_char_logp = -6.0
            self.ref_avg_logp = -2.8
            return self

        # Order 1: character continuation + empirical smooth
        cont1: Counter[str] = Counter()
        for _prev, ch in c2:
            cont1[ch] += 1
        tot_c1 = sum(c1.values())
        tot_cont1 = sum(cont1.values())
        v_eff = max(len(c1) + 4, 8)
        p1: dict[str, float] = {}
        for ch, cnt in c1.items():
            p_emp = (cnt + 0.5) / float(tot_c1 + 0.5 * v_eff)
            p_kn = (cont1[ch] + 0.5) / float(tot_cont1 + 0.5 * v_eff) if tot_cont1 else p_emp
            p1[ch] = 0.5 * p_emp + 0.5 * p_kn
        p_unk = 0.5 / float(tot_c1 + 0.5 * v_eff)
        self.unigrams = {ch: round(_safe_log(p), 3) for ch, p in p1.items()}
        self.unk_char_logp = round(_safe_log(p_unk), 3)

        def _build_order(
            cnts: Counter[tuple[str, str]],
            lower_fn,
            max_keep: int,
        ) -> tuple[dict[str, dict[str, float]], dict[str, float], dict[tuple[str, str], float]]:
            discounts = _estimate_mkn_discounts(cnts.values())
            ctx_tot: Counter[str] = Counter()
            ctx_n1: Counter[str] = Counter()
            ctx_n2: Counter[str] = Counter()
            ctx_n3: Counter[str] = Counter()
            for (ctx, _ch), c in cnts.items():
                ctx_tot[ctx] += c
                if c == 1:
                    ctx_n1[ctx] += 1
                elif c == 2:
                    ctx_n2[ctx] += 1
                else:
                    ctx_n3[ctx] += 1

            gamma_map: dict[str, float] = {}
            for ctx, tot in ctx_tot.items():
                num = discounts[0] * ctx_n1[ctx] + discounts[1] * ctx_n2[ctx] + discounts[2] * ctx_n3[ctx]
                gamma_map[ctx] = min(max(num / float(tot), 1e-6), 0.999)

            full_probs: dict[tuple[str, str], float] = {}
            for (ctx, ch), c in cnts.items():
                d_val = _discount_for_count(c, discounts)
                prob = max(c - d_val, 0.0) / float(ctx_tot[ctx]) + gamma_map[ctx] * lower_fn(ch, ctx)
                full_probs[(ctx, ch)] = min(max(prob, 1e-12), 1.0)

            kept = sorted(cnts.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))[: max(0, int(max_keep))]
            table: dict[str, dict[str, float]] = {}
            bo: dict[str, float] = {}
            for (ctx, ch), _c in kept:
                table.setdefault(ctx, {})[ch] = round(_safe_log(full_probs[(ctx, ch)]), 3)
            for ctx in table:
                bo[ctx] = round(_safe_log(gamma_map[ctx]), 3)
            return table, bo, full_probs

        p2_table, bo2, p2_full = _build_order(c2, lambda ch, _ctx: p1.get(ch, p_unk), max_n2)
        p3_table, bo3, p3_full = _build_order(
            c3,
            lambda ch, ctx: p2_full.get((ctx[-1:], ch), p1.get(ch, p_unk)),
            max_n3,
        )
        p4_table, bo4, _p4_full = _build_order(
            c4,
            lambda ch, ctx: p3_full.get((ctx[-2:], ch), p2_full.get((ctx[-1:], ch), p1.get(ch, p_unk))),
            max_n4,
        )

        self.n2, self.bo2 = p2_table, bo2
        self.n3, self.bo3 = p3_table, bo3
        self.n4, self.bo4 = p4_table, bo4

        # Calibrate reference average per-char log-prob at unigram/bigram backoff level
        # (avoids in-sample 4-gram memorization bias so valid unseen OOV proper nouns score >= ref)
        sample_words = words_list[:4000]
        if sample_words:
            avgs_u = sorted(self.avg_word_char_log_prob(w, max_order=1) for w in sample_words)
            self.ref_avg_logp = round(avgs_u[len(avgs_u) // 2], 4)
        else:
            self.ref_avg_logp = -3.4
        return self

    def prune_ratio(self, keep_frac: float) -> None:
        """Proportionally prune higher-order char tables to help satisfy tight byte budgets."""
        frac = min(max(float(keep_frac), 0.0), 1.0)
        for attr_tbl, attr_bo in (("n4", "bo4"), ("n3", "bo3"), ("n2", "bo2")):
            tbl: dict[str, dict[str, float]] = getattr(self, attr_tbl)
            items = [(ctx, ch, lp) for ctx, row in tbl.items() for ch, lp in row.items()]
            if not items:
                continue
            items.sort(key=lambda x: (-x[2], x[0], x[1]))
            keep_n = int(len(items) * frac)
            new_tbl: dict[str, dict[str, float]] = {}
            for ctx, ch, lp in items[:keep_n]:
                new_tbl.setdefault(ctx, {})[ch] = lp
            old_bo: dict[str, float] = getattr(self, attr_bo)
            new_bo = {ctx: old_bo[ctx] for ctx in new_tbl if ctx in old_bo}
            setattr(self, attr_tbl, new_tbl)
            setattr(self, attr_bo, new_bo)

    def to_dict(self) -> dict[str, Any]:
        return {
            "u": self.unigrams,
            "n2": self.n2,
            "n3": self.n3,
            "n4": self.n4,
            "bo2": self.bo2,
            "bo3": self.bo3,
            "bo4": self.bo4,
            "unk": self.unk_char_logp,
            "ref": self.ref_avg_logp,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> Char4GramBackoffLM:
        d = data or {}
        return cls(
            unigrams=d.get("u"),
            n2=d.get("n2"),
            n3=d.get("n3"),
            n4=d.get("n4"),
            bo2=d.get("bo2"),
            bo3=d.get("bo3"),
            bo4=d.get("bo4"),
            unk_char_logp=float(d.get("unk", -7.5)),
            ref_avg_logp=float(d.get("ref", -2.2)),
        )


class ModifiedKneserNeyLM:
    """Zero-dependency Modified Kneser-Ney Interpolated 3-Gram + Character 4-Gram Backoff LM.

    Compact integer-indexed JSON + deterministic gzip serialization keeps 30k unigrams +
    45k bigrams + 35k trigrams + 4-gram character backoff well inside the < 1.5 MB `.json.gz`
    edge budget while unpacking into O(1) Python dicts at load time.
    """

    def __init__(
        self,
        unigrams: Mapping[str, float] | None = None,
        bigrams: Mapping[str, Mapping[str, float]] | None = None,
        backoff2: Mapping[str, float] | None = None,
        trigrams: Mapping[tuple[str, str], Mapping[str, float]] | None = None,
        backoff3: Mapping[tuple[str, str], float] | None = None,
        char_lm: Char4GramBackoffLM | None = None,
        *,
        unk_logp: float = -11.5,
        tail_uni_logp: float = -9.5,
        oov_ceil_logp: float = -7.0,
        char_slope: float = 2.5,
        default_char_backoff_weight: float = DEFAULT_CHAR_BACKOFF_WEIGHT,
        discounts2: tuple[float, float, float] = (0.5, 1.0, 1.5),
        discounts3: tuple[float, float, float] = (0.5, 1.0, 1.5),
        meta: Mapping[str, Any] | None = None,
    ) -> None:
        self.unigrams: dict[str, float] = {str(k): float(v) for k, v in (unigrams or {}).items()}
        self.bigrams: dict[str, dict[str, float]] = {
            str(a): {str(b): float(lp) for b, lp in m.items()} for a, m in (bigrams or {}).items()
        }
        self.backoff2: dict[str, float] = {str(k): float(v) for k, v in (backoff2 or {}).items()}
        self.trigrams: dict[tuple[str, str], dict[str, float]] = {
            (str(k[0]), str(k[1])): {str(w): float(lp) for w, lp in m.items()} for k, m in (trigrams or {}).items()
        }
        self.backoff3: dict[tuple[str, str], float] = {
            (str(k[0]), str(k[1])): float(v) for k, v in (backoff3 or {}).items()
        }
        self.char_lm: Char4GramBackoffLM = char_lm if char_lm is not None else Char4GramBackoffLM()
        self.unk_logp = float(unk_logp)
        self.tail_uni_logp = float(tail_uni_logp)
        self.oov_ceil_logp = float(oov_ceil_logp)
        self.char_slope = float(char_slope)
        self.default_char_backoff_weight = float(default_char_backoff_weight)
        self.discounts2 = (float(discounts2[0]), float(discounts2[1]), float(discounts2[2]))
        self.discounts3 = (float(discounts3[0]), float(discounts3[1]), float(discounts3[2]))
        self.meta: dict[str, Any] = dict(meta or {})

    @property
    def vocab_size(self) -> int:
        return len(self.unigrams)

    @property
    def bigram_count(self) -> int:
        return sum(len(v) for v in self.bigrams.values())

    @property
    def trigram_count(self) -> int:
        return sum(len(v) for v in self.trigrams.values())

    @property
    def char_ngram_count(self) -> int:
        return self.char_lm.num_entries

    @classmethod
    def from_texts(cls, texts: Iterable[str], **kwargs: Any) -> ModifiedKneserNeyLM:
        return cls().fit(texts, **kwargs)

    def oov_log_prob(self, word: str, *, char_backoff_weight: float | None = None) -> float:
        """Score an out-of-vocabulary word using calibrated 4-gram character backoff.

        When `char_backoff_weight == 0.0`, returns flat `self.unk_logp` (pure word LM ablation).
        When `char_backoff_weight > 0.0`, anchors OOV words smoothly around the unigram tail
        modulated by length-normalized Bengali/Banglish character 4-gram naturalness so genuine
        unseen proper nouns (e.g. FLEURS-bn) are not crushed while corrupted CTC gibberish is
        decisively penalized.
        """
        cw = self.default_char_backoff_weight if char_backoff_weight is None else max(0.0, float(char_backoff_weight))
        if cw <= 0.0 or self.char_lm.num_entries == 0:
            return self.unk_logp
        avg_clp = self.char_lm.avg_word_char_log_prob(word)
        alpha = min(cw, 1.0)
        base_oov = (1.0 - alpha) * self.unk_logp + alpha * self.tail_uni_logp
        lp = base_oov + cw * self.char_slope * (avg_clp - self.char_lm.ref_avg_logp)
        floor_lp = self.unk_logp - 8.0
        ceil_lp = min(self.oov_ceil_logp, -0.5)
        if lp < floor_lp:
            return floor_lp
        if lp > ceil_lp:
            return ceil_lp
        return lp

    def unigram_log_prob(self, word: str, *, char_backoff_weight: float | None = None) -> float:
        hit = self.unigrams.get(word)
        if hit is not None:
            return hit
        return self.oov_log_prob(word, char_backoff_weight=char_backoff_weight)

    def bigram_log_prob(
        self,
        word: str,
        prev: str | None = None,
        *,
        char_backoff_weight: float | None = None,
    ) -> float:
        if prev is None:
            return self.unigram_log_prob(word, char_backoff_weight=char_backoff_weight)
        row = self.bigrams.get(prev)
        if row is not None:
            hit = row.get(word)
            if hit is not None:
                return hit
            return min(0.0, self.backoff2.get(prev, 0.0) + self.unigram_log_prob(word, char_backoff_weight=char_backoff_weight))
        return self.unigram_log_prob(word, char_backoff_weight=char_backoff_weight)

    def word_log_prob(
        self,
        word: str,
        prev: str | None = None,
        prev2: str | None = None,
        *,
        char_backoff_weight: float | None = None,
    ) -> float:
        """O(1) Modified Kneser-Ney interpolated trigram -> bigram -> unigram/char-4gram log-prob."""
        if prev2 is not None and prev is not None:
            key3 = (prev2, prev)
            row3 = self.trigrams.get(key3)
            if row3 is not None:
                hit3 = row3.get(word)
                if hit3 is not None:
                    return hit3
                bo3 = self.backoff3.get(key3, 0.0)
                return min(0.0, bo3 + self.bigram_log_prob(word, prev, char_backoff_weight=char_backoff_weight))
        return self.bigram_log_prob(word, prev, char_backoff_weight=char_backoff_weight)

    def score_words(
        self,
        words: Sequence[str],
        *,
        include_eos: bool = True,
        char_backoff_weight: float | None = None,
    ) -> float:
        """Score a tokenized sequence under the Modified Kneser-Ney 3-gram + char-backoff LM."""
        if not words:
            return 0.0
        total = 0.0
        p2, p1 = BOS, BOS
        for w in words:
            total += self.word_log_prob(w, prev=p1, prev2=p2, char_backoff_weight=char_backoff_weight)
            p2, p1 = p1, w
        if include_eos:
            total += self.word_log_prob(EOS, prev=p1, prev2=p2, char_backoff_weight=char_backoff_weight)
        return total

    def score(
        self,
        text: str,
        *,
        include_eos: bool = True,
        char_backoff_weight: float | None = None,
    ) -> float:
        return self.score_words(
            tokenize_kn_text(text),
            include_eos=include_eos,
            char_backoff_weight=char_backoff_weight,
        )

    def count_oov_words(self, words: Sequence[str]) -> int:
        return sum(1 for w in words if w not in self.unigrams)

    def fit(
        self,
        texts: Iterable[str],
        *,
        max_unigrams: int = DEFAULT_MAX_UNIGRAMS,
        max_bigrams: int = DEFAULT_MAX_BIGRAMS,
        max_trigrams: int = DEFAULT_MAX_TRIGRAMS,
        min_unigram_count: int = 1,
        min_bigram_count: int = 1,
        min_trigram_count: int = 1,
        max_char_n2: int = 1600,
        max_char_n3: int = 3500,
        max_char_n4: int = 6000,
        max_gzip_bytes: int = DEFAULT_MAX_GZIP_BYTES,
        default_char_backoff_weight: float = DEFAULT_CHAR_BACKOFF_WEIGHT,
    ) -> ModifiedKneserNeyLM:
        """Fit Modified Kneser-Ney 3-gram word LM + 4-gram char backoff LM within gzip budget."""
        uni_cnt: Counter[str] = Counter()
        bi_cnt: Counter[tuple[str, str]] = Counter()
        tri_cnt: Counter[tuple[str, str, str]] = Counter()
        n_sents = 0

        for raw in texts:
            toks = tokenize_kn_text(str(raw))
            if not toks:
                continue
            n_sents += 1
            uni_cnt.update(toks)
            p2, p1 = BOS, BOS
            for w in (*toks, EOS):
                bi_cnt[(p1, w)] += 1
                tri_cnt[(p2, p1, w)] += 1
                p2, p1 = p1, w

        if not uni_cnt:
            self.unigrams = {EOS: -1.0}
            self.bigrams, self.backoff2 = {}, {}
            self.trigrams, self.backoff3 = {}, {}
            self.char_lm = Char4GramBackoffLM()
            self.meta = {"schema_version": 2, "train_sentences": 0, "total_tokens": 0}
            return self

        # 1. Exact continuation counts without allocating per-ngram sets
        uni_cont: Counter[str] = Counter()
        for _u, w in bi_cnt:
            uni_cont[w] += 1
        total_bi_types = max(len(bi_cnt), 1)

        bi_cont: Counter[tuple[str, str]] = Counter()
        for _u, v, w in tri_cnt:
            bi_cont[(v, w)] += 1

        # 2. Prune unigram vocabulary and compute true Kneser-Ney continuation P_KN1(w)
        kept_u = sorted(
            ((w, c) for w, c in uni_cnt.items() if c >= min_unigram_count),
            key=lambda kv: (-kv[1], -uni_cont[kv[0]], kv[0]),
        )[: max(1, int(max_unigrams))]
        vocab = {w for w, _ in kept_u}
        v_eff = max(len(vocab) + 2, 3)
        eps_u = 0.05

        p_kn1: dict[str, float] = {}
        denom_kn1 = float(total_bi_types) + eps_u * float(v_eff)
        for w, _c in kept_u:
            p_kn1[w] = (uni_cont[w] + eps_u) / denom_kn1
        p_eos = (uni_cont[EOS] + eps_u) / denom_kn1
        p_kn1[EOS] = p_eos
        p_unk = eps_u / denom_kn1

        uni_lps_sorted = sorted(_safe_log(p) for w, p in p_kn1.items() if w != EOS)
        min_uni_lp = uni_lps_sorted[0] if uni_lps_sorted else -10.5
        tail_idx = min(len(uni_lps_sorted) - 1, max(0, int(0.15 * len(uni_lps_sorted))))
        med_idx = min(len(uni_lps_sorted) - 1, len(uni_lps_sorted) // 2)

        self.unigrams = {w: round(_safe_log(p), 3) for w, p in p_kn1.items()}
        self.unk_logp = round(min(_safe_log(p_unk), min_uni_lp - 1.0), 4)
        self.tail_uni_logp = round(uni_lps_sorted[tail_idx] if uni_lps_sorted else -9.5, 4)
        self.oov_ceil_logp = round(min(uni_lps_sorted[med_idx] if uni_lps_sorted else -7.0, -1.0), 4)
        self.default_char_backoff_weight = float(default_char_backoff_weight)

        # 3. Order 2: Modified Kneser-Ney interpolated bigrams using continuation counts (raw for BOS)
        bi_eff_counts: dict[tuple[str, str], int] = {}
        for (v, w), raw_c in bi_cnt.items():
            bi_eff_counts[(v, w)] = raw_c if v == BOS else max(bi_cont.get((v, w), 0), 1)
        self.discounts2 = _estimate_mkn_discounts(bi_eff_counts.values())

        bi_ctx_tot: Counter[str] = Counter()
        bi_ctx_n1: Counter[str] = Counter()
        bi_ctx_n2: Counter[str] = Counter()
        bi_ctx_n3: Counter[str] = Counter()
        for (v, _w), c in bi_eff_counts.items():
            bi_ctx_tot[v] += c
            if c == 1:
                bi_ctx_n1[v] += 1
            elif c == 2:
                bi_ctx_n2[v] += 1
            else:
                bi_ctx_n3[v] += 1

        gamma2: dict[str, float] = {}
        for v, tot in bi_ctx_tot.items():
            num = self.discounts2[0] * bi_ctx_n1[v] + self.discounts2[1] * bi_ctx_n2[v] + self.discounts2[2] * bi_ctx_n3[v]
            gamma2[v] = min(max(num / float(tot), 1e-6), 0.999)

        def _p_kn2_exact(v: str, w: str) -> float:
            c = bi_eff_counts.get((v, w), 0)
            p_low = p_kn1.get(w, p_unk)
            if c <= 0 or v not in bi_ctx_tot:
                return gamma2.get(v, 1.0) * p_low
            d_val = _discount_for_count(c, self.discounts2)
            return min(max(max(c - d_val, 0.0) / float(bi_ctx_tot[v]) + gamma2[v] * p_low, 1e-12), 1.0)

        cand_bi = sorted(
            (
                ((v, w), raw_c)
                for (v, w), raw_c in bi_cnt.items()
                if raw_c >= min_bigram_count and (v == BOS or v in vocab) and (w == EOS or w in vocab)
            ),
            key=lambda kv: (-kv[1], kv[0][0], kv[0][1]),
        )[: max(0, int(max_bigrams))]

        self.bigrams = {}
        self.backoff2 = {}
        for (v, w), _raw_c in cand_bi:
            self.bigrams.setdefault(v, {})[w] = round(_safe_log(_p_kn2_exact(v, w)), 3)
        for v in self.bigrams:
            self.backoff2[v] = round(_safe_log(gamma2[v]), 3)

        # 4. Order 3: Modified Kneser-Ney interpolated trigrams using raw counts
        self.discounts3 = _estimate_mkn_discounts(tri_cnt.values())
        tri_ctx_tot: Counter[tuple[str, str]] = Counter()
        tri_ctx_n1: Counter[tuple[str, str]] = Counter()
        tri_ctx_n2: Counter[tuple[str, str]] = Counter()
        tri_ctx_n3: Counter[tuple[str, str]] = Counter()
        for (u, v, _w), c in tri_cnt.items():
            ctx = (u, v)
            tri_ctx_tot[ctx] += c
            if c == 1:
                tri_ctx_n1[ctx] += 1
            elif c == 2:
                tri_ctx_n2[ctx] += 1
            else:
                tri_ctx_n3[ctx] += 1

        gamma3: dict[tuple[str, str], float] = {}
        for ctx, tot in tri_ctx_tot.items():
            num = self.discounts3[0] * tri_ctx_n1[ctx] + self.discounts3[1] * tri_ctx_n2[ctx] + self.discounts3[2] * tri_ctx_n3[ctx]
            gamma3[ctx] = min(max(num / float(tot), 1e-6), 0.999)

        cand_tri = sorted(
            (
                ((u, v, w), c)
                for (u, v, w), c in tri_cnt.items()
                if c >= min_trigram_count
                and (u == BOS or u in vocab)
                and (v == BOS or v in vocab)
                and (w == EOS or w in vocab)
            ),
            key=lambda kv: (-kv[1], kv[0][0], kv[0][1], kv[0][2]),
        )[: max(0, int(max_trigrams))]

        self.trigrams = {}
        self.backoff3 = {}
        for (u, v, w), c in cand_tri:
            ctx = (u, v)
            d_val = _discount_for_count(c, self.discounts3)
            p_val = max(c - d_val, 0.0) / float(tri_ctx_tot[ctx]) + gamma3[ctx] * _p_kn2_exact(v, w)
            self.trigrams.setdefault(ctx, {})[w] = round(_safe_log(min(max(p_val, 1e-12), 1.0)), 3)
        for ctx in self.trigrams:
            self.backoff3[ctx] = round(_safe_log(gamma3[ctx]), 3)

        # 5. Fit 4-gram character backoff LM on word types for OOV proper-noun smoothing
        self.char_lm = Char4GramBackoffLM().fit(
            uni_cnt,
            max_n2=max_char_n2,
            max_n3=max_char_n3,
            max_n4=max_char_n4,
        )

        self.meta = {
            "schema_version": 2,
            "model_type": "modified_kneser_ney_3gram_char4_backoff",
            "train_sentences": n_sents,
            "total_tokens": int(sum(uni_cnt.values())),
            "discounts2": list(self.discounts2),
            "discounts3": list(self.discounts3),
        }

        # 6. Enforce strict gzipped JSON size budget (< 1.5 MB by default)
        if max_gzip_bytes > 0 and len(self.to_gzip_bytes()) > max_gzip_bytes:
            tk = len(cand_tri)
            while tk > 0 and len(self.to_gzip_bytes()) > max_gzip_bytes:
                tk = int(tk * 0.70)
                allow_t = {tri for tri, _ in cand_tri[:tk]}
                new_t: dict[tuple[str, str], dict[str, float]] = {}
                for (u, v), row in self.trigrams.items():
                    kept_r = {w: lp for w, lp in row.items() if (u, v, w) in allow_t}
                    if kept_r:
                        new_t[(u, v)] = kept_r
                self.trigrams = new_t
                self.backoff3 = {k: bo for k, bo in self.backoff3.items() if k in self.trigrams}

            bk = len(cand_bi)
            while bk > 0 and len(self.to_gzip_bytes()) > max_gzip_bytes:
                bk = int(bk * 0.70)
                allow_b = {bi for bi, _ in cand_bi[:bk]}
                new_b: dict[str, dict[str, float]] = {}
                for v, row in self.bigrams.items():
                    kept_r = {w: lp for w, lp in row.items() if (v, w) in allow_b}
                    if kept_r:
                        new_b[v] = kept_r
                self.bigrams = new_b
                self.backoff2 = {k: bo for k, bo in self.backoff2.items() if k in self.bigrams}

            char_prune_steps = 0
            while char_prune_steps < 5 and len(self.to_gzip_bytes()) > max_gzip_bytes:
                self.char_lm.prune_ratio(0.65)
                char_prune_steps += 1

            uk = len(kept_u)
            while uk > 8 and len(self.to_gzip_bytes()) > max_gzip_bytes:
                uk = max(8, int(uk * 0.72))
                allow_u = {u for u, _ in kept_u[:uk]} | {EOS}
                self.unigrams = {w: lp for w, lp in self.unigrams.items() if w in allow_u}

        return self

    def to_dict(self) -> dict[str, Any]:
        """Serialize into compact integer-indexed JSON dictionary."""
        vocab_set: set[str] = set(self.unigrams.keys()) | {BOS, EOS}
        for v, row in self.bigrams.items():
            vocab_set.add(v)
            vocab_set.update(row.keys())
        for (u, v), row in self.trigrams.items():
            vocab_set.add(u)
            vocab_set.add(v)
            vocab_set.update(row.keys())

        ordered_vocab = [BOS, EOS] + sorted(w for w in vocab_set if w not in (BOS, EOS))
        w2i = {w: idx for idx, w in enumerate(ordered_vocab)}

        u_arr = [[w2i[w], lp] for w, lp in sorted(self.unigrams.items())]
        b_arr = [
            [
                w2i[v],
                [[w2i[w], lp] for w, lp in sorted(row.items())],
                self.backoff2.get(v, 0.0),
            ]
            for v, row in sorted(self.bigrams.items())
            if row
        ]
        t_arr = [
            [
                w2i[u],
                w2i[v],
                [[w2i[w], lp] for w, lp in sorted(row.items())],
                self.backoff3.get((u, v), 0.0),
            ]
            for (u, v), row in sorted(self.trigrams.items())
            if row
        ]
        return {
            "schema_version": 2,
            "v": ordered_vocab,
            "u": u_arr,
            "b": b_arr,
            "t": t_arr,
            "c": self.char_lm.to_dict(),
            "unk": self.unk_logp,
            "tail": self.tail_uni_logp,
            "ceil": self.oov_ceil_logp,
            "slope": self.char_slope,
            "cw": self.default_char_backoff_weight,
            "d2": list(self.discounts2),
            "d3": list(self.discounts3),
            "meta": {
                **self.meta,
                "vocab_size": self.vocab_size,
                "bigram_count": self.bigram_count,
                "trigram_count": self.trigram_count,
                "char_ngram_count": self.char_ngram_count,
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModifiedKneserNeyLM:
        vocab = [str(w) for w in (data.get("v") or [])]
        unigrams: dict[str, float] = {}
        for wid, lp in data.get("u") or []:
            unigrams[vocab[int(wid)]] = float(lp)

        bigrams: dict[str, dict[str, float]] = {}
        backoff2: dict[str, float] = {}
        for entry in data.get("b") or []:
            vid, pairs, bo = int(entry[0]), entry[1], float(entry[2])
            v = vocab[vid]
            bigrams[v] = {vocab[int(wid)]: float(lp) for wid, lp in pairs}
            backoff2[v] = bo

        trigrams: dict[tuple[str, str], dict[str, float]] = {}
        backoff3: dict[tuple[str, str], float] = {}
        for entry in data.get("t") or []:
            uid, vid, pairs, bo = int(entry[0]), int(entry[1]), entry[2], float(entry[3])
            ctx = (vocab[uid], vocab[vid])
            trigrams[ctx] = {vocab[int(wid)]: float(lp) for wid, lp in pairs}
            backoff3[ctx] = bo

        d2 = data.get("d2") or [0.5, 1.0, 1.5]
        d3 = data.get("d3") or [0.5, 1.0, 1.5]
        return cls(
            unigrams=unigrams,
            bigrams=bigrams,
            backoff2=backoff2,
            trigrams=trigrams,
            backoff3=backoff3,
            char_lm=Char4GramBackoffLM.from_dict(data.get("c")),
            unk_logp=float(data.get("unk", -11.5)),
            tail_uni_logp=float(data.get("tail", -9.5)),
            oov_ceil_logp=float(data.get("ceil", -7.0)),
            char_slope=float(data.get("slope", 2.5)),
            default_char_backoff_weight=float(data.get("cw", DEFAULT_CHAR_BACKOFF_WEIGHT)),
            discounts2=(float(d2[0]), float(d2[1]), float(d2[2])),
            discounts3=(float(d3[0]), float(d3[1]), float(d3[2])),
            meta=dict(data.get("meta") or {}),
        )

    def to_json_bytes(self) -> bytes:
        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")

    def to_gzip_bytes(self, *, compresslevel: int = 6) -> bytes:
        return gzip.compress(self.to_json_bytes(), compresslevel=int(compresslevel), mtime=0)

    def save(self, path: str | Path, *, compress: bool | None = None, compresslevel: int = 6) -> int:
        """Save model to `.json.gz` (default when path ends with `.gz`) or plain `.json`."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        use_gz = out.suffix.lower() == ".gz" if compress is None else bool(compress)
        raw = self.to_gzip_bytes(compresslevel=compresslevel) if use_gz else self.to_json_bytes()
        out.write_bytes(raw)
        return len(raw)

    @classmethod
    def load(cls, path: str | Path) -> ModifiedKneserNeyLM:
        """Load model transparently from `.json.gz` or plain `.json`."""
        raw = Path(path).read_bytes()
        if raw.startswith(_GZIP_MAGIC):
            raw = gzip.decompress(raw)
        return cls.from_dict(json.loads(raw.decode("utf-8")))


def rescore_ctc_nbest_with_kn_lm(
    nbest_hyps: Sequence[tuple[str, float] | Mapping[str, Any]],
    lm: ModifiedKneserNeyLM | None,
    lm_weight: float = 0.25,
    word_bonus: float = 0.15,
    char_backoff_weight: float = DEFAULT_CHAR_BACKOFF_WEIGHT,
    *,
    include_eos: bool = True,
) -> list[dict[str, Any]]:
    """Rescore CTC N-best hypotheses using `ModifiedKneserNeyLM` with 4-gram character backoff.

    Accepts either `(text, acoustic_score)` pairs or `shobdo_ear` N-best dicts containing
    `{"text": ..., "acoustic_score": ...}`. Merges duplicate NFC-normalized texts via log-sum-exp.
    """
    merged: dict[str, float] = {}
    for item in nbest_hyps:
        if isinstance(item, Mapping):
            raw_text = str(item.get("text") or "")
            ac_score = float(item.get("acoustic_score", item.get("score", 0.0)))
        else:
            raw_text = str(item[0] or "")
            ac_score = float(item[1])
        norm = normalize_kn_text(raw_text)
        merged[norm] = _log_add(merged[norm], ac_score) if norm in merged else ac_score

    lw = float(lm_weight)
    wb = float(word_bonus)
    cw = float(char_backoff_weight)

    scored: list[dict[str, Any]] = []
    for norm_text, ac_score in merged.items():
        toks = tokenize_kn_text(norm_text)
        if lm is not None and toks:
            lm_score = lm.score_words(toks, include_eos=include_eos, char_backoff_weight=cw)
            oov_count = lm.count_oov_words(toks)
        else:
            lm_score = 0.0
            oov_count = 0
        total_score = ac_score + (lw * lm_score if lm is not None else 0.0) + wb * float(len(toks))
        scored.append({
            "text": norm_text,
            "score": total_score,
            "acoustic_score": ac_score,
            "lm_score": lm_score,
            "word_count": len(toks),
            "oov_count": oov_count,
        })

    scored.sort(key=lambda r: (-r["score"], -r["acoustic_score"], r["text"]))
    return scored


def decode_ctc_nbest_with_kn_lm(
    log_probs: Sequence[Sequence[float]],
    pieces: Sequence[str],
    lm: ModifiedKneserNeyLM | None = None,
    *,
    blank_id: int = 0,
    beam_size: int = 8,
    lm_weight: float = 0.25,
    word_bonus: float = 0.15,
    char_backoff_weight: float = DEFAULT_CHAR_BACKOFF_WEIGHT,
    return_nbest: bool = False,
) -> str | list[dict[str, Any]]:
    """Run pure-Python CTC prefix beam search and rescore N-best via `ModifiedKneserNeyLM`."""
    from shobdo_ear.lm_rescore import ctc_prefix_beam_with_lm

    nbest = ctc_prefix_beam_with_lm(
        log_probs,
        pieces,
        blank_id=blank_id,
        beam_size=beam_size,
        lm=None,
        lm_weight=0.0,
        word_bonus=0.0,
        return_nbest=True,
    )
    if not nbest:
        return [] if return_nbest else ""
    use_lm = lm is not None and (float(lm_weight) != 0.0 or float(word_bonus) != 0.0)
    ranked = rescore_ctc_nbest_with_kn_lm(
        nbest,
        lm if use_lm else None,
        lm_weight=lm_weight if use_lm else 0.0,
        word_bonus=word_bonus if use_lm else 0.0,
        char_backoff_weight=char_backoff_weight,
    )
    return ranked if return_nbest else (ranked[0]["text"] if ranked else "")


__all__ = [
    "BOS",
    "CHAR_BOS",
    "CHAR_EOS",
    "Char4GramBackoffLM",
    "DEFAULT_CHAR_BACKOFF_WEIGHT",
    "DEFAULT_MAX_BIGRAMS",
    "DEFAULT_MAX_GZIP_BYTES",
    "DEFAULT_MAX_TRIGRAMS",
    "DEFAULT_MAX_UNIGRAMS",
    "EOS",
    "ModifiedKneserNeyLM",
    "ctc_confidence_metrics",
    "ctc_greedy_decode",
    "ctc_prefix_beam_decode",
    "decode_ctc_nbest_with_kn_lm",
    "normalize_kn_text",
    "rescore_ctc_nbest_with_kn_lm",
    "tokenize_kn_text",
]
