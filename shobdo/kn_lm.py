"""Zero-dependency pure-Python Modified Kneser-Ney Interpolated 3-Gram + Character 4-Gram Backoff LM."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
import gzip, json, math, re
from pathlib import Path
from typing import Any
from shobdo_ear.decode import ctc_confidence_metrics, ctc_greedy_decode, ctc_prefix_beam_decode
from shobdo_ear.frontend import _log_add
from shobdo_ear.vocab import normalize_transcript_nfc

BOS, EOS, CHAR_BOS, CHAR_EOS = "<s>", "</s>", "^", "$"
DEFAULT_MAX_GZIP_BYTES, DEFAULT_MAX_UNIGRAMS, DEFAULT_MAX_BIGRAMS, DEFAULT_MAX_TRIGRAMS, DEFAULT_CHAR_BACKOFF_WEIGHT = 1_480_000, 30_000, 45_000, 35_000, 0.70
_TOKEN_RE = re.compile(r"[\u0980-\u09ff]+|[a-z0-9]+(?:[-'][a-z0-9]+)*")
_GZIP_MAGIC, _LOG_MIN, _BN_MATRAS, _BN_HASANTA, _BN_SIGNS = b"\x1f\x8b", -28.0, frozenset("\u09be\u09bf\u09c0\u09c1\u09c2\u09c3\u09c4\u09c7\u09c8\u09cb\u09cc\u09d7"), "\u09cd", frozenset("\u0981\u0982\u0983")

def _bangla_orthography_penalty_per_char(word: str) -> float:
    """Return non-positive structural penalty per char for impossible Bengali CTC glitch clusters."""
    if not word: return -4.0
    v = (1.5 if (word[0] in _BN_MATRAS or word[0] == _BN_HASANTA or word[0] in _BN_SIGNS) else 0.0) + (1.0 if word[-1] == _BN_HASANTA else 0.0)
    for a, b in zip(word, word[1:]):
        if a == _BN_HASANTA and b == _BN_HASANTA: v += 2.5
        elif (a in _BN_MATRAS and b == _BN_HASANTA) or (a in _BN_MATRAS and b in _BN_MATRAS) or (a == _BN_HASANTA and b in _BN_MATRAS): v += 2.0
        elif a in _BN_SIGNS and b == _BN_HASANTA: v += 1.5
    return 0.0 if v <= 0.0 else -min(6.0, 2.2 * v / float(max(len(word), 1)))

def normalize_kn_text(text: str) -> str: return normalize_transcript_nfc(str(text or ""))
def tokenize_kn_text(text: str) -> list[str]: return _TOKEN_RE.findall(normalize_kn_text(text).lower())

def _estimate_mkn_discounts(counts: Iterable[int]) -> tuple[float, float, float]:
    n1 = n2 = n3 = n4 = 0
    for c in counts:
        if c == 1: n1 += 1
        elif c == 2: n2 += 1
        elif c == 3: n3 += 1
        elif c == 4: n4 += 1
    y = min(max((n1 / float(n1 + 2 * n2)) if (n1 > 0 and n2 > 0) else 0.5, 0.05), 0.95)
    d1 = min(max((1.0 - 2.0 * y * (n2 / float(n1))) if (n1 > 0 and n2 > 0) else 0.50, 0.15), 0.92)
    d2 = min(max((2.0 - 3.0 * y * (n3 / float(n2))) if (n2 > 0 and n3 > 0) else 1.00, max(d1, 0.35)), 1.85)
    return (round(d1, 4), round(d2, 4), round(min(max((3.0 - 4.0 * y * (n4 / float(n3))) if (n3 > 0 and n4 > 0) else 1.50, max(d2, 0.55)), 2.75), 4))

def _discount_for_count(count: int, d: tuple[float, float, float]) -> float: return 0.0 if count <= 0 else (d[0] if count == 1 else (d[1] if count == 2 else d[2]))
def _safe_log(prob: float) -> float: return _LOG_MIN if prob <= 1e-12 else (0.0 if prob >= 1.0 else math.log(prob))

def _mkn_ctx_stats(ctx_counts: Iterable[tuple[Any, int]]) -> tuple[tuple[float, float, float], Counter[Any], dict[Any, float]]:
    pairs = list(ctx_counts); disc = _estimate_mkn_discounts(c for _, c in pairs); tot, n1, n2, n3 = Counter(), Counter(), Counter(), Counter()
    for ctx, c in pairs: tot[ctx] += c; (n1 if c == 1 else (n2 if c == 2 else n3))[ctx] += 1
    return disc, tot, {ctx: min(max((disc[0] * n1[ctx] + disc[1] * n2[ctx] + disc[2] * n3[ctx]) / float(t), 1e-6), 0.999) for ctx, t in tot.items()}

class Char4GramBackoffLM:
    """Compact pure-Python 4-gram character Kneser-Ney/backoff LM for OOV word scoring."""
    def __init__(self, unigrams=None, n2=None, n3=None, n4=None, bo2=None, bo3=None, bo4=None, *, unk_char_logp: float = -7.5, ref_avg_logp: float = -2.2) -> None:
        self.unigrams = {str(k): float(v) for k, v in (unigrams or {}).items()}
        self.n2, self.n3, self.n4 = ({str(k): {str(c): float(v) for c, v in m.items()} for k, m in (tbl or {}).items()} for tbl in (n2, n3, n4))
        self.bo2, self.bo3, self.bo4 = ({str(k): float(v) for k, v in (b or {}).items()} for b in (bo2, bo3, bo4))
        self.unk_char_logp, self.ref_avg_logp = float(unk_char_logp), float(ref_avg_logp)

    @property
    def num_entries(self) -> int: return len(self.unigrams) + sum(len(m) for t in (self.n2, self.n3, self.n4) for m in t.values())

    def char_log_prob(self, ch: str, ctx: str) -> float:
        for order_n, tbl, bo in ((3, self.n4, self.bo4), (2, self.n3, self.bo3), (1, self.n2, self.bo2)):
            if len(ctx) >= order_n and (row := tbl.get(sub := ctx[-order_n:])) is not None:
                return row[ch] if ch in row else min(0.0, bo.get(sub, 0.0) + self.char_log_prob(ch, sub[1:]))
        return self.unigrams.get(ch, self.unk_char_logp)

    def avg_word_char_log_prob(self, word: str, *, max_order: int = 4) -> float:
        if not (w := normalize_kn_text(word).lower()): return self.unk_char_logp
        padded, n_steps, ctx_len = CHAR_BOS * 3 + w + CHAR_EOS, len(w) + 1, max(0, min(int(max_order) - 1, 3))
        return (sum(self.char_log_prob(padded[i], padded[i - ctx_len : i] if ctx_len > 0 else "") for i in range(3, 3 + n_steps)) / float(n_steps)) + _bangla_orthography_penalty_per_char(w)

    def fit(self, word_counts: Mapping[str, int], *, max_n2: int = 1600, max_n3: int = 3500, max_n4: int = 6000) -> Char4GramBackoffLM:
        c1, c2, c3, c4, words_list = Counter(), Counter(), Counter(), Counter(), []
        for raw_w in word_counts:
            if not (w := normalize_kn_text(raw_w).lower()) or w in (BOS, EOS): continue
            words_list.append(w); seq = CHAR_BOS * 3 + w + CHAR_EOS
            for i in range(3, len(seq)): ch = seq[i]; c1[ch] += 1; c2[(seq[i - 1], ch)] += 1; c3[(seq[i - 2 : i], ch)] += 1; c4[(seq[i - 3 : i], ch)] += 1
        if not c1:
            self.unigrams, self.n2, self.n3, self.n4, self.bo2, self.bo3, self.bo4, self.unk_char_logp, self.ref_avg_logp = {CHAR_EOS: -2.0}, {}, {}, {}, {}, {}, {}, -6.0, -2.8
            return self
        cont1, tot_c1 = Counter(ch for _p, ch in c2), sum(c1.values())
        tot_cont1, v_eff = sum(cont1.values()), max(len(c1) + 4, 8)
        p1 = {ch: 0.5 * ((cnt + 0.5) / float(tot_c1 + 0.5 * v_eff)) + 0.5 * (((cont1[ch] + 0.5) / float(tot_cont1 + 0.5 * v_eff)) if tot_cont1 else ((cnt + 0.5) / float(tot_c1 + 0.5 * v_eff))) for ch, cnt in c1.items()}
        p_unk = 0.5 / float(tot_c1 + 0.5 * v_eff)
        self.unigrams, self.unk_char_logp = {ch: round(_safe_log(p), 3) for ch, p in p1.items()}, round(_safe_log(p_unk), 3)

        def _build_order(cnts: Counter[tuple[str, str]], lower_fn, max_keep: int):
            disc, ctx_tot, gamma = _mkn_ctx_stats((ctx, c) for (ctx, _), c in cnts.items())
            full = {(ctx, ch): min(max(max(c - _discount_for_count(c, disc), 0.0) / float(ctx_tot[ctx]) + gamma[ctx] * lower_fn(ch, ctx), 1e-12), 1.0) for (ctx, ch), c in cnts.items()}
            tbl: dict[str, dict[str, float]] = {}
            for (ctx, ch), _ in sorted(cnts.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))[: max(0, int(max_keep))]: tbl.setdefault(ctx, {})[ch] = round(_safe_log(full[(ctx, ch)]), 3)
            return tbl, {ctx: round(_safe_log(gamma[ctx]), 3) for ctx in tbl}, full

        self.n2, self.bo2, p2_full = _build_order(c2, lambda ch, _: p1.get(ch, p_unk), max_n2)
        self.n3, self.bo3, p3_full = _build_order(c3, lambda ch, ctx: p2_full.get((ctx[-1:], ch), p1.get(ch, p_unk)), max_n3)
        self.n4, self.bo4, _ = _build_order(c4, lambda ch, ctx: p3_full.get((ctx[-2:], ch), p2_full.get((ctx[-1:], ch), p1.get(ch, p_unk))), max_n4)
        sample = words_list[:4000]
        self.ref_avg_logp = round(sorted(self.avg_word_char_log_prob(w, max_order=1) for w in sample)[len(sample) // 2], 4) if sample else -3.4
        return self

    def prune_ratio(self, keep_frac: float) -> None:
        frac = min(max(float(keep_frac), 0.0), 1.0)
        for at, ab in (("n4", "bo4"), ("n3", "bo3"), ("n2", "bo2")):
            if not (items := sorted(((ctx, ch, lp) for ctx, row in getattr(self, at).items() for ch, lp in row.items()), key=lambda x: (-x[2], x[0], x[1]))): continue
            nt: dict[str, dict[str, float]] = {}
            for ctx, ch, lp in items[: int(len(items) * frac)]: nt.setdefault(ctx, {})[ch] = lp
            setattr(self, at, nt); ob = getattr(self, ab); setattr(self, ab, {c: ob[c] for c in nt if c in ob})

    def to_dict(self) -> dict[str, Any]:
        return {"u": self.unigrams, "n2": self.n2, "n3": self.n3, "n4": self.n4, "bo2": self.bo2, "bo3": self.bo3, "bo4": self.bo4, "unk": self.unk_char_logp, "ref": self.ref_avg_logp}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> Char4GramBackoffLM:
        d = data or {}
        return cls(unigrams=d.get("u"), n2=d.get("n2"), n3=d.get("n3"), n4=d.get("n4"), bo2=d.get("bo2"), bo3=d.get("bo3"), bo4=d.get("bo4"), unk_char_logp=float(d.get("unk", -7.5)), ref_avg_logp=float(d.get("ref", -2.2)))

class ModifiedKneserNeyLM:
    """Zero-dependency Modified Kneser-Ney Interpolated 3-Gram + Character 4-Gram Backoff LM."""
    def __init__(self, unigrams=None, bigrams=None, backoff2=None, trigrams=None, backoff3=None, char_lm=None, *, unk_logp: float = -11.5, tail_uni_logp: float = -9.5, oov_ceil_logp: float = -7.0, char_slope: float = 2.5, default_char_backoff_weight: float = DEFAULT_CHAR_BACKOFF_WEIGHT, discounts2=(0.5, 1.0, 1.5), discounts3=(0.5, 1.0, 1.5), meta: Mapping[str, Any] | None = None) -> None:
        self.unigrams = {str(k): float(v) for k, v in (unigrams or {}).items()}
        self.bigrams = {str(a): {str(b): float(lp) for b, lp in m.items()} for a, m in (bigrams or {}).items()}
        self.backoff2 = {str(k): float(v) for k, v in (backoff2 or {}).items()}
        self.trigrams = {(str(k[0]), str(k[1])): {str(w): float(lp) for w, lp in m.items()} for k, m in (trigrams or {}).items()}
        self.backoff3 = {(str(k[0]), str(k[1])): float(v) for k, v in (backoff3 or {}).items()}
        self.char_lm = char_lm if char_lm is not None else Char4GramBackoffLM()
        self.unk_logp, self.tail_uni_logp, self.oov_ceil_logp = float(unk_logp), float(tail_uni_logp), float(oov_ceil_logp)
        self.char_slope, self.default_char_backoff_weight = float(char_slope), float(default_char_backoff_weight)
        self.discounts2, self.discounts3, self.meta = tuple(map(float, discounts2[:3])), tuple(map(float, discounts3[:3])), dict(meta or {})

    @property
    def vocab_size(self) -> int: return len(self.unigrams)
    @property
    def bigram_count(self) -> int: return sum(len(v) for v in self.bigrams.values())
    @property
    def trigram_count(self) -> int: return sum(len(v) for v in self.trigrams.values())
    @property
    def char_ngram_count(self) -> int: return self.char_lm.num_entries
    @classmethod
    def from_texts(cls, texts: Iterable[str], **kwargs: Any) -> ModifiedKneserNeyLM: return cls().fit(texts, **kwargs)

    def oov_log_prob(self, word: str, *, char_backoff_weight: float | None = None) -> float:
        cw = self.default_char_backoff_weight if char_backoff_weight is None else max(0.0, float(char_backoff_weight))
        if cw <= 0.0 or self.char_lm.num_entries == 0: return self.unk_logp
        alpha = min(cw, 1.0)
        return min(min(self.oov_ceil_logp, -0.5), max(self.unk_logp - 8.0, (1.0 - alpha) * self.unk_logp + alpha * self.tail_uni_logp + cw * self.char_slope * (self.char_lm.avg_word_char_log_prob(word) - self.char_lm.ref_avg_logp)))

    def unigram_log_prob(self, word: str, *, char_backoff_weight: float | None = None) -> float:
        return hit if (hit := self.unigrams.get(word)) is not None else self.oov_log_prob(word, char_backoff_weight=char_backoff_weight)

    def bigram_log_prob(self, word: str, prev: str | None = None, *, char_backoff_weight: float | None = None) -> float:
        if prev is not None and (row := self.bigrams.get(prev)) is not None:
            return row[word] if word in row else min(0.0, self.backoff2.get(prev, 0.0) + self.unigram_log_prob(word, char_backoff_weight=char_backoff_weight))
        return self.unigram_log_prob(word, char_backoff_weight=char_backoff_weight)

    def word_log_prob(self, word: str, prev: str | None = None, prev2: str | None = None, *, char_backoff_weight: float | None = None) -> float:
        if prev2 is not None and prev is not None and (row3 := self.trigrams.get(key3 := (prev2, prev))) is not None:
            return row3[word] if word in row3 else min(0.0, self.backoff3.get(key3, 0.0) + self.bigram_log_prob(word, prev, char_backoff_weight=char_backoff_weight))
        return self.bigram_log_prob(word, prev, char_backoff_weight=char_backoff_weight)

    def score_words(self, words: Sequence[str], *, include_eos: bool = True, char_backoff_weight: float | None = None) -> float:
        if not words: return 0.0
        total, p2, p1 = 0.0, BOS, BOS
        for w in words: total += self.word_log_prob(w, prev=p1, prev2=p2, char_backoff_weight=char_backoff_weight); p2, p1 = p1, w
        return total + (self.word_log_prob(EOS, prev=p1, prev2=p2, char_backoff_weight=char_backoff_weight) if include_eos else 0.0)

    def score(self, text: str, *, include_eos: bool = True, char_backoff_weight: float | None = None) -> float:
        return self.score_words(tokenize_kn_text(text), include_eos=include_eos, char_backoff_weight=char_backoff_weight)

    def count_oov_words(self, words: Sequence[str]) -> int: return sum(1 for w in words if w not in self.unigrams)

    def fit(self, texts: Iterable[str], *, max_unigrams: int = DEFAULT_MAX_UNIGRAMS, max_bigrams: int = DEFAULT_MAX_BIGRAMS, max_trigrams: int = DEFAULT_MAX_TRIGRAMS, min_unigram_count: int = 1, min_bigram_count: int = 1, min_trigram_count: int = 1, max_char_n2: int = 1600, max_char_n3: int = 3500, max_char_n4: int = 6000, max_gzip_bytes: int = DEFAULT_MAX_GZIP_BYTES, default_char_backoff_weight: float = DEFAULT_CHAR_BACKOFF_WEIGHT) -> ModifiedKneserNeyLM:
        uni_cnt, bi_cnt, tri_cnt, n_sents = Counter(), Counter(), Counter(), 0
        for raw in texts:
            if not (toks := tokenize_kn_text(str(raw))): continue
            n_sents += 1; uni_cnt.update(toks); p2, p1 = BOS, BOS
            for w in (*toks, EOS): bi_cnt[(p1, w)] += 1; tri_cnt[(p2, p1, w)] += 1; p2, p1 = p1, w
        if not uni_cnt:
            self.unigrams, self.bigrams, self.backoff2, self.trigrams, self.backoff3, self.char_lm, self.meta = {EOS: -1.0}, {}, {}, {}, {}, Char4GramBackoffLM(), {"schema_version": 2, "train_sentences": 0, "total_tokens": 0}
            return self
        uni_cont, bi_cont, total_bi_types, eps_u = Counter(w for _u, w in bi_cnt), Counter((v, w) for _u, v, w in tri_cnt), max(len(bi_cnt), 1), 0.05
        kept_u = sorted(((w, c) for w, c in uni_cnt.items() if c >= min_unigram_count), key=lambda kv: (-kv[1], -uni_cont[kv[0]], kv[0]))[: max(1, int(max_unigrams))]
        vocab = {w for w, _ in kept_u}; denom_kn1 = float(total_bi_types) + eps_u * float(max(len(vocab) + 2, 3))
        p_kn1, p_unk = {**{w: (uni_cont[w] + eps_u) / denom_kn1 for w, _ in kept_u}, EOS: (uni_cont[EOS] + eps_u) / denom_kn1}, eps_u / denom_kn1
        uni_lps = sorted(_safe_log(p) for w, p in p_kn1.items() if w != EOS)
        self.unigrams, self.default_char_backoff_weight = {w: round(_safe_log(p), 3) for w, p in p_kn1.items()}, float(default_char_backoff_weight)
        self.unk_logp = round(min(_safe_log(p_unk), (uni_lps[0] if uni_lps else -10.5) - 1.0), 4)
        self.tail_uni_logp = round(uni_lps[min(len(uni_lps) - 1, max(0, int(0.15 * len(uni_lps))))] if uni_lps else -9.5, 4)
        self.oov_ceil_logp = round(min(uni_lps[min(len(uni_lps) - 1, len(uni_lps) // 2)] if uni_lps else -7.0, -1.0), 4)
        bi_eff = {(v, w): (rc if v == BOS else max(bi_cont.get((v, w), 0), 1)) for (v, w), rc in bi_cnt.items()}
        self.discounts2, bi_tot, gamma2 = _mkn_ctx_stats((v, c) for (v, _), c in bi_eff.items())
        def _p_kn2(v: str, w: str) -> float:
            p_low, c = p_kn1.get(w, p_unk), bi_eff.get((v, w), 0)
            return gamma2.get(v, 1.0) * p_low if (c <= 0 or v not in bi_tot) else min(max(max(c - _discount_for_count(c, self.discounts2), 0.0) / float(bi_tot[v]) + gamma2[v] * p_low, 1e-12), 1.0)
        cand_bi = sorted((((v, w), rc) for (v, w), rc in bi_cnt.items() if rc >= min_bigram_count and (v == BOS or v in vocab) and (w == EOS or w in vocab)), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))[: max(0, int(max_bigrams))]
        self.bigrams = {}
        for (v, w), _ in cand_bi: self.bigrams.setdefault(v, {})[w] = round(_safe_log(_p_kn2(v, w)), 3)
        self.backoff2 = {v: round(_safe_log(gamma2[v]), 3) for v in self.bigrams}
        self.discounts3, tri_tot, gamma3 = _mkn_ctx_stats(((u, v), c) for (u, v, _), c in tri_cnt.items())
        cand_tri = sorted((((u, v, w), c) for (u, v, w), c in tri_cnt.items() if c >= min_trigram_count and (u == BOS or u in vocab) and (v == BOS or v in vocab) and (w == EOS or w in vocab)), key=lambda kv: (-kv[1], kv[0][0], kv[0][1], kv[0][2]))[: max(0, int(max_trigrams))]
        self.trigrams = {}
        for (u, v, w), c in cand_tri:
            ctx = (u, v)
            self.trigrams.setdefault(ctx, {})[w] = round(_safe_log(min(max(max(c - _discount_for_count(c, self.discounts3), 0.0) / float(tri_tot[ctx]) + gamma3[ctx] * _p_kn2(v, w), 1e-12), 1.0)), 3)
        self.backoff3 = {ctx: round(_safe_log(gamma3[ctx]), 3) for ctx in self.trigrams}
        self.char_lm = Char4GramBackoffLM().fit(uni_cnt, max_n2=max_char_n2, max_n3=max_char_n3, max_n4=max_char_n4)
        self.meta = {"schema_version": 2, "model_type": "modified_kneser_ney_3gram_char4_backoff", "train_sentences": n_sents, "total_tokens": int(sum(uni_cnt.values())), "discounts2": list(self.discounts2), "discounts3": list(self.discounts3)}
        if max_gzip_bytes > 0 and len(self.to_gzip_bytes()) > max_gzip_bytes:
            def _prune(cands, tbl, bo, is_tri):
                k = len(cands)
                while k > 0 and len(self.to_gzip_bytes()) > max_gzip_bytes:
                    k = int(k * 0.70); allow = {ng for ng, _ in cands[:k]}; nt = {}
                    for ctx, row in tbl.items():
                        if kr := {w: lp for w, lp in row.items() if ((*ctx, w) if is_tri else (ctx, w)) in allow}: nt[ctx] = kr
                    tbl.clear(); tbl.update(nt); [bo.pop(x, None) for x in list(bo) if x not in tbl]
            _prune(cand_tri, self.trigrams, self.backoff3, True); _prune(cand_bi, self.bigrams, self.backoff2, False)
            for _ in range(5):
                if len(self.to_gzip_bytes()) <= max_gzip_bytes: break
                self.char_lm.prune_ratio(0.65)
            uk = len(kept_u)
            while uk > 8 and len(self.to_gzip_bytes()) > max_gzip_bytes:
                uk = max(8, int(uk * 0.72)); allow_u = {u for u, _ in kept_u[:uk]} | {EOS}
                self.unigrams = {w: lp for w, lp in self.unigrams.items() if w in allow_u}
        return self

    def to_dict(self) -> dict[str, Any]:
        vs = set(self.unigrams.keys()) | {BOS, EOS}
        for v, r in self.bigrams.items(): vs.add(v); vs.update(r)
        for (u, v), r in self.trigrams.items(): vs.update((u, v)); vs.update(r)
        vocab = [BOS, EOS] + sorted(w for w in vs if w not in (BOS, EOS)); w2i = {w: i for i, w in enumerate(vocab)}
        return {
            "schema_version": 2, "v": vocab, "u": [[w2i[w], lp] for w, lp in sorted(self.unigrams.items())],
            "b": [[w2i[v], [[w2i[w], lp] for w, lp in sorted(r.items())], self.backoff2.get(v, 0.0)] for v, r in sorted(self.bigrams.items()) if r],
            "t": [[w2i[u], w2i[v], [[w2i[w], lp] for w, lp in sorted(r.items())], self.backoff3.get((u, v), 0.0)] for (u, v), r in sorted(self.trigrams.items()) if r],
            "c": self.char_lm.to_dict(), "unk": self.unk_logp, "tail": self.tail_uni_logp, "ceil": self.oov_ceil_logp, "slope": self.char_slope,
            "cw": self.default_char_backoff_weight, "d2": list(self.discounts2), "d3": list(self.discounts3),
            "meta": {**self.meta, "vocab_size": self.vocab_size, "bigram_count": self.bigram_count, "trigram_count": self.trigram_count, "char_ngram_count": self.char_ngram_count},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModifiedKneserNeyLM:
        vocab = [str(w) for w in (data.get("v") or [])]
        unigrams = {vocab[int(wid)]: float(lp) for wid, lp in (data.get("u") or [])}
        bigrams, backoff2 = {vocab[int(vid)]: {vocab[int(wid)]: float(lp) for wid, lp in pairs} for vid, pairs, _ in (data.get("b") or [])}, {vocab[int(vid)]: float(bo) for vid, _, bo in (data.get("b") or [])}
        trigrams = {(vocab[int(uid)], vocab[int(vid)]): {vocab[int(wid)]: float(lp) for wid, lp in pairs} for uid, vid, pairs, _ in (data.get("t") or [])}
        backoff3 = {(vocab[int(uid)], vocab[int(vid)]): float(bo) for uid, vid, _, bo in (data.get("t") or [])}
        return cls(unigrams=unigrams, bigrams=bigrams, backoff2=backoff2, trigrams=trigrams, backoff3=backoff3, char_lm=Char4GramBackoffLM.from_dict(data.get("c")),
                   unk_logp=float(data.get("unk", -11.5)), tail_uni_logp=float(data.get("tail", -9.5)), oov_ceil_logp=float(data.get("ceil", -7.0)), char_slope=float(data.get("slope", 2.5)),
                   default_char_backoff_weight=float(data.get("cw", DEFAULT_CHAR_BACKOFF_WEIGHT)), discounts2=data.get("d2") or [0.5, 1.0, 1.5], discounts3=data.get("d3") or [0.5, 1.0, 1.5], meta=dict(data.get("meta") or {}))

    def to_json_bytes(self) -> bytes: return json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    def to_gzip_bytes(self, *, compresslevel: int = 6) -> bytes: return gzip.compress(self.to_json_bytes(), compresslevel=int(compresslevel), mtime=0)
    def save(self, path: str | Path, *, compress: bool | None = None, compresslevel: int = 6) -> int:
        out = Path(path); out.parent.mkdir(parents=True, exist_ok=True)
        raw = self.to_gzip_bytes(compresslevel=compresslevel) if (out.suffix.lower() == ".gz" if compress is None else bool(compress)) else self.to_json_bytes()
        out.write_bytes(raw); return len(raw)

    @classmethod
    def load(cls, path: str | Path) -> ModifiedKneserNeyLM:
        raw = Path(path).read_bytes()
        return cls.from_dict(json.loads((gzip.decompress(raw) if raw.startswith(_GZIP_MAGIC) else raw).decode("utf-8")))

def rescore_ctc_nbest_with_kn_lm(nbest_hyps: Sequence[tuple[str, float] | Mapping[str, Any]], lm: ModifiedKneserNeyLM | None, lm_weight: float = 0.25, word_bonus: float = 0.15, char_backoff_weight: float = DEFAULT_CHAR_BACKOFF_WEIGHT, *, include_eos: bool = True) -> list[dict[str, Any]]:
    """Rescore CTC N-best hypotheses using `ModifiedKneserNeyLM` with 4-gram character backoff."""
    merged: dict[str, float] = {}
    for item in nbest_hyps:
        raw_text, ac_score = (str(item.get("text") or ""), float(item.get("acoustic_score", item.get("score", 0.0)))) if isinstance(item, Mapping) else (str(item[0] or ""), float(item[1]))
        norm = normalize_kn_text(raw_text)
        merged[norm] = _log_add(merged[norm], ac_score) if norm in merged else ac_score
    lw, wb, cw, scored = float(lm_weight), float(word_bonus), float(char_backoff_weight), []
    for norm_text, ac_score in merged.items():
        toks = tokenize_kn_text(norm_text)
        lm_score, oov = (lm.score_words(toks, include_eos=include_eos, char_backoff_weight=cw), lm.count_oov_words(toks)) if (lm is not None and toks) else (0.0, 0)
        scored.append({"text": norm_text, "score": ac_score + (lw * lm_score if lm is not None else 0.0) + wb * float(len(toks)), "acoustic_score": ac_score, "lm_score": lm_score, "word_count": len(toks), "oov_count": oov})
    scored.sort(key=lambda r: (-r["score"], -r["acoustic_score"], r["text"]))
    return scored

def decode_ctc_nbest_with_kn_lm(log_probs: Sequence[Sequence[float]], pieces: Sequence[str], lm: ModifiedKneserNeyLM | None = None, *, blank_id: int = 0, beam_size: int = 8, lm_weight: float = 0.25, word_bonus: float = 0.15, char_backoff_weight: float = DEFAULT_CHAR_BACKOFF_WEIGHT, return_nbest: bool = False) -> str | list[dict[str, Any]]:
    """Run pure-Python CTC prefix beam search and rescore N-best via `ModifiedKneserNeyLM`."""
    from shobdo_ear.lm_rescore import ctc_prefix_beam_with_lm
    if not (nbest := ctc_prefix_beam_with_lm(log_probs, pieces, blank_id=blank_id, beam_size=beam_size, lm=None, lm_weight=0.0, word_bonus=0.0, return_nbest=True)):
        return [] if return_nbest else ""
    use_lm = lm is not None and (float(lm_weight) != 0.0 or float(word_bonus) != 0.0)
    ranked = rescore_ctc_nbest_with_kn_lm(nbest, lm if use_lm else None, lm_weight=lm_weight if use_lm else 0.0, word_bonus=word_bonus if use_lm else 0.0, char_backoff_weight=char_backoff_weight)
    return ranked if return_nbest else (ranked[0]["text"] if ranked else "")

__all__ = [
    "BOS", "CHAR_BOS", "CHAR_EOS", "Char4GramBackoffLM", "DEFAULT_CHAR_BACKOFF_WEIGHT", "DEFAULT_MAX_BIGRAMS",
    "DEFAULT_MAX_GZIP_BYTES", "DEFAULT_MAX_TRIGRAMS", "DEFAULT_MAX_UNIGRAMS", "EOS", "ModifiedKneserNeyLM",
    "ctc_confidence_metrics", "ctc_greedy_decode", "ctc_prefix_beam_decode", "decode_ctc_nbest_with_kn_lm",
    "normalize_kn_text", "rescore_ctc_nbest_with_kn_lm", "tokenize_kn_text",
]
