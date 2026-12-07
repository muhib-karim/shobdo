"""Zero-dependency compact Bangla+Banglish bigram LM and CTC shallow-fusion rescorer (<300 KB JSON)."""
from __future__ import annotations
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
import json, math, re
from pathlib import Path
from shobdo_ear.frontend import _BLANK_SKIP_PROB, _NEG_INF, _log_add, _pieces_to_text
from shobdo_ear.vocab import normalize_transcript_nfc
BOS, EOS, DEFAULT_MAX_LM_BYTES, _TOKEN_RE = "<s>", "</s>", 295_000, re.compile(r"[\u0980-\u09ff]+|[a-z0-9]+(?:[-'][a-z0-9]+)*")
tokenize_lm_text = lambda text: _TOKEN_RE.findall(normalize_transcript_nfc(text).lower())
class CompactBigramLM:
    """Kneser-Ney / add-k smoothed Bangla+Banglish word bigram LM serializable to <300 KB JSON."""
    def __init__(self, unigrams=None, bigrams=None, backoff=None, *, unk_logp: float = -11.5, discount: float = 0.75, add_k: float = 0.5, meta=None) -> None:
        self.unigrams, self.bigrams, self.backoff = dict(unigrams or {}), {k: dict(v) for k, v in (bigrams or {}).items()}, dict(backoff or {})
        self.unk_logp, self.discount, self.add_k, self.meta = float(unk_logp), float(discount), float(add_k), dict(meta or {})
    vocab_size, bigram_count = property(lambda s: len(s.unigrams)), property(lambda s: sum(len(v) for v in s.bigrams.values()))
    from_texts, load = classmethod(lambda cls, texts, **kw: cls().fit(texts, **kw)), classmethod(lambda cls, path: cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8"))))
    from_dict = classmethod(lambda cls, d: cls({str(k): float(v) for k, v in (d.get("u") or {}).items()}, {str(a): {str(b): float(lp) for b, lp in m.items()} for a, m in (d.get("b") or {}).items()}, {str(k): float(v) for k, v in (d.get("bo") or {}).items()}, unk_logp=float(d.get("unk", -11.5)), discount=float(d.get("d", 0.75)), add_k=float(d.get("k", 0.5)), meta=dict(d.get("meta") or {})))
    word_log_prob = lambda self, word, prev=None: self.unigrams.get(word, self.unk_logp) if prev is None else (hit if (hit := self.bigrams.get(prev, {}).get(word)) is not None else min(0.0, self.backoff.get(prev, 0.0) + self.unigrams.get(word, self.unk_logp)))
    score_words = lambda self, words, *, include_eos=True: (sum(self.word_log_prob(w, p) for p, w in zip((BOS, *words), words)) + (self.word_log_prob(EOS, words[-1]) if include_eos else 0.0)) if words else 0.0
    score = lambda self, text, *, include_eos=True: self.score_words(tokenize_lm_text(text), include_eos=include_eos)
    to_dict = lambda self: {"schema_version": 1, "unk": self.unk_logp, "d": self.discount, "k": self.add_k, "u": self.unigrams, "b": self.bigrams, "bo": self.backoff, "meta": {**self.meta, "vocab_size": self.vocab_size, "bigram_count": self.bigram_count}}
    to_json_bytes = lambda self: json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    def save(self, path: str | Path) -> int: raw = self.to_json_bytes(); out = Path(path); out.parent.mkdir(parents=True, exist_ok=True); out.write_bytes(raw); return len(raw)
    def fit(self, texts: Iterable[str], *, max_unigrams: int = 5500, max_bigrams: int = 7500, min_unigram_count: int = 1, min_bigram_count: int = 1, discount: float = 0.75, add_k: float = 0.5, max_json_bytes: int = DEFAULT_MAX_LM_BYTES) -> CompactBigramLM:
        uni_cnt, bi_cnt, ctx_tot, ctx_t, cont_t, n_sents = Counter(), Counter(), Counter(), defaultdict(set), defaultdict(set), 0
        for raw in texts:
            if not (toks := tokenize_lm_text(str(raw))): continue
            n_sents += 1; uni_cnt.update(toks); prev = BOS
            for w in (*toks, EOS): bi_cnt[(prev, w)] += 1; ctx_tot[prev] += 1; ctx_t[prev].add(w); cont_t[w].add(prev); prev = w
        kept_u = sorted(((w, c) for w, c in uni_cnt.items() if c >= min_unigram_count), key=lambda kv: (-kv[1], kv[0]))[: max(1, int(max_unigrams))]
        vocab, tot_tok, tot_bi, k_s = {w for w, _ in kept_u}, sum(uni_cnt.values()), len(bi_cnt), max(float(add_k), 1e-6); v_eff = max(len(vocab) + 1, 2)
        p_u = {w: (0.5 * ((len(cont_t[w]) + k_s) / (tot_bi + k_s * v_eff)) + 0.5 * ((c + k_s) / (tot_tok + k_s * v_eff))) if tot_bi else (c + k_s) / (tot_tok + k_s * v_eff) for w, c in kept_u}
        p_eos, p_unk = ((n_sents + k_s) / (tot_tok + n_sents + k_s * v_eff) if n_sents else k_s / v_eff), k_s / (tot_tok + k_s * v_eff)
        self.unigrams, self.unk_logp, self.discount, self.add_k, self.bigrams, self.backoff = {**{w: round(math.log(max(p, 1e-12)), 3) for w, p in p_u.items()}, EOS: round(math.log(max(p_eos, 1e-12)), 3)}, round(math.log(max(p_unk, 1e-12)), 4), float(discount), k_s, {}, {}
        cand_b = sorted((((a, b), c) for (a, b), c in bi_cnt.items() if c >= min_bigram_count and (a == BOS or a in vocab) and (b == EOS or b in vocab)), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))[: max(0, int(max_bigrams))]
        for (a, b), c in cand_b:
            n_out, d_eff = max(len(ctx_t[a]), 1), min(self.discount, 0.5 if c <= 1 else self.discount); denom = ctx_tot[a] + k_s * (n_out + 1.0); lam = max(min((d_eff * n_out + k_s) / denom, 0.999), 1e-6)
            self.bigrams.setdefault(a, {})[b] = round(math.log(max(max(c - d_eff, 0.0) / denom + lam * (p_eos if b == EOS else p_u.get(b, p_unk)), 1e-12)), 3); self.backoff[a] = round(math.log(lam), 3)
        self.meta, bk, uk = {"schema_version": 1, "train_sentences": n_sents, "total_tokens": tot_tok}, len(cand_b), len(kept_u)
        while max_json_bytes > 0 and bk > 0 and len(self.to_json_bytes()) > max_json_bytes: bk = int(bk * 0.70); allow = {p for p, _ in cand_b[:bk]}; self.bigrams = {a: nxt for a, d in self.bigrams.items() if (nxt := {b: lp for b, lp in d.items() if (a, b) in allow})}; self.backoff = {a: bo for a, bo in self.backoff.items() if a in self.bigrams}
        while max_json_bytes > 0 and uk > 8 and len(self.to_json_bytes()) > max_json_bytes: uk = max(8, int(uk * 0.72)); self.unigrams = {w: lp for w, lp in self.unigrams.items() if w in ({u for u, _ in kept_u[:uk]} | {EOS})}
        return self
def rescore_ctc_beam_hypotheses(hyps_with_acoustic_scores: Sequence[tuple[str, float]], lm: CompactBigramLM | None, lm_weight: float = 0.25, word_bonus: float = 0.15) -> list[dict]:
    merged: dict[str, float] = {}
    for hyp, ac_s in hyps_with_acoustic_scores: norm, ac = normalize_transcript_nfc(hyp), float(ac_s); merged[norm] = _log_add(merged[norm], ac) if norm in merged else ac
    return sorted([{"text": n, "score": ac + (float(lm_weight) * lp if lm is not None else 0.0) + float(word_bonus) * len(toks), "acoustic_score": ac, "lm_score": lp, "word_count": len(toks)} for n, ac in merged.items() for toks in (tokenize_lm_text(n),) for lp in (lm.score_words(toks, include_eos=True) if (lm is not None and toks) else 0.0,)], key=lambda r: (-r["score"], -r["acoustic_score"], r["text"]))
def ctc_prefix_beam_with_lm(log_probs: Sequence[Sequence[float]], pieces: Sequence[str], blank_id: int = 0, beam_size: int = 8, lm: CompactBigramLM | None = None, lm_weight: float = 0.25, word_bonus: float = 0.15, return_nbest: bool = False) -> str | list[dict]:
    rows = log_probs.detach().cpu().tolist() if hasattr(log_probs, "detach") else (log_probs.tolist() if hasattr(log_probs, "tolist") else log_probs)
    if not rows or beam_size <= 0: return [] if return_nbest else ""
    beams, cand_k, use_lm, lm_cache = {(): (0.0, _NEG_INF)}, max(beam_size, 8), (lm is not None and float(lm_weight) != 0.0), {(): 0.0}
    def _bonus(pref: tuple[int, ...]) -> float:
        if not use_lm or pref in lm_cache: return lm_cache.get(pref, 0.0) if use_lm else 0.0
        toks = tokenize_lm_text(_pieces_to_text(pref, pieces)); done = toks if (pref and 0 <= pref[-1] < len(pieces) and pieces[pref[-1]] in ("\u2581", " ")) else toks[:-1]
        lm_cache[pref] = (float(lm_weight) * lm.score_words(done, include_eos=False) + float(word_bonus) * len(done)) if done else 0.0; return lm_cache[pref]
    for row in rows:
        if not (0 <= blank_id < (v_len := len(row))): continue
        if math.exp(p_b := float(row[blank_id])) > _BLANK_SKIP_PROB: beams = {p: (_log_add(pb, pnb) + p_b, _NEG_INF) for p, (pb, pnb) in beams.items()}; continue
        r_thr = float(max(row)) - 10.0
        cands = [(float(row[v]), v) for v in range(v_len) if v != blank_id] if v_len <= cand_k + 1 else sorted([(float(lv), v) for v, lv in enumerate(row) if lv >= r_thr and v != blank_id] or ([(float(lv), v) for v, lv in enumerate(row) if lv >= mx_t and v != blank_id] if (mx := max(float(row[v]) for v in range(v_len) if v != blank_id)) > _NEG_INF and (mx_t := mx - 10.0) is not None else []), key=lambda x: (-x[0], x[1]))[:cand_k]
        nxt: dict[tuple[int, ...], list[float]] = {}
        for pref, (pb, pnb) in beams.items():
            ptot, end_t, e = _log_add(pb, pnb), (pref[-1] if pref else -1), nxt.get(pref); nxt[pref] = [ptot + p_b, _NEG_INF] if e is None else [_log_add(e[0], ptot + p_b), e[1]]
            for lp_c, c in cands:
                if c == end_t and pnb != _NEG_INF: nxt[pref][1] = _log_add(nxt[pref][1], pnb + lp_c)
                if c != end_t or pb != _NEG_INF: np_, val = pref + (c,), (pb + lp_c if c == end_t else ptot + lp_c); en = nxt.get(np_); nxt[np_] = [_NEG_INF, val] if en is None else [en[0], _log_add(en[1], val)]
        beams = {p: (v[0], v[1]) for p, v in sorted(nxt.items(), key=lambda kv: (-(_log_add(kv[1][0], kv[1][1]) + _bonus(kv[0])), kv[0]))[:beam_size]}
    ranked = rescore_ctc_beam_hypotheses([(_pieces_to_text(p, pieces), _log_add(pb, pnb)) for p, (pb, pnb) in beams.items()], lm if use_lm else None, lm_weight=lm_weight if use_lm else 0.0, word_bonus=word_bonus if use_lm else 0.0)
    return ranked if return_nbest else (ranked[0]["text"] if (use_lm and ranked) else _pieces_to_text(min(beams.items(), key=lambda kv: (-_log_add(kv[1][0], kv[1][1]), kv[0]))[0], pieces))
