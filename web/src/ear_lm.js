/**
 * 1:1 zero-dependency ESM mirror of shobdo_ear/lm_rescore.py (CompactBigramLM + CTC N-best rescorer).
 * Worker-safe (no window/document). License: Apache-2.0
 */
export const BOS = "<s>";
export const EOS = "</s>";
const TOKEN_RE = /[\u0980-\u09ff]+|[a-z0-9]+(?:[-'][a-z0-9]+)*/g;
const logAdd = (a, b) => (a === -Infinity ? b : b === -Infinity ? a : (a < b ? b + Math.log1p(Math.exp(a - b)) : a + Math.log1p(Math.exp(b - a))));

function toFloatMap(src) {
  const out = new Map();
  if (src) for (const [k, v] of (src instanceof Map ? src.entries() : Object.entries(src))) out.set(String(k), Number(v));
  return out;
}

export function normalizeTranscriptNfc(text) {
  let s = String(text || "").trim().normalize("NFC");
  if (s.includes("\u09bc")) s = s.replace(/\u09a1\u09bc/g, "\u09dc").replace(/\u09a2\u09bc/g, "\u09dd").replace(/\u09af\u09bc/g, "\u09df");
  return s.replace(/\s+/g, " ").trim();
}

export function tokenizeLmText(text) {
  return normalizeTranscriptNfc(text).toLowerCase().match(TOKEN_RE) || [];
}

export class CompactBigramLM {
  constructor({ unigrams = null, bigrams = null, backoff = null, unkLogp = -11.5, discount = 0.75, addK = 0.5, meta = null } = {}) {
    this.unigrams = toFloatMap(unigrams);
    this.bigrams = new Map();
    if (bigrams) for (const [p, nxt] of (bigrams instanceof Map ? bigrams.entries() : Object.entries(bigrams))) this.bigrams.set(String(p), toFloatMap(nxt));
    this.backoff = toFloatMap(backoff);
    this.unkLogp = Number(unkLogp);
    this.discount = Number(discount);
    this.addK = Number(addK);
    this.meta = meta ? { ...meta } : {};
  }
  get vocabSize() { return this.unigrams.size; }
  get bigramCount() { let n = 0; for (const m of this.bigrams.values()) n += m.size; return n; }
  static fromDict(d) {
    const o = d || {};
    return new CompactBigramLM({
      unigrams: o.u || {}, bigrams: o.b || {}, backoff: o.bo || {},
      unkLogp: o.unk ?? -11.5, discount: o.d ?? 0.75, addK: o.k ?? 0.5, meta: o.meta || {},
    });
  }
  wordLogProb(word, prev = null) {
    const uni = this.unigrams.has(word) ? this.unigrams.get(word) : this.unkLogp;
    if (prev === null || prev === undefined) return uni;
    const row = this.bigrams.get(prev);
    if (row && row.has(word)) return row.get(word);
    return Math.min(0.0, (this.backoff.has(prev) ? this.backoff.get(prev) : 0.0) + uni);
  }
  scoreWords(words, includeEos = true) {
    const useEos = typeof includeEos === "object" && includeEos !== null ? includeEos.includeEos !== false : Boolean(includeEos);
    if (!words || !words.length) return 0.0;
    let total = 0.0, prev = BOS;
    for (let i = 0; i < words.length; i++) { total += this.wordLogProb(words[i], prev); prev = words[i]; }
    return useEos ? total + this.wordLogProb(EOS, prev) : total;
  }
  score(text, includeEos = true) { return this.scoreWords(tokenizeLmText(text), includeEos); }
}

export function rescoreCtcBeamHypotheses(hypsWithAcousticScores, lm, lmWeight = 0.10, wordBonus = 0.20) {
  const merged = new Map();
  for (const item of hypsWithAcousticScores || []) {
    const hyp = Array.isArray(item) ? item[0] : item.text;
    const ac = Number(Array.isArray(item) ? item[1] : (item.acoustic_score ?? item.acousticScore ?? item.score));
    const norm = normalizeTranscriptNfc(hyp);
    merged.set(norm, merged.has(norm) ? logAdd(merged.get(norm), ac) : ac);
  }
  const lw = Number(lmWeight), wb = Number(wordBonus), ranked = [];
  for (const [text, ac] of merged.entries()) {
    const toks = tokenizeLmText(text);
    const lp = lm && toks.length ? lm.scoreWords(toks, true) : 0.0;
    ranked.push({ text, score: ac + (lm ? lw * lp : 0.0) + wb * toks.length, acoustic_score: ac, lm_score: lp, word_count: toks.length });
  }
  ranked.sort((a, b) => (a.score !== b.score ? (b.score > a.score ? 1 : -1) : (a.acoustic_score !== b.acoustic_score ? (b.acoustic_score > a.acoustic_score ? 1 : -1) : (a.text < b.text ? -1 : (a.text > b.text ? 1 : 0)))));
  return ranked;
}
export { Char4GramBackoffLM, ModifiedKneserNeyLM, rescoreCtcNbestWithKnLm, loadEarLmFromBytes } from "./kn_lm.js";
