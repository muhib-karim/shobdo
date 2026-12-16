/**
 * 1:1 zero-dependency ESM port of shobdo/kn_lm.py (ModifiedKneserNeyLM + Char4GramBackoffLM).
 * Worker-safe (no window/document), prototype-safe Maps, gzip auto-decode. License: Apache-2.0
 */
import { CompactBigramLM } from "./ear_lm.js";

export const BOS = "<s>", EOS = "</s>", CHAR_BOS = "^", CHAR_EOS = "$";
export const EAR_KN3_LM_ARTIFACT_FILENAME = "shobdo-ear-kn3-lm.json.gz";
export const DEFAULT_KN3_LM_WEIGHT = 0.20, DEFAULT_KN3_WORD_BONUS = 0.15, DEFAULT_CHAR_BACKOFF_WEIGHT = 0.70;

const TOKEN_RE = /[\u0980-\u09ff]+|[a-z0-9]+(?:[-'][a-z0-9]+)*/g;
const BN_MATRAS = new Set("\u09be\u09bf\u09c0\u09c1\u09c2\u09c3\u09c4\u09c7\u09c8\u09cb\u09cc\u09d7"), BN_HASANTA = "\u09cd", BN_SIGNS = new Set("\u0981\u0982\u0983");
const logAdd = (a, b) => (a === -Infinity ? b : b === -Infinity ? a : (a < b ? b + Math.log1p(Math.exp(a - b)) : a + Math.log1p(Math.exp(b - a))));
const toFloatMap = (src) => { const m = new Map(); if (src) for (const [k, v] of (src instanceof Map ? src.entries() : Object.entries(src))) m.set(String(k), Number(v)); return m; };
const toNestedFloatMap = (src) => { const m = new Map(); if (src) for (const [k, r] of (src instanceof Map ? src.entries() : Object.entries(src))) m.set(String(k), toFloatMap(r)); return m; };

export function normalizeKnText(text) {
  let s = String(text || "").trim().normalize("NFC");
  if (s.includes("\u09bc")) s = s.replace(/\u09a1\u09bc/g, "\u09dc").replace(/\u09a2\u09bc/g, "\u09dd").replace(/\u09af\u09bc/g, "\u09df");
  return s.replace(/\s+/g, " ").trim();
}
export const tokenizeKnText = (text) => normalizeKnText(text).toLowerCase().match(TOKEN_RE) || [];

export function banglaOrthographyPenaltyPerChar(word) {
  const chars = Array.from(String(word || "")), n = chars.length; if (!n) return -4.0;
  let v = 0.0;
  if (BN_MATRAS.has(chars[0]) || chars[0] === BN_HASANTA || BN_SIGNS.has(chars[0])) v += 1.5;
  if (chars[n - 1] === BN_HASANTA) v += 1.0;
  for (let i = 0; i < n - 1; i++) {
    const p = chars[i], c = chars[i + 1];
    if (p === BN_HASANTA && c === BN_HASANTA) v += 2.5;
    else if ((BN_MATRAS.has(p) && (c === BN_HASANTA || BN_MATRAS.has(c))) || (p === BN_HASANTA && BN_MATRAS.has(c))) v += 2.0;
    else if (BN_SIGNS.has(p) && c === BN_HASANTA) v += 1.5;
  }
  return v <= 0.0 ? 0.0 : -Math.min(6.0, (2.2 * v) / Math.max(n, 1));
}

export class Char4GramBackoffLM {
  constructor({ unigrams = null, n2 = null, n3 = null, n4 = null, bo2 = null, bo3 = null, bo4 = null, unkCharLogp = -7.5, refAvgLogp = -2.2 } = {}) {
    this.unigrams = toFloatMap(unigrams); this.n2 = toNestedFloatMap(n2); this.n3 = toNestedFloatMap(n3); this.n4 = toNestedFloatMap(n4);
    this.bo2 = toFloatMap(bo2); this.bo3 = toFloatMap(bo3); this.bo4 = toFloatMap(bo4); this.unkCharLogp = Number(unkCharLogp); this.refAvgLogp = Number(refAvgLogp);
  }
  get numEntries() {
    let n = this.unigrams.size; for (const tbl of [this.n2, this.n3, this.n4]) for (const m of tbl.values()) n += m.size; return n;
  }
  static fromDict(d = {}) { return new Char4GramBackoffLM({ unigrams: d?.u, n2: d?.n2, n3: d?.n3, n4: d?.n4, bo2: d?.bo2, bo3: d?.bo3, bo4: d?.bo4, unkCharLogp: d?.unk ?? -7.5, refAvgLogp: d?.ref ?? -2.2 }); }
  charLogProb(ch, ctx = "") {
    let c = Array.from(String(ctx || "")); if (c.length >= 3) c = c.slice(c.length - 3);
    for (const [len, tbl, bo] of [[3, this.n4, this.bo4], [2, this.n3, this.bo3], [1, this.n2, this.bo2]]) {
      if (c.length === len) {
        const k = len === 1 ? c[0] : c.join(""), row = tbl.get(k);
        if (row !== undefined) {
          const hit = row.get(ch);
          if (hit !== undefined) return hit;
          return Math.min(0.0, (bo.get(k) ?? 0.0) + (len === 1 ? (this.unigrams.get(ch) ?? this.unkCharLogp) : this.charLogProb(ch, c.slice(1).join(""))));
        }
        c = c.slice(1);
      }
    }
    return this.unigrams.get(ch) ?? this.unkCharLogp;
  }
  avgWordCharLogProb(word, maxOrder = 4) {
    const order = typeof maxOrder === "object" && maxOrder !== null ? Number(maxOrder.maxOrder ?? maxOrder.max_order ?? 4) : Number(maxOrder);
    const w = normalizeKnText(word).toLowerCase(), wc = Array.from(w); if (!wc.length) return this.unkCharLogp;
    const pad = [CHAR_BOS, CHAR_BOS, CHAR_BOS, ...wc, CHAR_EOS], nSteps = wc.length + 1, ctxLen = Math.max(0, Math.min(Math.trunc(order) - 1, 3));
    let tot = 0.0; for (let i = 3; i < 3 + nSteps; i++) tot += this.charLogProb(pad[i], ctxLen > 0 ? pad.slice(i - ctxLen, i).join("") : "");
    return tot / nSteps + banglaOrthographyPenaltyPerChar(w);
  }
}

export class ModifiedKneserNeyLM {
  constructor({ unigrams = null, bigrams = null, backoff2 = null, trigrams = null, backoff3 = null, charLm = null, unkLogp = -11.5, tailUniLogp = -9.5, oovCeilLogp = -7.0, charSlope = 2.5, defaultCharBackoffWeight = DEFAULT_CHAR_BACKOFF_WEIGHT, discounts2 = [0.5, 1.0, 1.5], discounts3 = [0.5, 1.0, 1.5], meta = null } = {}) {
    this.unigrams = toFloatMap(unigrams); this.bigrams = toNestedFloatMap(bigrams); this.backoff2 = toFloatMap(backoff2); this.trigrams = new Map();
    if (trigrams instanceof Map) for (const [u, byV] of trigrams.entries()) this.trigrams.set(String(u), toNestedFloatMap(byV));
    this.backoff3 = toNestedFloatMap(backoff3); this.charLm = charLm instanceof Char4GramBackoffLM ? charLm : Char4GramBackoffLM.fromDict(charLm);
    this.unkLogp = Number(unkLogp); this.tailUniLogp = Number(tailUniLogp); this.oovCeilLogp = Number(oovCeilLogp); this.charSlope = Number(charSlope);
    this.defaultCharBackoffWeight = Number(defaultCharBackoffWeight);
    this.discounts2 = discounts2.slice(0, 3).map(Number); this.discounts3 = discounts3.slice(0, 3).map(Number); this.meta = meta ? { ...meta } : {};
  }
  get vocabSize() { return this.unigrams.size; }
  get bigramCount() { let n = 0; for (const m of this.bigrams.values()) n += m.size; return n; }
  get trigramCount() { let n = 0; for (const byV of this.trigrams.values()) for (const m of byV.values()) n += m.size; return n; }
  get charNgramCount() { return this.charLm.numEntries; }
  static fromDict(d = {}) {
    const vocab = (d?.v || []).map(String), uni = new Map(), bi = new Map(), bo2 = new Map(), tri = new Map(), bo3 = new Map();
    for (const p of d?.u || []) uni.set(vocab[Math.trunc(Number(p[0]))], Number(p[1]));
    for (const e of d?.b || []) { const v = vocab[Math.trunc(Number(e[0]))], r = new Map(); for (const p of e[1] || []) r.set(vocab[Math.trunc(Number(p[0]))], Number(p[1])); bi.set(v, r); bo2.set(v, Number(e[2])); }
    for (const e of d?.t || []) {
      const u = vocab[Math.trunc(Number(e[0]))], v = vocab[Math.trunc(Number(e[1]))], r = new Map();
      for (const p of e[2] || []) r.set(vocab[Math.trunc(Number(p[0]))], Number(p[1]));
      if (!tri.has(u)) tri.set(u, new Map()); tri.get(u).set(v, r);
      if (!bo3.has(u)) bo3.set(u, new Map()); bo3.get(u).set(v, Number(e[3]));
    }
    return new ModifiedKneserNeyLM({ unigrams: uni, bigrams: bi, backoff2: bo2, trigrams: tri, backoff3: bo3, charLm: Char4GramBackoffLM.fromDict(d?.c), unkLogp: d?.unk ?? -11.5, tailUniLogp: d?.tail ?? -9.5, oovCeilLogp: d?.ceil ?? -7.0, charSlope: d?.slope ?? 2.5, defaultCharBackoffWeight: d?.cw ?? DEFAULT_CHAR_BACKOFF_WEIGHT, discounts2: d?.d2 || [0.5, 1.0, 1.5], discounts3: d?.d3 || [0.5, 1.0, 1.5], meta: d?.meta || {} });
  }
  oovLogProb(word, charBackoffWeight = null) {
    const rawCw = typeof charBackoffWeight === "object" && charBackoffWeight !== null ? (charBackoffWeight.charBackoffWeight ?? charBackoffWeight.char_backoff_weight ?? null) : charBackoffWeight;
    const cw = rawCw === null || rawCw === undefined ? this.defaultCharBackoffWeight : Math.max(0.0, Number(rawCw));
    if (cw <= 0.0 || this.charLm.numEntries === 0) return this.unkLogp;
    const a = Math.min(cw, 1.0), lp = (1 - a) * this.unkLogp + a * this.tailUniLogp + cw * this.charSlope * (this.charLm.avgWordCharLogProb(word) - this.charLm.refAvgLogp);
    return Math.max(this.unkLogp - 8.0, Math.min(Math.min(this.oovCeilLogp, -0.5), lp));
  }
  unigramLogProb(word, cw = null) { const h = this.unigrams.get(word); return h !== undefined ? h : this.oovLogProb(word, cw); }
  bigramLogProb(word, prev = null, cw = null) {
    if (prev === null || prev === undefined) return this.unigramLogProb(word, cw);
    const row = this.bigrams.get(prev);
    if (row !== undefined) { const h = row.get(word); return h !== undefined ? h : Math.min(0.0, (this.backoff2.get(prev) ?? 0.0) + this.unigramLogProb(word, cw)); }
    return this.unigramLogProb(word, cw);
  }
  wordLogProb(word, prev = null, prev2 = null, cw = null) {
    if (prev2 != null && prev != null) {
      const row3 = this.trigrams.get(prev2)?.get(prev);
      if (row3 !== undefined) { const h3 = row3.get(word); return h3 !== undefined ? h3 : Math.min(0.0, (this.backoff3.get(prev2)?.get(prev) ?? 0.0) + this.bigramLogProb(word, prev, cw)); }
    }
    return this.bigramLogProb(word, prev, cw);
  }
  scoreWords(words, includeEos = true, cw = null) {
    let useEos = Boolean(includeEos), cbw = cw;
    if (typeof includeEos === "object" && includeEos !== null) { useEos = (includeEos.includeEos ?? includeEos.include_eos) !== false; cbw = includeEos.charBackoffWeight ?? includeEos.char_backoff_weight ?? null; }
    if (!words?.length) return 0.0;
    let tot = 0.0, p2 = BOS, p1 = BOS;
    for (const w of words) { tot += this.wordLogProb(w, p1, p2, cbw); p2 = p1; p1 = w; }
    return useEos ? tot + this.wordLogProb(EOS, p1, p2, cbw) : tot;
  }
  score(text, includeEos = true, cw = null) { return this.scoreWords(tokenizeKnText(text), includeEos, cw); }
  countOovWords(words) { let n = 0; for (const w of words || []) if (!this.unigrams.has(w)) n += 1; return n; }
}

export function rescoreCtcNbestWithKnLm(nbestHyps, lm, lmWeight = DEFAULT_KN3_LM_WEIGHT, wordBonus = DEFAULT_KN3_WORD_BONUS, charBackoffWeight = DEFAULT_CHAR_BACKOFF_WEIGHT, includeEos = true) {
  let lw = Number(lmWeight), wb = Number(wordBonus), cw = Number(charBackoffWeight), useEos = typeof includeEos === "object" && includeEos !== null ? (includeEos.includeEos ?? includeEos.include_eos) !== false : Boolean(includeEos);
  if (typeof lmWeight === "object" && lmWeight !== null) { lw = Number(lmWeight.lmWeight ?? lmWeight.lm_weight ?? DEFAULT_KN3_LM_WEIGHT); wb = Number(lmWeight.wordBonus ?? lmWeight.word_bonus ?? DEFAULT_KN3_WORD_BONUS); cw = Number(lmWeight.charBackoffWeight ?? lmWeight.char_backoff_weight ?? DEFAULT_CHAR_BACKOFF_WEIGHT); useEos = (lmWeight.includeEos ?? lmWeight.include_eos) !== false; }
  const merged = new Map();
  for (const it of nbestHyps || []) {
    const hyp = Array.isArray(it) ? it[0] : it.text, ac = Number(Array.isArray(it) ? it[1] : (it.acoustic_score ?? it.acousticScore ?? it.score ?? 0.0)), norm = normalizeKnText(hyp);
    merged.set(norm, merged.has(norm) ? logAdd(merged.get(norm), ac) : ac);
  }
  const ranked = Array.from(merged.entries()).map(([text, ac]) => {
    const toks = tokenizeKnText(text), lp = lm && toks.length ? lm.scoreWords(toks, useEos, cw) : 0.0, oov = lm && toks.length && typeof lm.countOovWords === "function" ? lm.countOovWords(toks) : 0;
    return { text, score: ac + (lm ? lw * lp : 0.0) + wb * toks.length, acoustic_score: ac, lm_score: lp, word_count: toks.length, oov_count: oov };
  });
  return ranked.sort((a, b) => b.score - a.score || b.acoustic_score - a.acoustic_score || (a.text < b.text ? -1 : a.text > b.text ? 1 : 0));
}

async function gunzipBytes(u8) {
  const slice = new Uint8Array(u8.buffer, u8.byteOffset, u8.byteLength);
  if (typeof DecompressionStream === "function") {
    const ds = new DecompressionStream("gzip");
    const readAll = async () => { const r = ds.readable.getReader(), ch = []; let tot = 0; for (;;) { const { value, done } = await r.read(); if (done) break; ch.push(value); tot += value.byteLength; } const out = new Uint8Array(tot); for (let off = 0, i = 0; i < ch.length; i++) { out.set(ch[i], off); off += ch[i].byteLength; } return out; };
    const [, out] = await Promise.all([(async () => { const w = ds.writable.getWriter(); await w.write(slice); await w.close(); })(), readAll()]);
    return out;
  }
  const out = (await import("node:zlib")).gunzipSync(slice);
  return new Uint8Array(out.buffer, out.byteOffset, out.byteLength);
}

export async function loadEarLmFromBytes(bytes) {
  const u8 = bytes instanceof Uint8Array ? bytes : bytes instanceof ArrayBuffer ? new Uint8Array(bytes) : ArrayBuffer.isView(bytes) ? new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength) : (() => { throw new TypeError("loadEarLmFromBytes expects ArrayBuffer or TypedArray bytes"); })();
  const rawBytes = u8.byteLength >= 2 && u8[0] === 0x1f && u8[1] === 0x8b ? await gunzipBytes(u8) : u8;
  const raw = JSON.parse(new TextDecoder("utf-8").decode(rawBytes));
  return raw && (raw.schema_version === 2 || Array.isArray(raw.v)) ? ModifiedKneserNeyLM.fromDict(raw) : CompactBigramLM.fromDict(raw);
}
