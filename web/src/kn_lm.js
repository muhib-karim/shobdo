/**
 * 1:1 zero-dependency ESM port of shobdo/kn_lm.py (ModifiedKneserNeyLM + Char4GramBackoffLM).
 * Worker-safe (no window/document), prototype-safe Maps, gzip auto-decode. License: Apache-2.0
 */
import { CompactBigramLM } from "./ear_lm.js";

export const BOS = "<s>";
export const EOS = "</s>";
export const CHAR_BOS = "^";
export const CHAR_EOS = "$";
export const EAR_KN3_LM_ARTIFACT_FILENAME = "shobdo-ear-kn3-lm.json.gz";
export const DEFAULT_KN3_LM_WEIGHT = 0.20;
export const DEFAULT_KN3_WORD_BONUS = 0.15;
export const DEFAULT_CHAR_BACKOFF_WEIGHT = 0.70;

const TOKEN_RE = /[\u0980-\u09ff]+|[a-z0-9]+(?:[-'][a-z0-9]+)*/g;
const BN_MATRAS = new Set("\u09be\u09bf\u09c0\u09c1\u09c2\u09c3\u09c4\u09c7\u09c8\u09cb\u09cc\u09d7");
const BN_HASANTA = "\u09cd";
const BN_SIGNS = new Set("\u0981\u0982\u0983");

const logAdd = (a, b) => (a === -Infinity ? b : b === -Infinity ? a : (a < b ? b + Math.log1p(Math.exp(a - b)) : a + Math.log1p(Math.exp(b - a))));

function toFloatMap(src) {
  const out = new Map();
  if (!src) return out;
  const entries = src instanceof Map ? src.entries() : Object.entries(src);
  for (const [k, v] of entries) out.set(String(k), Number(v));
  return out;
}

function toNestedFloatMap(src) {
  const out = new Map();
  if (!src) return out;
  const entries = src instanceof Map ? src.entries() : Object.entries(src);
  for (const [k, row] of entries) out.set(String(k), toFloatMap(row));
  return out;
}

export function normalizeKnText(text) {
  let s = String(text || "").trim().normalize("NFC");
  if (s.includes("\u09bc")) s = s.replace(/\u09a1\u09bc/g, "\u09dc").replace(/\u09a2\u09bc/g, "\u09dd").replace(/\u09af\u09bc/g, "\u09df");
  return s.replace(/\s+/g, " ").trim();
}

export function tokenizeKnText(text) {
  return normalizeKnText(text).toLowerCase().match(TOKEN_RE) || [];
}

export function banglaOrthographyPenaltyPerChar(word) {
  const chars = Array.from(String(word || ""));
  const n = chars.length;
  if (!n) return -4.0;
  let violations = 0.0;
  const first = chars[0];
  if (BN_MATRAS.has(first) || first === BN_HASANTA || BN_SIGNS.has(first)) violations += 1.5;
  if (chars[n - 1] === BN_HASANTA) violations += 1.0;
  for (let i = 0; i < n - 1; i++) {
    const prevC = chars[i], curC = chars[i + 1];
    if (prevC === BN_HASANTA && curC === BN_HASANTA) violations += 2.5;
    else if (BN_MATRAS.has(prevC) && curC === BN_HASANTA) violations += 2.0;
    else if (BN_MATRAS.has(prevC) && BN_MATRAS.has(curC)) violations += 2.0;
    else if (prevC === BN_HASANTA && BN_MATRAS.has(curC)) violations += 2.0;
    else if (BN_SIGNS.has(prevC) && curC === BN_HASANTA) violations += 1.5;
  }
  if (violations <= 0.0) return 0.0;
  return -Math.min(6.0, (2.2 * violations) / Math.max(n, 1));
}

export class Char4GramBackoffLM {
  constructor({ unigrams = null, n2 = null, n3 = null, n4 = null, bo2 = null, bo3 = null, bo4 = null, unkCharLogp = -7.5, refAvgLogp = -2.2 } = {}) {
    this.unigrams = toFloatMap(unigrams);
    this.n2 = toNestedFloatMap(n2);
    this.n3 = toNestedFloatMap(n3);
    this.n4 = toNestedFloatMap(n4);
    this.bo2 = toFloatMap(bo2);
    this.bo3 = toFloatMap(bo3);
    this.bo4 = toFloatMap(bo4);
    this.unkCharLogp = Number(unkCharLogp);
    this.refAvgLogp = Number(refAvgLogp);
  }
  get numEntries() {
    let n = this.unigrams.size;
    for (const m of this.n2.values()) n += m.size;
    for (const m of this.n3.values()) n += m.size;
    for (const m of this.n4.values()) n += m.size;
    return n;
  }
  static fromDict(data) {
    const d = data || {};
    return new Char4GramBackoffLM({
      unigrams: d.u, n2: d.n2, n3: d.n3, n4: d.n4,
      bo2: d.bo2, bo3: d.bo3, bo4: d.bo4,
      unkCharLogp: d.unk ?? -7.5, refAvgLogp: d.ref ?? -2.2,
    });
  }
  charLogProb(ch, ctx = "") {
    let c = Array.from(String(ctx || ""));
    if (c.length >= 3) {
      c = c.slice(c.length - 3);
      const k3 = c.join("");
      const row4 = this.n4.get(k3);
      if (row4 !== undefined) {
        const hit = row4.get(ch);
        if (hit !== undefined) return hit;
        return Math.min(0.0, (this.bo4.get(k3) ?? 0.0) + this.charLogProb(ch, c.slice(1).join("")));
      }
      c = c.slice(1);
    }
    if (c.length === 2) {
      const k2 = c.join("");
      const row3 = this.n3.get(k2);
      if (row3 !== undefined) {
        const hit = row3.get(ch);
        if (hit !== undefined) return hit;
        return Math.min(0.0, (this.bo3.get(k2) ?? 0.0) + this.charLogProb(ch, c.slice(1).join("")));
      }
      c = c.slice(1);
    }
    if (c.length === 1) {
      const k1 = c[0];
      const row2 = this.n2.get(k1);
      if (row2 !== undefined) {
        const hit = row2.get(ch);
        if (hit !== undefined) return hit;
        return Math.min(0.0, (this.bo2.get(k1) ?? 0.0) + (this.unigrams.get(ch) ?? this.unkCharLogp));
      }
    }
    return this.unigrams.get(ch) ?? this.unkCharLogp;
  }
  avgWordCharLogProb(word, maxOrder = 4) {
    const order = typeof maxOrder === "object" && maxOrder !== null ? Number(maxOrder.maxOrder ?? maxOrder.max_order ?? 4) : Number(maxOrder);
    const w = normalizeKnText(word).toLowerCase();
    const wChars = Array.from(w);
    if (!wChars.length) return this.unkCharLogp;
    const padded = [CHAR_BOS, CHAR_BOS, CHAR_BOS, ...wChars, CHAR_EOS];
    let total = 0.0;
    const nSteps = wChars.length + 1;
    const ctxLen = Math.max(0, Math.min(Math.trunc(order) - 1, 3));
    for (let idx = 3; idx < 3 + nSteps; idx++) {
      const ctx = ctxLen > 0 ? padded.slice(idx - ctxLen, idx).join("") : "";
      total += this.charLogProb(padded[idx], ctx);
    }
    return total / nSteps + banglaOrthographyPenaltyPerChar(w);
  }
}

export class ModifiedKneserNeyLM {
  constructor({
    unigrams = null, bigrams = null, backoff2 = null, trigrams = null, backoff3 = null, charLm = null,
    unkLogp = -11.5, tailUniLogp = -9.5, oovCeilLogp = -7.0, charSlope = 2.5,
    defaultCharBackoffWeight = DEFAULT_CHAR_BACKOFF_WEIGHT, discounts2 = [0.5, 1.0, 1.5], discounts3 = [0.5, 1.0, 1.5], meta = null,
  } = {}) {
    this.unigrams = toFloatMap(unigrams);
    this.bigrams = toNestedFloatMap(bigrams);
    this.backoff2 = toFloatMap(backoff2);
    this.trigrams = new Map();
    if (trigrams instanceof Map) {
      for (const [u, byV] of trigrams.entries()) this.trigrams.set(String(u), toNestedFloatMap(byV));
    }
    this.backoff3 = toNestedFloatMap(backoff3);
    this.charLm = charLm instanceof Char4GramBackoffLM ? charLm : Char4GramBackoffLM.fromDict(charLm);
    this.unkLogp = Number(unkLogp);
    this.tailUniLogp = Number(tailUniLogp);
    this.oovCeilLogp = Number(oovCeilLogp);
    this.charSlope = Number(charSlope);
    this.defaultCharBackoffWeight = Number(defaultCharBackoffWeight);
    this.discounts2 = [Number(discounts2[0]), Number(discounts2[1]), Number(discounts2[2])];
    this.discounts3 = [Number(discounts3[0]), Number(discounts3[1]), Number(discounts3[2])];
    this.meta = meta ? { ...meta } : {};
  }
  get vocabSize() { return this.unigrams.size; }
  get bigramCount() { let n = 0; for (const m of this.bigrams.values()) n += m.size; return n; }
  get trigramCount() { let n = 0; for (const byV of this.trigrams.values()) for (const m of byV.values()) n += m.size; return n; }
  get charNgramCount() { return this.charLm.numEntries; }
  static fromDict(data) {
    const d = data || {};
    const vocab = (d.v || []).map((w) => String(w));
    const unigrams = new Map();
    for (const pair of d.u || []) unigrams.set(vocab[Math.trunc(Number(pair[0]))], Number(pair[1]));
    const bigrams = new Map(), backoff2 = new Map();
    for (const entry of d.b || []) {
      const v = vocab[Math.trunc(Number(entry[0]))], row = new Map();
      for (const pair of entry[1] || []) row.set(vocab[Math.trunc(Number(pair[0]))], Number(pair[1]));
      bigrams.set(v, row);
      backoff2.set(v, Number(entry[2]));
    }
    const trigrams = new Map(), backoff3 = new Map();
    for (const entry of d.t || []) {
      const u = vocab[Math.trunc(Number(entry[0]))], v = vocab[Math.trunc(Number(entry[1]))], row = new Map();
      for (const pair of entry[2] || []) row.set(vocab[Math.trunc(Number(pair[0]))], Number(pair[1]));
      let byV = trigrams.get(u);
      if (!byV) { byV = new Map(); trigrams.set(u, byV); }
      byV.set(v, row);
      let boByV = backoff3.get(u);
      if (!boByV) { boByV = new Map(); backoff3.set(u, boByV); }
      boByV.set(v, Number(entry[3]));
    }
    const d2 = d.d2 || [0.5, 1.0, 1.5], d3 = d.d3 || [0.5, 1.0, 1.5];
    return new ModifiedKneserNeyLM({
      unigrams, bigrams, backoff2, trigrams, backoff3, charLm: Char4GramBackoffLM.fromDict(d.c),
      unkLogp: d.unk ?? -11.5, tailUniLogp: d.tail ?? -9.5, oovCeilLogp: d.ceil ?? -7.0,
      charSlope: d.slope ?? 2.5, defaultCharBackoffWeight: d.cw ?? DEFAULT_CHAR_BACKOFF_WEIGHT,
      discounts2: d2, discounts3: d3, meta: d.meta || {},
    });
  }
  oovLogProb(word, charBackoffWeight = null) {
    const rawCw = typeof charBackoffWeight === "object" && charBackoffWeight !== null
      ? (charBackoffWeight.charBackoffWeight ?? charBackoffWeight.char_backoff_weight ?? null)
      : charBackoffWeight;
    const cw = rawCw === null || rawCw === undefined ? this.defaultCharBackoffWeight : Math.max(0.0, Number(rawCw));
    if (cw <= 0.0 || this.charLm.numEntries === 0) return this.unkLogp;
    const avgClp = this.charLm.avgWordCharLogProb(word);
    const alpha = Math.min(cw, 1.0);
    const baseOov = (1.0 - alpha) * this.unkLogp + alpha * this.tailUniLogp;
    const lp = baseOov + cw * this.charSlope * (avgClp - this.charLm.refAvgLogp);
    const floorLp = this.unkLogp - 8.0, ceilLp = Math.min(this.oovCeilLogp, -0.5);
    return lp < floorLp ? floorLp : (lp > ceilLp ? ceilLp : lp);
  }
  unigramLogProb(word, charBackoffWeight = null) {
    const hit = this.unigrams.get(word);
    return hit !== undefined ? hit : this.oovLogProb(word, charBackoffWeight);
  }
  bigramLogProb(word, prev = null, charBackoffWeight = null) {
    if (prev === null || prev === undefined) return this.unigramLogProb(word, charBackoffWeight);
    const row = this.bigrams.get(prev);
    if (row !== undefined) {
      const hit = row.get(word);
      if (hit !== undefined) return hit;
      return Math.min(0.0, (this.backoff2.get(prev) ?? 0.0) + this.unigramLogProb(word, charBackoffWeight));
    }
    return this.unigramLogProb(word, charBackoffWeight);
  }
  wordLogProb(word, prev = null, prev2 = null, charBackoffWeight = null) {
    if (prev2 !== null && prev2 !== undefined && prev !== null && prev !== undefined) {
      const row3 = this.trigrams.get(prev2)?.get(prev);
      if (row3 !== undefined) {
        const hit3 = row3.get(word);
        if (hit3 !== undefined) return hit3;
        return Math.min(0.0, (this.backoff3.get(prev2)?.get(prev) ?? 0.0) + this.bigramLogProb(word, prev, charBackoffWeight));
      }
    }
    return this.bigramLogProb(word, prev, charBackoffWeight);
  }
  scoreWords(words, includeEos = true, charBackoffWeight = null) {
    let useEos = true, cw = charBackoffWeight;
    if (typeof includeEos === "object" && includeEos !== null) {
      useEos = (includeEos.includeEos ?? includeEos.include_eos) !== false;
      cw = includeEos.charBackoffWeight ?? includeEos.char_backoff_weight ?? null;
    } else {
      useEos = Boolean(includeEos);
    }
    if (!words || !words.length) return 0.0;
    let total = 0.0, p2 = BOS, p1 = BOS;
    for (let i = 0; i < words.length; i++) {
      total += this.wordLogProb(words[i], p1, p2, cw);
      p2 = p1; p1 = words[i];
    }
    return useEos ? total + this.wordLogProb(EOS, p1, p2, cw) : total;
  }
  score(text, includeEos = true, charBackoffWeight = null) {
    return this.scoreWords(tokenizeKnText(text), includeEos, charBackoffWeight);
  }
  countOovWords(words) {
    let n = 0;
    for (const w of words || []) if (!this.unigrams.has(w)) n += 1;
    return n;
  }
}

export function rescoreCtcNbestWithKnLm(
  nbestHyps, lm, lmWeight = DEFAULT_KN3_LM_WEIGHT, wordBonus = DEFAULT_KN3_WORD_BONUS,
  charBackoffWeight = DEFAULT_CHAR_BACKOFF_WEIGHT, includeEos = true
) {
  let lw = DEFAULT_KN3_LM_WEIGHT, wb = DEFAULT_KN3_WORD_BONUS, cw = DEFAULT_CHAR_BACKOFF_WEIGHT, useEos = true;
  if (typeof lmWeight === "object" && lmWeight !== null) {
    lw = Number(lmWeight.lmWeight ?? lmWeight.lm_weight ?? DEFAULT_KN3_LM_WEIGHT);
    wb = Number(lmWeight.wordBonus ?? lmWeight.word_bonus ?? DEFAULT_KN3_WORD_BONUS);
    cw = Number(lmWeight.charBackoffWeight ?? lmWeight.char_backoff_weight ?? DEFAULT_CHAR_BACKOFF_WEIGHT);
    useEos = (lmWeight.includeEos ?? lmWeight.include_eos) !== false;
  } else {
    lw = Number(lmWeight); wb = Number(wordBonus); cw = Number(charBackoffWeight);
    useEos = typeof includeEos === "object" && includeEos !== null ? (includeEos.includeEos ?? includeEos.include_eos) !== false : Boolean(includeEos);
  }
  const merged = new Map();
  for (const item of nbestHyps || []) {
    const hyp = Array.isArray(item) ? item[0] : item.text;
    const ac = Number(Array.isArray(item) ? item[1] : (item.acoustic_score ?? item.acousticScore ?? item.score ?? 0.0));
    const norm = normalizeKnText(hyp);
    merged.set(norm, merged.has(norm) ? logAdd(merged.get(norm), ac) : ac);
  }
  const ranked = [];
  for (const [text, ac] of merged.entries()) {
    const toks = tokenizeKnText(text);
    let lp = 0.0, oovCount = 0;
    if (lm && toks.length) {
      lp = lm.scoreWords(toks, useEos, cw);
      oovCount = typeof lm.countOovWords === "function" ? lm.countOovWords(toks) : 0;
    }
    ranked.push({ text, score: ac + (lm ? lw * lp : 0.0) + wb * toks.length, acoustic_score: ac, lm_score: lp, word_count: toks.length, oov_count: oovCount });
  }
  ranked.sort((a, b) => (a.score !== b.score ? (b.score > a.score ? 1 : -1) : (a.acoustic_score !== b.acoustic_score ? (b.acoustic_score > a.acoustic_score ? 1 : -1) : (a.text < b.text ? -1 : (a.text > b.text ? 1 : 0)))));
  return ranked;
}

async function gunzipBytes(u8) {
  const slice = new Uint8Array(u8.buffer, u8.byteOffset, u8.byteLength);
  if (typeof DecompressionStream === "function") {
    const ds = new DecompressionStream("gzip");
    const writeAll = async () => { const w = ds.writable.getWriter(); await w.write(slice); await w.close(); };
    const readAll = async () => {
      const r = ds.readable.getReader(), chunks = [];
      let total = 0;
      for (;;) { const { value, done } = await r.read(); if (done) break; chunks.push(value); total += value.byteLength; }
      const out = new Uint8Array(total);
      let off = 0;
      for (const c of chunks) { out.set(c, off); off += c.byteLength; }
      return out;
    };
    const [, out] = await Promise.all([writeAll(), readAll()]);
    return out;
  }
  const zlibMod = await import("node:zlib");
  const out = zlibMod.gunzipSync(slice);
  return new Uint8Array(out.buffer, out.byteOffset, out.byteLength);
}

export async function loadEarLmFromBytes(bytes) {
  let u8;
  if (bytes instanceof Uint8Array) u8 = bytes;
  else if (bytes instanceof ArrayBuffer) u8 = new Uint8Array(bytes);
  else if (ArrayBuffer.isView(bytes)) u8 = new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  else throw new TypeError("loadEarLmFromBytes expects ArrayBuffer or TypedArray bytes");
  const rawBytes = u8.byteLength >= 2 && u8[0] === 0x1f && u8[1] === 0x8b ? await gunzipBytes(u8) : u8;
  const raw = JSON.parse(new TextDecoder("utf-8").decode(rawBytes));
  if (raw && (raw.schema_version === 2 || Array.isArray(raw.v))) return ModifiedKneserNeyLM.fromDict(raw);
  return CompactBigramLM.fromDict(raw);
}
