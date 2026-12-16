/**
 * 1:1 zero-dependency ESM mirror of shobdo/pipeline.py CalibratedRepairGuard (EXP-CHAIN-001).
 * Worker-safe (no window/document). License: Apache-2.0
 */

const DEPENDENT_MARKS = new Set("\u09bc\u09be\u09bf\u09c0\u09c1\u09c2\u09c3\u09c7\u09c8\u09cb\u09cc\u09cd\u09d7");
const KAR_SIGNS = new Set("\u09be\u09bf\u09c0\u09c1\u09c2\u09c3\u09c4\u09c7\u09c8\u09cb\u09cc\u09d7");
const HASANTA = "\u09cd", SPECIAL_TAG_RE = /<[a-z][a-z0-9_]{0,15}>|\[[A-Za-z][A-Za-z0-9_-]{1,20}\]/g, AUTHENTIC_LATIN_TOKEN_RE = /(?<![A-Za-z\u0980-\u09ff])[A-Za-z]{2,}(?![A-Za-z\u0980-\u09ff])/g, ALPHA_RE = /^\p{L}$/u;

export const CALIBRATED_DEFAULTS = Object.freeze({ confThreshold: 0.60, maxEditRatio: 0.08 });

function round6(x) {
  const s = x * 1e6, fl = Math.floor(s), diff = s - fl;
  return (diff > 0.5 ? fl + 1 : diff < 0.5 ? fl : (fl % 2 === 0 ? fl : fl + 1)) / 1e6;
}
const splitWords = (t) => { const s = String(t || "").trim(); return s ? s.split(/\s+/) : []; };

export function normalizeNfcBangla(text) {
  let s = String(text || "").normalize("NFC");
  if (s.includes("\u09bc")) s = s.replace(/\u09a1\u09bc/g, "\u09dc").replace(/\u09a2\u09bc/g, "\u09dd").replace(/\u09af\u09bc/g, "\u09df");
  const t = s.trim(); return t ? t.replace(/\s+/g, " ") : "";
}

export function isValidBengaliNfc(text) {
  const s = String(text || "").trim();
  if (!s || s.includes(HASANTA + HASANTA)) return false;
  for (const tok of s.split(/\s+/)) {
    if (KAR_SIGNS.has(tok[0]) || tok[0] === HASANTA) return false;
    let prev = "";
    for (const ch of tok) { if (ch === prev && KAR_SIGNS.has(ch)) return false; prev = ch; }
  }
  return true;
}

export function levenshtein(a, b) {
  if (a === b) return 0;
  let sa = Array.from(a), sb = Array.from(b);
  if (sa.length < sb.length) { const t = sa; sa = sb; sb = t; }
  if (!sb.length) return sa.length;
  const dp = new Int32Array(sb.length + 1);
  for (let j = 0; j <= sb.length; j++) dp[j] = j;
  for (let i = 1; i <= sa.length; i++) {
    let prev = dp[0]; dp[0] = i; const ca = sa[i - 1];
    for (let j = 1; j <= sb.length; j++) { const cur = dp[j]; dp[j] = ca === sb[j - 1] ? prev : 1 + Math.min(prev, cur, dp[j - 1]); prev = cur; }
  }
  return dp[sb.length];
}

function maxConsecutiveNgramRun(words, n) {
  const best = new Map(), limit = words.length - n + 1;
  if (words.length < n) return best;
  for (let off = 0; off < n; off++) {
    for (let idx = off; idx < limit; ) {
      const ng = words.slice(idx, idx + n).join(" "); let run = 1, nxt = idx + n;
      while (nxt < limit && words.slice(nxt, nxt + n).join(" ") === ng) { run += 1; nxt += n; }
      if (run > (best.get(ng) || 0)) best.set(ng, run);
      idx = nxt;
    }
  }
  return best;
}

function hasCharOrSubwordLoop(rawNorm, fixedNorm, maxRepeats) {
  const chars = Array.from(fixedNorm); let run = 1;
  for (let i = 0; i < chars.length; i++) {
    const ch = chars[i];
    if (i < chars.length - 1 && DEPENDENT_MARKS.has(ch) && chars[i + 1] === ch && !rawNorm.includes(ch + ch)) return true;
    if (i > 0) { run = ch === chars[i - 1] ? run + 1 : 1; if (run >= 4 && !rawNorm.includes(ch.repeat(4))) return true; }
  }
  const minRep = Math.max(3, maxRepeats);
  for (const tok of splitWords(fixedNorm)) {
    const tc = Array.from(tok), tLen = tc.length, maxK = Math.min(12, Math.floor(tLen / minRep));
    for (let k = 2; k <= maxK; k++) for (let st = 0; st <= tLen - k * minRep; st++) {
      let ok = true; for (let m = k; m < k * minRep; m++) if (tc[st + m] !== tc[st + (m % k)]) { ok = false; break; }
      if (ok && !rawNorm.includes(tc.slice(st, st + k).join("").repeat(minRep))) return true;
    }
  }
  return false;
}

export function hasDegenerateRepetition(rawNorm, fixedNorm, maxNgramRepeats = 3) {
  if (hasCharOrSubwordLoop(rawNorm, fixedNorm, maxNgramRepeats)) return true;
  const fW = splitWords(fixedNorm), rW = splitWords(rawNorm);
  if (fW.length < 3) return false;
  for (const n of [1, 2, 3, 4]) {
    if (fW.length < n * 2) continue;
    const req = n <= 2 ? maxNgramRepeats : 2, fRuns = maxConsecutiveNgramRun(fW, n), rRuns = maxConsecutiveNgramRun(rW, n);
    for (const [ng, cnt] of fRuns.entries()) if (cnt >= req && cnt > (rRuns.get(ng) || 0)) return true;
  }
  const cntMap = (ws, n) => { const m = new Map(); for (let i = 0; i <= ws.length - n; i++) { const ng = ws.slice(i, i + n).join(" "); m.set(ng, (m.get(ng) || 0) + 1); } return m; };
  for (const n of [2, 3, 4]) {
    if (fW.length < n * maxNgramRepeats) continue;
    const fc = cntMap(fW, n), rc = cntMap(rW, n);
    for (const [ng, cnt] of fc.entries()) if (cnt >= maxNgramRepeats && cnt > (rc.get(ng) || 0)) return true;
  }
  return false;
}

function scriptCounts(text) {
  let bn = 0, latin = 0, other = 0;
  for (const ch of text) { const cp = ch.codePointAt(0); if (cp >= 0x0980 && cp <= 0x09ff) bn++; else if ((cp >= 0x41 && cp <= 0x5a) || (cp >= 0x61 && cp <= 0x7a)) latin++; else if (ALPHA_RE.test(ch)) other++; }
  return [bn, latin, other];
}

export function hasSpuriousScriptSwitch(rawNorm, fixedNorm, maxSpuriousLatinRatio = 0.0) {
  const rawTags = new Set(rawNorm.match(SPECIAL_TAG_RE) || []);
  for (const tag of fixedNorm.match(SPECIAL_TAG_RE) || []) if (!rawTags.has(tag)) return true;
  const [rBn, rLat, rOth] = scriptCounts(rawNorm), [fBn, fLat, fOth] = scriptCounts(fixedNorm);
  if (fOth > rOth) return true;
  if (rBn > 0 && rLat === 0 && (fBn === 0 || (fLat > 0 && fLat / Math.max(fBn + fLat, 1) > maxSpuriousLatinRatio))) return true;
  return false;
}

const extractLatinTokens = (text) => (text.replace(SPECIAL_TAG_RE, " ").match(AUTHENTIC_LATIN_TOKEN_RE) || []).map((t) => t.toLowerCase());

export function hasDeletedLatinToken(rawNorm, fixedNorm) {
  const rawTokens = extractLatinTokens(rawNorm); if (!rawTokens.length) return false;
  const fixedTokens = extractLatinTokens(fixedNorm); if (!fixedTokens.length) return true;
  const fixedCounts = new Map(); for (const t of fixedTokens) fixedCounts.set(t, (fixedCounts.get(t) || 0) + 1);
  const uRaw = []; for (const t of rawTokens) { const c = fixedCounts.get(t) || 0; if (c > 0) fixedCounts.set(t, c - 1); else uRaw.push(t); }
  if (!uRaw.length) return false;
  const uFix = []; for (const t of fixedTokens) { const c = fixedCounts.get(t) || 0; if (c > 0) { uFix.push(t); fixedCounts.set(t, c - 1); } }
  if (!uFix.length) return true;
  if (uRaw.join("") === uFix.join("")) return false;
  const used = new Uint8Array(uFix.length);
  for (const rT of uRaw) {
    let bestJ = -1, bestD = 1e9;
    for (let j = 0; j < uFix.length; j++) if (!used[j]) { const d = levenshtein(rT, uFix[j]), ml = Math.max(rT.length, uFix[j].length); if (d <= 2 && d * 5 <= ml * 2 && d < bestD) { bestD = d; bestJ = j; } }
    if (bestJ < 0) return true;
    used[bestJ] = 1;
  }
  return false;
}

const makeDecision = (text, accepted, bypassed, reason, editRatio, lengthRatio, confidence) =>
  Object.freeze({ text, accepted, bypassed, reason, edit_ratio: editRatio, length_ratio: lengthRatio, confidence: confidence === undefined ? null : confidence });

export class CalibratedRepairGuard {
  constructor(opts = {}) {
    const o = opts || {}, reqNfc = o.requireValidNfc ?? o.require_valid_nfc;
    this.confThreshold = Number(o.confThreshold ?? o.conf_threshold ?? 0.90);
    this.maxEditRatio = Number(o.maxEditRatio ?? o.max_edit_ratio ?? 0.20);
    this.minLengthRatio = Number(o.minLengthRatio ?? o.min_length_ratio ?? 0.75);
    this.maxLengthRatio = Number(o.maxLengthRatio ?? o.max_length_ratio ?? 1.30);
    this.maxNgramRepeats = Math.trunc(Number(o.maxNgramRepeats ?? o.max_ngram_repeats ?? 3));
    this.maxSpuriousLatinRatio = Number(o.maxSpuriousLatinRatio ?? o.max_spurious_latin_ratio ?? 0.0);
    this.requireValidNfc = reqNfc === undefined ? true : Boolean(reqNfc);
    if (!(this.confThreshold >= 0 && this.confThreshold <= 1)) throw new RangeError(`confThreshold must be in [0, 1], got ${this.confThreshold}`);
    if (!(this.maxEditRatio >= 0)) throw new RangeError(`maxEditRatio must be >= 0, got ${this.maxEditRatio}`);
    if (!(this.minLengthRatio > 0 && this.minLengthRatio <= this.maxLengthRatio)) throw new RangeError(`length ratio bounds must satisfy 0 < min <= max, got [${this.minLengthRatio}, ${this.maxLengthRatio}]`);
    if (!Number.isFinite(this.maxNgramRepeats) || this.maxNgramRepeats < 2) throw new RangeError(`maxNgramRepeats must be >= 2, got ${this.maxNgramRepeats}`);
    Object.freeze(this);
  }
  static forOcr(confThreshold = 0.92, maxEditRatio = 0.18, opts = {}) { return typeof confThreshold === "object" && confThreshold !== null ? new CalibratedRepairGuard({ confThreshold: 0.92, maxEditRatio: 0.18, ...confThreshold }) : new CalibratedRepairGuard({ ...opts, confThreshold, maxEditRatio }); }
  static forAsr(confThreshold = 0.85, maxEditRatio = 0.22, opts = {}) { return typeof confThreshold === "object" && confThreshold !== null ? new CalibratedRepairGuard({ confThreshold: 0.85, maxEditRatio: 0.22, ...confThreshold }) : new CalibratedRepairGuard({ ...opts, confThreshold, maxEditRatio }); }
  static calibrated(opts = {}) { return new CalibratedRepairGuard({ ...CALIBRATED_DEFAULTS, ...(opts || {}) }); }

  shouldRoute(rawText, confidence = null) {
    if (!String(rawText || "").trim()) return false;
    if (this.requireValidNfc && !isValidBengaliNfc(rawText)) return true;
    return (confidence === null || confidence === undefined) ? true : Number(confidence) < this.confThreshold;
  }

  evaluateRewrite(rawText, candidateText, confidence = null) {
    const rawNorm = normalizeNfcBangla(rawText), fixedNorm = normalizeNfcBangla(candidateText);
    if (!rawNorm) return makeDecision("", false, true, "empty_input", 0.0, 1.0, confidence);
    if (!fixedNorm) return makeDecision(rawText, false, false, "empty_rewrite", 1.0, 0.0, confidence);
    const denom = Math.max(Array.from(rawNorm).length, 1), lr = Array.from(fixedNorm).length / denom, er = levenshtein(rawNorm, fixedNorm) / denom;
    if (fixedNorm === rawNorm) return makeDecision(fixedNorm, true, false, "identity", 0.0, 1.0, confidence);
    const fail = (reason) => makeDecision(rawText, false, false, reason, round6(er), round6(lr), confidence);
    if (hasDegenerateRepetition(rawNorm, fixedNorm, this.maxNgramRepeats)) return fail("degenerate_repetition");
    if (hasSpuriousScriptSwitch(rawNorm, fixedNorm, this.maxSpuriousLatinRatio)) return fail("spurious_script_switch");
    if (hasDeletedLatinToken(rawNorm, fixedNorm)) return fail("latin_token_deleted");
    if (this.requireValidNfc && isValidBengaliNfc(rawNorm) && !isValidBengaliNfc(fixedNorm)) return fail("invalid_bengali_nfc");
    if (lr < this.minLengthRatio || lr > this.maxLengthRatio) return fail("length_ratio_out_of_bounds");
    if (er > this.maxEditRatio) return fail("edit_ratio_exceeded");
    return makeDecision(candidateText, true, false, "accepted", round6(er), round6(lr), confidence);
  }

  repair(rawText, repairFn, confidence = null, opts = {}) {
    const forceSense = Boolean(opts && (opts.forceSense ?? opts.force_sense));
    if (!String(rawText || "").trim()) return makeDecision("", false, true, "empty_input", 0.0, 1.0, confidence);
    if (!forceSense && !this.shouldRoute(rawText, confidence)) return makeDecision(rawText, false, true, "high_confidence_bypass", 0.0, 1.0, confidence);
    return this.evaluateRewrite(rawText, typeof repairFn === "function" ? repairFn(rawText) : repairFn, confidence);
  }
}

export function evaluateRepairGuard(rawText, candidateText, confidence = null, opts = {}) {
  let guard, forceSense = false;
  if (opts instanceof CalibratedRepairGuard) guard = opts;
  else {
    const o = opts || {}; forceSense = Boolean(o.forceSense ?? o.force_sense);
    guard = o.preset === "asr" ? CalibratedRepairGuard.forAsr(o) : o.preset === "ocr" ? CalibratedRepairGuard.forOcr(o) : CalibratedRepairGuard.calibrated(o);
  }
  return guard.repair(rawText, () => candidateText, confidence, { forceSense });
}
