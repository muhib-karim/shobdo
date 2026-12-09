/**
 * 1:1 zero-dependency ESM mirror of shobdo/pipeline.py CalibratedRepairGuard (EXP-CHAIN-001).
 * Worker-safe (no window/document). License: Apache-2.0
 */

const DEPENDENT_MARKS = new Set("\u09bc\u09be\u09bf\u09c0\u09c1\u09c2\u09c3\u09c7\u09c8\u09cb\u09cc\u09cd\u09d7");
const KAR_SIGNS = new Set("\u09be\u09bf\u09c0\u09c1\u09c2\u09c3\u09c4\u09c7\u09c8\u09cb\u09cc\u09d7");
const HASANTA = "\u09cd";
const SPECIAL_TAG_RE = /<[a-z][a-z0-9_]{0,15}>|\[[A-Za-z][A-Za-z0-9_-]{1,20}\]/g;
const AUTHENTIC_LATIN_TOKEN_RE = /(?<![A-Za-z\u0980-\u09ff])[A-Za-z]{2,}(?![A-Za-z\u0980-\u09ff])/g;
const ALPHA_RE = /^\p{L}$/u;

export const CALIBRATED_DEFAULTS = Object.freeze({
  confThreshold: 0.60,
  maxEditRatio: 0.08,
});

function round6(x) {
  const scaled = x * 1e6;
  const floored = Math.floor(scaled);
  const diff = scaled - floored;
  if (diff > 0.5) return (floored + 1) / 1e6;
  if (diff < 0.5) return floored / 1e6;
  return (floored % 2 === 0 ? floored : floored + 1) / 1e6;
}

function splitWords(text) {
  const s = String(text || "").trim();
  return s ? s.split(/\s+/) : [];
}

export function normalizeNfcBangla(text) {
  let s = String(text || "").normalize("NFC");
  if (s.includes("\u09bc")) {
    s = s.replace(/\u09a1\u09bc/g, "\u09dc").replace(/\u09a2\u09bc/g, "\u09dd").replace(/\u09af\u09bc/g, "\u09df");
  }
  const t = s.trim();
  return t ? t.replace(/\s+/g, " ") : "";
}

export function isValidBengaliNfc(text) {
  const s = String(text || "").trim();
  if (!s || s.includes(HASANTA + HASANTA)) return false;
  for (const tok of s.split(/\s+/)) {
    if (KAR_SIGNS.has(tok[0]) || tok[0] === HASANTA) return false;
    let prev = "";
    for (const ch of tok) {
      if (ch === prev && KAR_SIGNS.has(ch)) return false;
      prev = ch;
    }
  }
  return true;
}

export function levenshtein(a, b) {
  if (a === b) return 0;
  let sa = Array.from(a);
  let sb = Array.from(b);
  if (sa.length < sb.length) { const t = sa; sa = sb; sb = t; }
  if (!sb.length) return sa.length;
  const dp = new Int32Array(sb.length + 1);
  for (let j = 0; j <= sb.length; j++) dp[j] = j;
  for (let i = 1; i <= sa.length; i++) {
    let prev = dp[0];
    dp[0] = i;
    const ca = sa[i - 1];
    for (let j = 1; j <= sb.length; j++) {
      const cur = dp[j];
      if (ca === sb[j - 1]) {
        dp[j] = prev;
      } else {
        let m = prev;
        if (cur < m) m = cur;
        if (dp[j - 1] < m) m = dp[j - 1];
        dp[j] = 1 + m;
      }
      prev = cur;
    }
  }
  return dp[sb.length];
}

function maxConsecutiveNgramRun(words, n) {
  const best = new Map();
  if (words.length < n) return best;
  const limit = words.length - n + 1;
  for (let offset = 0; offset < n; offset++) {
    let idx = offset;
    while (idx < limit) {
      const ng = words.slice(idx, idx + n).join(" ");
      let run = 1;
      let nxt = idx + n;
      while (nxt < limit && words.slice(nxt, nxt + n).join(" ") === ng) {
        run += 1;
        nxt += n;
      }
      if (run > (best.get(ng) || 0)) best.set(ng, run);
      idx = nxt;
    }
  }
  return best;
}

function hasCharOrSubwordLoop(rawNorm, fixedNorm, maxRepeats) {
  const chars = Array.from(fixedNorm);
  // 1. Newly introduced consecutive Bengali dependent marks (e.g., double kar/hasanta)
  for (let i = 0; i < chars.length - 1; i++) {
    const ch = chars[i];
    if (DEPENDENT_MARKS.has(ch) && chars[i + 1] === ch) {
      if (!rawNorm.includes(ch + ch)) return true;
    }
  }

  // 2. Same character repeated >= 4 times back-to-back when not in raw
  let run = 1;
  for (let i = 1; i < chars.length; i++) {
    if (chars[i] === chars[i - 1]) {
      run += 1;
      if (run >= 4 && !rawNorm.includes(chars[i].repeat(4))) return true;
    } else {
      run = 1;
    }
  }

  // 3. No-space subword period loop inside a single token
  const minRep = Math.max(3, maxRepeats);
  for (const tok of splitWords(fixedNorm)) {
    const tChars = Array.from(tok);
    const tLen = tChars.length;
    const maxK = Math.min(12, Math.floor(tLen / minRep));
    for (let k = 2; k <= maxK; k++) {
      const maxStart = tLen - k * minRep;
      for (let start = 0; start <= maxStart; start++) {
        let matched = true;
        for (let m = k; m < k * minRep; m++) {
          if (tChars[start + m] !== tChars[start + (m % k)]) {
            matched = false;
            break;
          }
        }
        if (matched) {
          const repBlock = tChars.slice(start, start + k).join("").repeat(minRep);
          if (!rawNorm.includes(repBlock)) return true;
        }
      }
    }
  }
  return false;
}

export function hasDegenerateRepetition(rawNorm, fixedNorm, maxNgramRepeats = 3) {
  if (hasCharOrSubwordLoop(rawNorm, fixedNorm, maxNgramRepeats)) return true;
  const fWords = splitWords(fixedNorm);
  const rWords = splitWords(rawNorm);
  if (fWords.length < 3) return false;

  // Consecutive word n-gram runs: allow 2x Bengali reduplication (n=1), reject >=3x (n=1,2) or >=2x (n=3,4)
  for (const n of [1, 2, 3, 4]) {
    if (fWords.length < n * 2) continue;
    const reqRun = n <= 2 ? maxNgramRepeats : 2;
    const fRuns = maxConsecutiveNgramRun(fWords, n);
    const rRuns = maxConsecutiveNgramRun(rWords, n);
    for (const [ng, cnt] of fRuns.entries()) {
      if (cnt >= reqRun && cnt > (rRuns.get(ng) || 0)) return true;
    }
  }

  // Non-consecutive n-gram explosion (n >= 2) introduced by decoder looping
  for (const n of [2, 3, 4]) {
    if (fWords.length < n * maxNgramRepeats) continue;
    const fCounts = new Map();
    for (let i = 0; i <= fWords.length - n; i++) {
      const ng = fWords.slice(i, i + n).join(" ");
      fCounts.set(ng, (fCounts.get(ng) || 0) + 1);
    }
    const rCounts = new Map();
    for (let i = 0; i <= rWords.length - n; i++) {
      const ng = rWords.slice(i, i + n).join(" ");
      rCounts.set(ng, (rCounts.get(ng) || 0) + 1);
    }
    for (const [ng, cnt] of fCounts.entries()) {
      if (cnt >= maxNgramRepeats && cnt > (rCounts.get(ng) || 0)) return true;
    }
  }
  return false;
}

function scriptCounts(text) {
  let bn = 0, latin = 0, other = 0;
  for (const ch of text) {
    const cp = ch.codePointAt(0);
    if (cp >= 0x0980 && cp <= 0x09ff) bn += 1;
    else if ((cp >= 0x41 && cp <= 0x5a) || (cp >= 0x61 && cp <= 0x7a)) latin += 1;
    else if (ALPHA_RE.test(ch)) other += 1;
  }
  return [bn, latin, other];
}

export function hasSpuriousScriptSwitch(rawNorm, fixedNorm, maxSpuriousLatinRatio = 0.0) {
  const rawTags = new Set(rawNorm.match(SPECIAL_TAG_RE) || []);
  for (const tag of fixedNorm.match(SPECIAL_TAG_RE) || []) {
    if (!rawTags.has(tag)) return true;
  }

  const [rBn, rLat, rOth] = scriptCounts(rawNorm);
  const [fBn, fLat, fOth] = scriptCounts(fixedNorm);
  if (fOth > rOth) return true;
  if (rBn > 0 && rLat === 0) {
    if (fBn === 0) return true;
    if (fLat > 0) {
      const latRatio = fLat / Math.max(fBn + fLat, 1);
      if (latRatio > maxSpuriousLatinRatio) return true;
    }
  }
  return false;
}

function extractLatinTokens(text) {
  const stripped = text.replace(SPECIAL_TAG_RE, " ");
  return (stripped.match(AUTHENTIC_LATIN_TOKEN_RE) || []).map((tok) => tok.toLowerCase());
}

export function hasDeletedLatinToken(rawNorm, fixedNorm) {
  const rawTokens = extractLatinTokens(rawNorm);
  if (!rawTokens.length) return false;
  const fixedTokens = extractLatinTokens(fixedNorm);
  if (!fixedTokens.length) return true;

  const fixedCounts = new Map();
  for (const tok of fixedTokens) {
    fixedCounts.set(tok, (fixedCounts.get(tok) || 0) + 1);
  }
  const unmatchedRaw = [];
  for (const tok of rawTokens) {
    const cnt = fixedCounts.get(tok) || 0;
    if (cnt > 0) fixedCounts.set(tok, cnt - 1);
    else unmatchedRaw.push(tok);
  }
  if (!unmatchedRaw.length) return false;

  const unmatchedFixed = [];
  for (const tok of fixedTokens) {
    const cnt = fixedCounts.get(tok) || 0;
    if (cnt > 0) {
      unmatchedFixed.push(tok);
      fixedCounts.set(tok, cnt - 1);
    }
  }
  if (!unmatchedFixed.length) return true;

  // Allow hyphen/space merge or split of identical Latin letter streams (e.g. Wi-Fi <-> WiFi)
  if (unmatchedRaw.join("") === unmatchedFixed.join("")) return false;

  // Allow close spelling repairs on an existing Latin token (<=2 edits and <=40% of token length)
  const usedFixed = new Uint8Array(unmatchedFixed.length);
  for (const rTok of unmatchedRaw) {
    let bestIdx = -1;
    let bestDist = 1e9;
    for (let j = 0; j < unmatchedFixed.length; j++) {
      if (usedFixed[j]) continue;
      const fTok = unmatchedFixed[j];
      const d = levenshtein(rTok, fTok);
      const maxLen = Math.max(rTok.length, fTok.length);
      if (d <= 2 && d * 5 <= maxLen * 2 && d < bestDist) {
        bestDist = d;
        bestIdx = j;
      }
    }
    if (bestIdx < 0) return true;
    usedFixed[bestIdx] = 1;
  }
  return false;
}

function makeDecision(text, accepted, bypassed, reason, editRatio, lengthRatio, confidence) {
  return Object.freeze({
    text,
    accepted,
    bypassed,
    reason,
    edit_ratio: editRatio,
    length_ratio: lengthRatio,
    confidence: confidence === undefined ? null : confidence,
  });
}

export class CalibratedRepairGuard {
  constructor(opts = {}) {
    const o = opts || {};
    this.confThreshold = Number(o.confThreshold ?? o.conf_threshold ?? 0.90);
    this.maxEditRatio = Number(o.maxEditRatio ?? o.max_edit_ratio ?? 0.20);
    this.minLengthRatio = Number(o.minLengthRatio ?? o.min_length_ratio ?? 0.75);
    this.maxLengthRatio = Number(o.maxLengthRatio ?? o.max_length_ratio ?? 1.30);
    this.maxNgramRepeats = Math.trunc(Number(o.maxNgramRepeats ?? o.max_ngram_repeats ?? 3));
    this.maxSpuriousLatinRatio = Number(o.maxSpuriousLatinRatio ?? o.max_spurious_latin_ratio ?? 0.0);
    const reqNfc = o.requireValidNfc ?? o.require_valid_nfc;
    this.requireValidNfc = reqNfc === undefined ? true : Boolean(reqNfc);

    if (!(this.confThreshold >= 0.0 && this.confThreshold <= 1.0)) {
      throw new RangeError(`confThreshold must be in [0, 1], got ${this.confThreshold}`);
    }
    if (!(this.maxEditRatio >= 0.0)) {
      throw new RangeError(`maxEditRatio must be >= 0, got ${this.maxEditRatio}`);
    }
    if (!(this.minLengthRatio > 0.0 && this.minLengthRatio <= this.maxLengthRatio)) {
      throw new RangeError(
        `length ratio bounds must satisfy 0 < min <= max, got [${this.minLengthRatio}, ${this.maxLengthRatio}]`
      );
    }
    if (!Number.isFinite(this.maxNgramRepeats) || this.maxNgramRepeats < 2) {
      throw new RangeError(`maxNgramRepeats must be >= 2, got ${this.maxNgramRepeats}`);
    }
    Object.freeze(this);
  }

  static forOcr(confThreshold = 0.92, maxEditRatio = 0.18, opts = {}) {
    if (typeof confThreshold === "object" && confThreshold !== null) {
      return new CalibratedRepairGuard({ confThreshold: 0.92, maxEditRatio: 0.18, ...confThreshold });
    }
    return new CalibratedRepairGuard({ ...opts, confThreshold, maxEditRatio });
  }

  static forAsr(confThreshold = 0.85, maxEditRatio = 0.22, opts = {}) {
    if (typeof confThreshold === "object" && confThreshold !== null) {
      return new CalibratedRepairGuard({ confThreshold: 0.85, maxEditRatio: 0.22, ...confThreshold });
    }
    return new CalibratedRepairGuard({ ...opts, confThreshold, maxEditRatio });
  }

  static calibrated(opts = {}) {
    return new CalibratedRepairGuard({ ...CALIBRATED_DEFAULTS, ...(opts || {}) });
  }

  shouldRoute(rawText, confidence = null) {
    if (!String(rawText || "").trim()) return false;
    if (this.requireValidNfc && !isValidBengaliNfc(rawText)) return true;
    if (confidence === null || confidence === undefined) return true;
    return Number(confidence) < this.confThreshold;
  }

  evaluateRewrite(rawText, candidateText, confidence = null) {
    const rawNorm = normalizeNfcBangla(rawText);
    const fixedNorm = normalizeNfcBangla(candidateText);
    if (!rawNorm) return makeDecision("", false, true, "empty_input", 0.0, 1.0, confidence);
    if (!fixedNorm) return makeDecision(rawText, false, false, "empty_rewrite", 1.0, 0.0, confidence);

    const rawLen = Array.from(rawNorm).length;
    const fixedLen = Array.from(fixedNorm).length;
    const denom = Math.max(rawLen, 1);
    const lengthRatio = fixedLen / denom;
    const editRatio = levenshtein(rawNorm, fixedNorm) / denom;

    if (fixedNorm === rawNorm) {
      return makeDecision(fixedNorm, true, false, "identity", 0.0, 1.0, confidence);
    }
    if (hasDegenerateRepetition(rawNorm, fixedNorm, this.maxNgramRepeats)) {
      return makeDecision(rawText, false, false, "degenerate_repetition", round6(editRatio), round6(lengthRatio), confidence);
    }
    if (hasSpuriousScriptSwitch(rawNorm, fixedNorm, this.maxSpuriousLatinRatio)) {
      return makeDecision(rawText, false, false, "spurious_script_switch", round6(editRatio), round6(lengthRatio), confidence);
    }
    if (hasDeletedLatinToken(rawNorm, fixedNorm)) {
      return makeDecision(rawText, false, false, "latin_token_deleted", round6(editRatio), round6(lengthRatio), confidence);
    }
    if (this.requireValidNfc && isValidBengaliNfc(rawNorm) && !isValidBengaliNfc(fixedNorm)) {
      return makeDecision(rawText, false, false, "invalid_bengali_nfc", round6(editRatio), round6(lengthRatio), confidence);
    }
    if (lengthRatio < this.minLengthRatio || lengthRatio > this.maxLengthRatio) {
      return makeDecision(rawText, false, false, "length_ratio_out_of_bounds", round6(editRatio), round6(lengthRatio), confidence);
    }
    if (editRatio > this.maxEditRatio) {
      return makeDecision(rawText, false, false, "edit_ratio_exceeded", round6(editRatio), round6(lengthRatio), confidence);
    }

    return makeDecision(candidateText, true, false, "accepted", round6(editRatio), round6(lengthRatio), confidence);
  }

  repair(rawText, repairFn, confidence = null, opts = {}) {
    const forceSense = Boolean(opts && (opts.forceSense ?? opts.force_sense));
    if (!String(rawText || "").trim()) {
      return makeDecision("", false, true, "empty_input", 0.0, 1.0, confidence);
    }
    if (!forceSense && !this.shouldRoute(rawText, confidence)) {
      return makeDecision(rawText, false, true, "high_confidence_bypass", 0.0, 1.0, confidence);
    }
    const candidate = typeof repairFn === "function" ? repairFn(rawText) : repairFn;
    return this.evaluateRewrite(rawText, candidate, confidence);
  }
}

export function evaluateRepairGuard(rawText, candidateText, confidence = null, opts = {}) {
  let guard;
  let forceSense = false;
  if (opts instanceof CalibratedRepairGuard) {
    guard = opts;
  } else {
    const o = opts || {};
    forceSense = Boolean(o.forceSense ?? o.force_sense);
    if (o.preset === "asr") guard = CalibratedRepairGuard.forAsr(o);
    else if (o.preset === "ocr") guard = CalibratedRepairGuard.forOcr(o);
    else guard = CalibratedRepairGuard.calibrated(o);
  }
  return guard.repair(rawText, () => candidateText, confidence, { forceSense });
}
