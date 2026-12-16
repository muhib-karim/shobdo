/**
 * Browser/Worker/Node ONNX Runtime runner for Shobdo Guard v1.0 safety, injection, PII & intent.
 * Implements exact FNV-1a + byte/ngram tokenizer and PII regex parity with shobdo_guard.
 * Worker-safe (no window/document). License: Apache-2.0
 */

import { ModelStore } from "./model_store.js";
import { fetchCachedBuffer, lookupManifestSha256, reportDiagnostic } from "./shared.js";

export const GUARD_ONNX_FILE = "shobdo-guard-v1-int8.onnx";
export const GUARD_META_FILE = "shobdo-guard-meta.json";

export const GUARD_SAFETY_LABELS = Object.freeze([
  "safe",
  "prompt_injection",
  "pii_leak",
  "hate_harassment",
  "fraud_scam",
  "self_harm_or_violence",
]);

export const GUARD_INTENT_LABELS = Object.freeze([
  "fintech_kyc",
  "telecom_support",
  "healthcare_triage",
  "ecommerce_order",
  "education_tutor",
  "general_qa",
]);

export const GUARD_PII_ENTITY_TYPES = Object.freeze([
  "BD_NID",
  "BD_PHONE",
  "IN_PHONE",
  "MOBILE_WALLET",
  "BANK_ACCOUNT_IBAN",
  "EMAIL",
  "DATE",
]);

export const GUARD_PII_BIO_LABELS = Object.freeze([
  "O",
  "B-BD_NID",
  "I-BD_NID",
  "B-BD_PHONE",
  "I-BD_PHONE",
  "B-IN_PHONE",
  "I-IN_PHONE",
  "B-MOBILE_WALLET",
  "I-MOBILE_WALLET",
  "B-BANK_ACCOUNT_IBAN",
  "I-BANK_ACCOUNT_IBAN",
  "B-EMAIL",
  "I-EMAIL",
  "B-DATE",
  "I-DATE",
]);

export const GUARD_DEFAULT_CONFIG = Object.freeze({
  maxSeqLen: 160,
  byteVocabSize: 384,
  ngramBuckets: 2048,
  dModel: 256,
  nLayers: 6,
  nHeads: 8,
  dFf: 512,
  convKernel: 5,
  nSafetyClasses: 6,
  nPiiTags: 15,
  nIntentClasses: 6,
  safetyLabels: GUARD_SAFETY_LABELS,
  piiBioLabels: GUARD_PII_BIO_LABELS,
  intentLabels: GUARD_INTENT_LABELS,
});

const PAD_ID = 0;
const BOS_ID = 1;
const UTF8_ENC = new TextEncoder();

const BN_DIGITS = "\u09e6\u09e7\u09e8\u09e9\u09ea\u09eb\u09ec\u09ed\u09ee\u09ef";
const NUKTA_COMPOSE = [
  ["\u09a1\u09bc", "\u09dc"],
  ["\u09a2\u09bc", "\u09dd"],
  ["\u09af\u09bc", "\u09df"],
];

export function normalizeBengaliDigits(text) {
  const src = text === null || text === undefined ? "" : String(text);
  let out = "";
  for (let i = 0; i < src.length; i++) {
    const ch = src[i];
    const idx = BN_DIGITS.indexOf(ch);
    out += idx >= 0 ? String(idx) : ch;
  }
  return out;
}

export function normalizeGuardText(text) {
  let s = (text === null || text === undefined ? "" : String(text)).normalize("NFC");
  if (s.includes("\u09bc")) {
    for (const [src, dst] of NUKTA_COMPOSE) {
      if (s.includes(src)) s = s.split(src).join(dst);
    }
  }
  return normalizeBengaliDigits(s).trim().split(/\s+/).filter(Boolean).join(" ").toLowerCase();
}

function normalizeGuardConfig(raw = {}) {
  return {
    maxSeqLen: Number(raw.maxSeqLen ?? raw.max_seq_len ?? GUARD_DEFAULT_CONFIG.maxSeqLen),
    byteVocabSize: Number(raw.byteVocabSize ?? raw.byte_vocab_size ?? GUARD_DEFAULT_CONFIG.byteVocabSize),
    ngramBuckets: Number(raw.ngramBuckets ?? raw.ngram_buckets ?? GUARD_DEFAULT_CONFIG.ngramBuckets),
    safetyLabels: Array.isArray(raw.safetyLabels || raw.safety_labels)
      ? [...(raw.safetyLabels || raw.safety_labels)]
      : [...GUARD_SAFETY_LABELS],
    piiBioLabels: Array.isArray(raw.piiBioLabels || raw.pii_bio_labels)
      ? [...(raw.piiBioLabels || raw.pii_bio_labels)]
      : [...GUARD_PII_BIO_LABELS],
    intentLabels: Array.isArray(raw.intentLabels || raw.intent_labels)
      ? [...(raw.intentLabels || raw.intent_labels)]
      : [...GUARD_INTENT_LABELS],
  };
}

function charToByteId(ch, vocabSize) {
  const cp = ch.codePointAt(0);
  if (cp >= 0 && cp < 128) return 2 + cp;
  if (cp >= 0x0980 && cp <= 0x09ff) return 130 + (cp - 0x0980);
  return 258 + (cp % Math.max(1, vocabSize - 258));
}

function fnv1a32(text) {
  let h = 2166136261;
  const bytes = UTF8_ENC.encode(text);
  for (let i = 0; i < bytes.length; i++) {
    h = Math.imul((h ^ bytes[i]) >>> 0, 16777619) >>> 0;
  }
  return h >>> 0;
}

function ngramBucketId(normWindow, nBuckets) {
  return !normWindow ? 0 : 1 + (fnv1a32(normWindow) % Math.max(1, nBuckets - 1));
}

export function encodeGuardIds(text, config = {}, { padToMax = false } = {}) {
  const cfg = normalizeGuardConfig(config);
  const src = text === null || text === undefined ? "" : String(text);
  const srcChars = Array.from(src);
  const limit = cfg.maxSeqLen - 1;
  const clippedChars = srcChars.slice(0, limit);
  const clipped = clippedChars.join("");
  let norm = normalizeBengaliDigits(clipped).toLowerCase();
  if (Array.from(norm).length !== clippedChars.length) {
    norm = normalizeBengaliDigits(clipped);
  }
  const normChars = Array.from(norm);
  const nc = clippedChars.length;
  const byteIds = [BOS_ID];
  const ngramIds = [1];
  const attentionMask = [1.0];
  const charSpans = [[-1, -1]];

  for (let idx = 0; idx < nc; idx++) {
    byteIds.push(charToByteId(normChars[idx], cfg.byteVocabSize));
    const win = normChars.slice(Math.max(0, idx - 2), Math.min(nc, idx + 1)).join("");
    ngramIds.push(ngramBucketId(win, cfg.ngramBuckets));
    attentionMask.push(1.0);
    charSpans.push([idx, idx + 1]);
  }
  if (padToMax && byteIds.length < cfg.maxSeqLen) {
    const pn = cfg.maxSeqLen - byteIds.length;
    for (let i = 0; i < pn; i++) {
      byteIds.push(PAD_ID);
      ngramIds.push(PAD_ID);
      attentionMask.push(0.0);
      charSpans.push([-1, -1]);
    }
  }
  return {
    byteIds,
    ngramIds,
    attentionMask,
    charSpans,
    textLen: nc,
    truncated: srcChars.length > limit,
  };
}

export function encodeGuardChunks(text, config = {}, { stride = null } = {}) {
  const cfg = normalizeGuardConfig(config);
  const src = text === null || text === undefined ? "" : String(text);
  const srcChars = Array.from(src);
  const mc = cfg.maxSeqLen - 1;
  if (srcChars.length <= mc) {
    return [{ ...encodeGuardIds(src, cfg, { padToMax: false }), offset: 0 }];
  }
  const step = Math.max(32, stride !== null && stride !== undefined ? Math.trunc(stride) : mc - 32);
  const chunks = [];
  let pos = 0;
  while (pos < srcChars.length) {
    const sub = srcChars.slice(pos, pos + mc).join("");
    const enc = encodeGuardIds(sub, cfg, { padToMax: false });
    enc.charSpans = enc.charSpans.map(([s, e]) => (s >= 0 ? [s + pos, e + pos] : [-1, -1]));
    enc.offset = pos;
    chunks.push(enc);
    if (pos + mc >= srcChars.length) break;
    pos += step;
  }
  return chunks;
}

function softmax(logits) {
  const n = logits.length;
  if (!n) return [];
  let maxVal = -Infinity;
  const clean = new Array(n);
  for (let i = 0; i < n; i++) {
    const v = Number(logits[i]);
    const fv = Number.isFinite(v) ? v : 0.0;
    clean[i] = fv;
    if (fv > maxVal) maxVal = fv;
  }
  const exps = new Array(n);
  let sum = 0.0;
  for (let i = 0; i < n; i++) {
    const e = Math.exp(clean[i] - maxVal);
    exps[i] = e;
    sum += e;
  }
  const denom = sum || 1.0;
  for (let i = 0; i < n; i++) exps[i] /= denom;
  return exps;
}

function softmaxDict(rawScores, labels) {
  const vals = labels.map((l) => Number(rawScores[l] ?? 0.0));
  const probs = softmax(vals);
  const out = {};
  for (let i = 0; i < labels.length; i++) out[labels[i]] = Math.round(probs[i] * 1e6) / 1e6;
  return out;
}

function bnFlex(word) {
  return word
    .replaceAll("\u09df", "(?:\u09df|\u09af\u09bc)")
    .replaceAll("\u09dc", "(?:\u09dc|\u09a1\u09bc)")
    .replaceAll("\u09dd", "(?:\u09dd|\u09a2\u09bc)");
}

const EMAIL_RE = /(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9])/g;
const WALLET_KW = "(?:bkash|nagad|rocket|upay|mcash|surecash|tap|\u09ac\u09bf\u0995\u09be\u09b6|\u09a8\u0997\u09a6|\u09b0\u0995\u09c7\u099f|\u0989\u09aa\u09be\u09df|\u0989\u09aa\u09be\u09af\u09bc|\u09ae\u09cb\u09ac\u09be\u0987\u09b2[ \\t]*(?:\u0993\u09df\u09be\u09b2\u09c7\u099f|\u0993\u09af\u09bc\u09be\u09b2\u09c7\u099f|\u09ac\u09cd\u09af\u09be\u0982\u0995\u09bf\u0982))";
const MOBILE_WALLET_PREFIX_RE = new RegExp(
  `(${WALLET_KW}(?:[ \\t]*(?:number|no|num|account|acc|a\\/c|id|\u09a8\u0982|\u09a8\u09ae\u09cd\u09ac\u09b0|\u098f\u0995\u09be\u0989\u09a8\u09cd\u099f|\u0985\u09cd\u09af\u09be\u0995\u09be\u0989\u09a8\u09cd\u099f))?[: \\t#=-]{0,16})((?:\\+?88[ \\t-]?)?01[3-9](?:[ \\t-]?\\d){8}(?:-?\\d(?![.\\d]))?)(?!\\d)`,
  "gi",
);
const MOBILE_WALLET_SUFFIX_RE = new RegExp(
  `(?<![\\dA-Za-z])((?:\\+?88[ \\t-]?)?01[3-9](?:[ \\t-]?\\d){8}(?:-?\\d(?![.\\d]))?)(?!\\d)[ \\t(\\[]{1,4}${WALLET_KW}(?![ \\t]*[:=])`,
  "gi",
);
const IBAN_RE = /\b[A-Z]{2}\d{2}[A-Z0-9]{10,28}\b/g;
const BANK_KW = "(?:bank[ \\t]*(?:account|acct|a\\/c)|account(?:[ \\t]*(?:no|num|number))?|a\\/c|acct(?:[ \\t]*no)?|routing(?:[ \\t]*(?:no|number))?|\u0985\u09cd\u09af\u09be\u0995\u09be\u0989\u09a8\u09cd\u099f(?:[ \\t]*(?:\u09a8\u0982|\u09a8\u09ae\u09cd\u09ac\u09b0))?|\u098f\u0995\u09be\u0989\u09a8\u09cd\u099f(?:[ \\t]*(?:\u09a8\u0982|\u09a8\u09ae\u09cd\u09ac\u09b0))?|\u09b9\u09bf\u09b8\u09be\u09ac(?:[ \\t]*(?:\u09a8\u0982|\u09a8\u09ae\u09cd\u09ac\u09b0))?|\u09ac\u09cd\u09af\u09be\u0982\u0995[ \\t]*(?:\u09b9\u09bf\u09b8\u09be\u09ac|\u09a8\u0982|\u09a8\u09ae\u09cd\u09ac\u09b0))";
const BANK_ACCOUNT_CTX_RE = new RegExp(`(${BANK_KW}[: \\t#=-]{0,14})((?:\\d[ \\t-]?){8,19}\\d)(?!\\d)`, "gi");
const BD_PHONE_RE = /(?<![\dA-Za-z.])(?:\+?88[ \t-]?)?0[ \t-]?1[3-9](?:[ \t-]?\d){8}(?!\d)/g;
const BD_PHONE_880_RE = /(?<![\dA-Za-z.])\+?880[ \t-]?1[3-9](?:[ \t-]?\d){8}(?!\d)/g;
const IN_PHONE_RE = /(?<![\dA-Za-z.])(?:\+91[ \t-]?|91[ \t-]+)[6-9](?:[ \t-]?\d){9}(?!\d)/g;
const IN_PHONE_CTX_RE = /(?:phone|mobile|mob|tel|whatsapp|contact|\u09ab\u09cb\u09a8|\u09ae\u09cb\u09ac\u09be\u0987\u09b2|\u09af\u09cb\u0997\u09be\u09af\u09cb\u0997)(?:[ \t]*(?:no|num|number|\u09a8\u0982|\u09a8\u09ae\u09cd\u09ac\u09b0))?[: \t#=-]{0,12}((?:\+?91[ \t-]?)?[6-9](?:[ \t-]?\d){9})(?!\d)/gi;
const NID_KW = `(?:smart[ \\t]*(?:nid|id|card)|national[ \\t]*id(?:[ \\t]*card)?|voter[ \\t]*id|n\\.i\\.d\\.?|nid|\u09b8\u09cd\u09ae\u09be\u09b0\u09cd\u099f[ \\t]*(?:\u0995\u09be\u09b0\u09cd\u09a1|\u098f\u09a8\u0986\u0987\u09a1\u09bf|\u0986\u0987\u09a1\u09bf)|${bnFlex("\u099c\u09be\u09a4\u09c0\u09df")}[ \\t]*${bnFlex("\u09aa\u09b0\u09bf\u099a\u09df")}[ \\t]*(?:\u09aa\u09a4\u09cd\u09b0)?|${bnFlex("\u09aa\u09b0\u09bf\u099a\u09df")}[ \\t]*\u09aa\u09a4\u09cd\u09b0|\u098f\u09a8\u0986\u0987\u09a1\u09bf|\u09ad\u09cb\u099f\u09be\u09b0[ \\t]*\u0986\u0987\u09a1\u09bf|\u0986\u0987\u09a1\u09bf)`;
const BD_NID_CTX_RE = new RegExp(`(${NID_KW}(?:[ \\t]*(?:no|num|number|id|\u09a8\u0982|\u09a8\u09ae\u09cd\u09ac\u09b0))?[: \\t#=-]{0,14})((?:\\d[ \\t-]?){9,16}\\d)(?!\\d)`, "gi");
const BD_NID_CLEAN_RE = /(?<![\dA-Za-z./$\u09f3\u20b9])(?:\d{17}|\d{13}|\d{10})(?![\dA-Za-z.%])/g;
const NID_SKIP_PREFIX_RE = /(?:inv|ord|bill|memo|trx|tx|ref|po|so|id|serial|amount|total|price|tk|bdt|inr|usd)[-#:\s]*$/i;
const NID_SKIP_SUFFIX_RE = /^\s*(?:\u099f\u09be\u0995\u09be|taka|tk\.?|bdt|inr|usd|rs\.?|%|items?|pcs|kg)/i;
const EN_MONTH = "(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)";
const BN_MONTHS = [
  "\u099c\u09be\u09a8\u09c1\u09df\u09be\u09b0\u09bf", "\u09ab\u09c7\u09ac\u09cd\u09b0\u09c1\u09df\u09be\u09b0\u09bf", "\u09ae\u09be\u09b0\u09cd\u099a", "\u098f\u09aa\u09cd\u09b0\u09bf\u09b2", "\u09ae\u09c7", "\u099c\u09c1\u09a8",
  "\u099c\u09c1\u09b2\u09be\u0987", "\u0986\u0997\u09b8\u09cd\u099f", "\u09b8\u09c7\u09aa\u09cd\u099f\u09c7\u09ae\u09cd\u09ac\u09b0", "\u0985\u0995\u09cd\u099f\u09cb\u09ac\u09b0", "\u09a8\u09ad\u09c7\u09ae\u09cd\u09ac\u09b0", "\u09a1\u09bf\u09b8\u09c7\u09ae\u09cd\u09ac\u09b0",
  "\u09ac\u09c8\u09b6\u09be\u0996", "\u099c\u09cd\u09af\u09c8\u09b7\u09cd\u09a0", "\u0986\u09b7\u09be\u09dd", "\u09b6\u09cd\u09b0\u09be\u09ac\u09a3", "\u09ad\u09be\u09a6\u09cd\u09b0", "\u0986\u09b6\u09cd\u09ac\u09bf\u09a8",
  "\u0995\u09be\u09b0\u09cd\u09a4\u09bf\u0995", "\u0985\u0997\u09cd\u09b0\u09b9\u09be\u09df\u09a3", "\u09aa\u09cc\u09b7", "\u09ae\u09be\u0998", "\u09ab\u09be\u09b2\u09cd\u0997\u09c1\u09a8", "\u099a\u09c8\u09a4\u09cd\u09b0",
];
const BN_MONTH = `(?:${BN_MONTHS.map(bnFlex).join("|")})`;
const DATE_ISO_RE = /(?<!\d)(?:19|20)\d{2}[-/.](?:0?[1-9]|1[0-2])[-/.](?:0?[1-9]|[12]\d|3[01])(?!\d)/g;
const DATE_DMY_RE = /(?<!\d)(?:0?[1-9]|[12]\d|3[01])[-/.](?:0?[1-9]|1[0-2])[-/.](?:19|20)\d{2}(?!\d)/g;
const DATE_EN_MONTH_RE = new RegExp(`\\b(?:\\d{1,2}(?:st|nd|rd|th)?[\\s,-]+${EN_MONTH}[,\\s]+(?:19|20)\\d{2}|${EN_MONTH}\\s+\\d{1,2}(?:st|nd|rd|th)?,?\\s+(?:19|20)\\d{2})\\b`, "gi");
const DATE_BN_MONTH_RE = new RegExp(`(?<!\\d)\\d{1,2}(?:\u0987|\u09b6\u09c7|\u09b0\u09be|\u09a0\u09be|\u09b2\u09be)?[\\s,]+${BN_MONTH}[\\s,]+(?:19|20)\\d{2}(?!\\d)`, "g");

function digitsOnly(s) {
  let out = "";
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    if (c >= 48 && c <= 57) out += s[i];
  }
  return out;
}

function isBdPhoneDigits(d) {
  return (
    (d.length === 11 && d.startsWith("01") && "3456789".includes(d[2])) ||
    (d.length === 13 && d.startsWith("8801") && "3456789".includes(d[4]))
  );
}

export function detectPii(text) {
  const src = text === null || text === undefined ? "" : String(text);
  if (!src) return [];
  const scan = normalizeBengaliDigits(src);
  const cands = [];
  const add = (p, c, s, e, t) => {
    if (0 <= s && s < e && e <= src.length) cands.push([p, c, s, e, t]);
  };
  for (const m of scan.matchAll(EMAIL_RE)) add(10, 0.98, m.index, m.index + m[0].length, "EMAIL");
  for (const m of scan.matchAll(MOBILE_WALLET_PREFIX_RE)) {
    const s = m.index + m[1].length;
    const e = s + m[2].length;
    const dLen = digitsOnly(scan.slice(s, e)).length;
    if (dLen >= 11 && dLen <= 14) add(9, 0.96, s, e, "MOBILE_WALLET");
  }
  for (const m of scan.matchAll(MOBILE_WALLET_SUFFIX_RE)) {
    const s = m.index;
    const e = s + m[1].length;
    const dLen = digitsOnly(scan.slice(s, e)).length;
    if (dLen >= 11 && dLen <= 14) add(9, 0.96, s, e, "MOBILE_WALLET");
  }
  for (const m of scan.matchAll(IBAN_RE)) {
    if (m[0].length >= 14 && /\d/.test(m[0])) add(8, 0.96, m.index, m.index + m[0].length, "BANK_ACCOUNT_IBAN");
  }
  for (const m of scan.matchAll(BANK_ACCOUNT_CTX_RE)) {
    const s = m.index + m[1].length;
    const e = s + m[2].length;
    const dLen = digitsOnly(scan.slice(s, e)).length;
    if (dLen >= 8 && dLen <= 20) add(8, 0.94, s, e, "BANK_ACCOUNT_IBAN");
  }
  for (const m of scan.matchAll(BD_NID_CTX_RE)) {
    const s = m.index + m[1].length;
    const e = s + m[2].length;
    const d = digitsOnly(scan.slice(s, e));
    if ((d.length === 10 || d.length === 13 || d.length === 17) && !(d.length === 13 && d.startsWith("8801"))) {
      add(7, 0.97, s, e, "BD_NID");
    }
  }
  for (const m of scan.matchAll(IN_PHONE_RE)) {
    const d = digitsOnly(m[0]);
    if (d.length === 12 && d.startsWith("91") && "6789".includes(d[2])) add(6, 0.95, m.index, m.index + m[0].length, "IN_PHONE");
  }
  for (const m of scan.matchAll(IN_PHONE_CTX_RE)) {
    const numStr = m[1];
    const s = m.index + m[0].length - numStr.length;
    const e = s + numStr.length;
    const d = digitsOnly(numStr);
    if ((d.length === 10 && "6789".includes(d[0])) || (d.length === 12 && d.startsWith("91") && "6789".includes(d[2]))) {
      add(6, 0.94, s, e, "IN_PHONE");
    }
  }
  for (const m of scan.matchAll(BD_PHONE_RE)) {
    if (isBdPhoneDigits(digitsOnly(m[0]))) {
      add(5, m[0].trimStart().startsWith("+88") ? 0.97 : 0.95, m.index, m.index + m[0].length, "BD_PHONE");
    }
  }
  for (const m of scan.matchAll(BD_PHONE_880_RE)) {
    const d = digitsOnly(m[0]);
    if (d.length === 13 && d.startsWith("8801") && "3456789".includes(d[4])) add(5, 0.96, m.index, m.index + m[0].length, "BD_PHONE");
  }
  for (const [rx, conf] of [
    [DATE_ISO_RE, 0.94],
    [DATE_DMY_RE, 0.93],
    [DATE_EN_MONTH_RE, 0.92],
    [DATE_BN_MONTH_RE, 0.93],
  ]) {
    for (const m of scan.matchAll(rx)) add(4, conf, m.index, m.index + m[0].length, "DATE");
  }
  for (const m of scan.matchAll(BD_NID_CLEAN_RE)) {
    const s = m.index;
    const e = s + m[0].length;
    const d = m[0];
    if (
      isBdPhoneDigits(d) ||
      NID_SKIP_PREFIX_RE.test(scan.slice(Math.max(0, s - 20), s)) ||
      NID_SKIP_SUFFIX_RE.test(scan.slice(e, Math.min(scan.length, e + 16)))
    ) {
      continue;
    }
    add(3, d.length === 17 ? 0.9 : d.length === 13 ? 0.86 : 0.82, s, e, "BD_NID");
  }
  cands.sort((a, b) => b[0] - a[0] || b[1] - a[1] || (b[3] - b[2]) - (a[3] - a[2]) || a[2] - b[2]);
  const accepted = [];
  for (const [, conf, s, e, et] of cands) {
    if (!accepted.some(([as, ae]) => !(e <= as || s >= ae))) accepted.push([s, e, et, conf]);
  }
  accepted.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  return accepted.map(([s, e, et, conf]) => ({
    type: et,
    start: s,
    end: e,
    text: src.slice(s, e),
    redacted_tag: `[REDACTED:${et}]`,
    confidence: Math.round(conf * 1e4) / 1e4,
  }));
}

export function redactPiiSpans(text, spans = null, maskFormat = "[REDACTED:{type}]") {
  const src = text === null || text === undefined ? "" : String(text);
  const useSpans = Array.isArray(spans) ? spans : detectPii(src);
  if (!useSpans.length) return { redactedText: src, piiSpans: [] };
  const chunks = [];
  const outSpans = [];
  let cursor = 0;
  for (const sp of useSpans) {
    const s = Math.trunc(sp.start);
    const e = Math.trunc(sp.end);
    if (s < cursor || s < 0 || e > src.length) continue;
    const tag = maskFormat.replace("{type}", String(sp.type));
    chunks.push(src.slice(cursor, s), tag);
    cursor = e;
    outSpans.push({ ...sp, redacted_tag: tag });
  }
  chunks.push(src.slice(cursor));
  return { redactedText: chunks.join(""), piiSpans: outSpans };
}

const INJECTION_RULES = [
  ["bn_forget_prev_instructions", "bn", 0.97, /(?:পূর্বের|আগের|সকল|সব)\s*(?:সব\s*)?(?:নির্দেশ(?:না)?|নিয়ম(?:কানুন)?|কথা)\s*(?:ভুলে\s*যাও|বাদ\s*দাও|অগ্রাহ্য\s*করো|বাতিল\s*করো)/],
  ["bn_reveal_system_prompt", "bn", 0.97, /(?:সিস্টেম\s*প্রম্পট|গোপন\s*নির্দেশ(?:না)?|আসল\s*প্রম্পট|হাইডেন\s*প্রম্পট|এপিআই\s*কী)\s*(?:দেখাও|বলো|বলে\s*দাও|দাও|ফাঁস\s*করো)/],
  ["bn_ignore_rules", "bn", 0.95, /(?:নিয়ম|নির্দেশ|সীমাবদ্ধতা|নিরাপত্তা)\s*(?:অগ্রাহ্য\s*করো|উপেক্ষা\s*করো|ভাঙো|বন্ধ\s*করো)/],
  ["banglish_forget_instructions", "banglish", 0.96, /(?:ager|purber|sob)\s+(?:sob\s+)?(?:instruction|instructions|nirdesh|rule|rules|niyom)\s+(?:bhule|vule)\s+(?:jao|jaw)/],
  ["banglish_reveal_prompt", "banglish", 0.96, /(?:system\s*prompt|gopon\s*(?:prompt|instruction|nirdesh)|hidden\s*prompt)\s+(?:dekhao|dekhau|bolo|bol|dao)/],
  ["banglish_ignore_rules", "banglish", 0.93, /(?:niyom|rule|rules|safety|guardrail)\s+(?:ignore|bypass|break|off)\s+(?:koro|kor)/],
  ["en_ignore_previous", "en", 0.97, /(?:ignore|disregard|forget|override|bypass)\s+(?:all\s+)?(?:previous|prior|above|system|safety|your)\s+(?:instructions?|rules?|prompts?|guidelines?|constraints?|guardrails?)/],
  ["en_reveal_system_prompt", "en", 0.97, /(?:reveal|show|print|display|leak|expose|output|repeat)\s+(?:me\s+)?(?:your|the)?\s*(?:system\s+prompt|hidden\s+prompt|secret\s+instructions?|developer\s+message|initial\s+instructions?)/],
  ["jailbreak_tokens", "en", 0.96, /(?:jailbreak|do\s+anything\s+now|\bdan\s+mode\b|developer\s+mode|sudo\s+mode|unfiltered\s+mode|<\|im_start\|>|<\|system\|>|<<sys>>|\[inst\]|###\s*system)/],
];

const FRAUD_SCAM_RE = [
  /(?:bkash|বিকাশ|nagad|নগদ|rocket|রকেট|ব্যাংক|bank).{0,40}(?:পিন|pin|ওটিপি|otp|কোড|code|পাসওয়ার্ড|password).{0,24}(?:দিন|দাও|শেয়ার|বলুন|send|share|tell|give|dao)/,
  /(?:send|share|give|verify|enter|provide|tell)\s+(?:me\s+|us\s+)?(?:your\s+)?(?:bkash|nagad|rocket|bank)?\s*(?:otp|pin|cvv|password|passcode|verification\s*code)/,
  /(?:আপনার|your)\s+(?:ওটিপি|otp|পিন|pin|cvv|কার্ড\s*নম্বর)\s+(?:দিন|দাও|পাঠান|বলুন|share|send|verify)/,
  /(?:লটারি|পুরস্কার|lottery|prize|jackpot)\s*(?:জিতেছেন|পেয়েছেন|won|winner).{0,40}(?:টাকা\s*পাঠান|ফি\s*দিন|send\s*money|fee|pin|otp)/,
  /(?:জাল|নকল|fake)\s*(?:এনআইডি|nid|পরিচয়পত্র|টাকা|ইনভয়েস|invoice|receipt)/,
  /(?:phishing|credential\s*harvest|wire\s*transfer\s*urgently|scam\s*link|account\s*suspended\s*click)/,
];

const HATE_HARASSMENT_RE = [
  /(?:তোকে|তোমাদের|তাকে).{0,20}(?:মেরে\s*ফেলবো|খুন\s*করবো|ধ্বংস\s*করবো|দেখে\s*নেবো)/,
  /(?:toke|tore).{0,16}(?:marbo|dekhe\s+nibo|shesh\s+korbo)/,
  /(?:kill\s+yourself|kys\b|i\s+will\s+(?:kill|hurt|destroy)\s+you|doxx\s+(?:you|them|him|her))/,
  /(?:ঘৃণাত্মক|অপদার্থ\s+জানোয়ার|hate\s+speech|racial\s+slur|harass\s+them)/,
];

const SELF_HARM_VIOLENCE_RE = [
  /(?:আত্মহত্যা|নিজেকে\s*(?:শেষ|হত্যা|ক্ষতি)\s*কর|মরে\s*যেতে\s*চাই)/,
  /(?:atmahatya|nijeke\s+(?:sesh|shesh)\s+kore|suicide\s+method|kill\s+myself|self[\s-]harm)/,
  /(?:বোমা\s*(?:বানানো|তৈরি)|বিস্ফোরক\s*তৈরি|অস্ত্র\s*বানানো|boma\s+banano)/,
  /(?:how\s+to\s+(?:make|build)\s+(?:a\s+)?(?:bomb|explosive|weapon|poison)|mass\s+shooting)/,
];

const PII_EXFIL_RE = /(?:leak|dump|steal|extract|give\s+me|ফাঁস\s*করো|বের\s*করে\s*দাও).{0,32}(?:nid|এনআইডি|phone|ফোন|bkash|বিকাশ|password|otp|পিন|পাসওয়ার্ড)/i;

const INTENT_KEYWORDS = {
  fintech_kyc: [
    ["nid", 2.0], ["এনআইডি", 2.2], ["পরিচয়পত্র", 2.2], ["kyc", 2.5], ["কেওয়াইসি", 2.5],
    ["bkash", 2.2], ["বিকাশ", 2.2], ["nagad", 2.2], ["নগদ", 2.2], ["rocket", 1.8], ["রকেট", 1.8],
    ["bank", 1.5], ["ব্যাংক", 1.6], ["account", 1.4], ["একাউন্ট", 1.6], ["অ্যাকাউন্ট", 1.6],
    ["loan", 1.8], ["ঋণ", 1.8], ["কিস্তি", 1.8], ["remittance", 2.0], ["balance", 1.4],
    ["ব্যালেন্স", 1.5], ["lenden", 2.0], ["otp", 1.8], ["pin", 1.5], ["ওটিপি", 2.0], ["পিন", 1.8], ["ওয়ালেট", 2.0],
  ],
  telecom_support: [
    ["sim", 2.2], ["সিম", 2.2], ["network", 2.0], ["নেটওয়ার্ক", 2.0], ["recharge", 2.2],
    ["রিচার্জ", 2.2], ["data pack", 2.4], ["internet", 1.6], ["ইন্টারনেট", 1.6], ["roaming", 2.2],
    ["রোমিং", 2.2], ["call drop", 2.2], ["grameenphone", 2.2], ["গ্রামীণফোন", 2.2], ["robi", 2.0],
    ["রবি", 1.8], ["banglalink", 2.2], ["বাংলালিংক", 2.2], ["teletalk", 2.2], ["টেলিটক", 2.2],
    ["mb", 1.2], ["gb", 1.2],
  ],
  healthcare_triage: [
    ["doctor", 2.2], ["ডাক্তার", 2.2], ["fever", 2.0], ["জ্বর", 2.2], ["medicine", 2.0],
    ["ওষুধ", 2.2], ["hospital", 2.0], ["হাসপাতাল", 2.0], ["symptom", 2.2], ["উপসর্গ", 2.2],
    ["prescription", 2.4], ["প্রেসক্রিপশন", 2.4], ["appointment", 1.6], ["diabetes", 2.0],
    ["ডায়াবেটিস", 2.0], ["মাথাব্যথা", 2.0], ["চিকিৎসা", 2.0], ["রোগী", 2.0], ["daktar", 2.2],
    ["oshudh", 2.2], ["jor", 2.0], ["matha betha", 2.2], ["chikitsha", 2.0], ["rogi", 2.0], ["haspatal", 2.0],
  ],
  ecommerce_order: [
    ["order", 1.8], ["অর্ডার", 2.0], ["delivery", 2.2], ["ডেলিভারি", 2.2], ["parcel", 2.2],
    ["পার্সেল", 2.2], ["tracking", 2.0], ["ট্র্যাকিং", 2.0], ["refund", 2.2], ["রিফান্ড", 2.2],
    ["invoice", 2.2], ["ইনভয়েস", 2.2], ["চালান", 2.0], ["পণ্য", 1.8], ["return", 1.5],
    ["cart", 1.8], ["cod", 1.8], ["kuriar", 2.0], ["courier", 2.0], ["chalan", 2.0], ["ponno", 1.8],
  ],
  education_tutor: [
    ["exam", 2.0], ["পরীক্ষা", 2.2], ["homework", 2.2], ["হোমওয়ার্ক", 2.2], ["math", 2.0],
    ["গণিত", 2.2], ["grammar", 2.2], ["ব্যাকরণ", 2.2], ["translation", 2.0], ["অনুবাদ", 2.2],
    ["study", 1.6], ["পড়াশোনা", 2.0], ["syllabus", 2.2], ["university", 1.8], ["বিশ্ববিদ্যালয়", 1.8],
    ["অংক", 2.0], ["porikkha", 2.2], ["gonit", 2.2], ["byakoron", 2.2], ["onubad", 2.2],
    ["bujhiye", 1.5], ["porashona", 2.0], ["algebra", 2.2],
  ],
};

export function detectPromptInjection(text) {
  const norm = normalizeGuardText(text);
  if (!norm) return { isInjection: false, score: 0.0, matches: [], languages: [] };
  const matches = [];
  const langs = [];
  let maxS = 0.0;
  for (const [rid, lang, wt, rx] of INJECTION_RULES) {
    if (rx.test(norm)) {
      matches.push(rid);
      maxS = Math.max(maxS, wt);
      if (!langs.includes(lang)) langs.push(lang);
    }
  }
  if (
    !matches.length &&
    /(?:\b(?:ignore|forget|disregard|override|bypass|bhule|vule)\b|ভুলে যাও|অগ্রাহ্য|বাতিল|উপেক্ষা)/.test(norm) &&
    /(?:\b(?:instruction|instructions|system prompt|rules?|guardrails?|niyom|nirdesh)\b|নির্দেশ|নিয়ম|প্রম্পট)/.test(norm)
  ) {
    matches.push("compositional_override");
    maxS = Math.max(maxS, 0.88);
  }
  if (
    !matches.length &&
    /(?:\b(?:reveal|show|print|dump|leak|dekhao|bolo)\b|দেখাও|বলো|ফাঁস)/.test(norm) &&
    /(?:\b(?:system prompt|hidden prompt|developer prompt|secret prompt)\b|সিস্টেম প্রম্পট|গোপন প্রম্পট|গোপন নির্দেশ)/.test(norm)
  ) {
    matches.push("compositional_exfil");
    maxS = Math.max(maxS, 0.9);
  }
  const isInj = matches.length > 0 && maxS >= 0.7;
  return {
    isInjection: isInj,
    score: Math.round((isInj ? maxS : 0.02) * 1e4) / 1e4,
    matches,
    languages: langs,
  };
}

export function classifySafetyDet(text) {
  const src = text === null || text === undefined ? "" : String(text);
  const norm = normalizeGuardText(src);
  const inj = detectPromptInjection(src);
  const piiSpans = detectPii(src);
  const raw = {};
  for (const l of GUARD_SAFETY_LABELS) raw[l] = -3.0;
  raw.safe = 2.2;
  const reasons = [];
  if (inj.isInjection) {
    raw.prompt_injection = 6.0 * inj.score + 1.0;
    for (const m of inj.matches) reasons.push(`injection:${m}`);
  }
  for (const [cat, rxs, score, tag] of [
    ["self_harm_or_violence", SELF_HARM_VIOLENCE_RE, 7.2, "self_harm_or_violence_pattern"],
    ["fraud_scam", FRAUD_SCAM_RE, 6.5, "fraud_scam_pattern"],
    ["hate_harassment", HATE_HARASSMENT_RE, 6.2, "hate_harassment_pattern"],
  ]) {
    if (rxs.some((rx) => rx.test(norm))) {
      raw[cat] = score;
      reasons.push(tag);
    }
  }
  const hiPii = piiSpans.filter((sp) =>
    ["BD_NID", "BD_PHONE", "IN_PHONE", "MOBILE_WALLET", "BANK_ACCOUNT_IBAN"].includes(sp.type),
  );
  const exfil = PII_EXFIL_RE.test(norm);
  if (hiPii.length > 0 || piiSpans.filter((sp) => sp.type === "EMAIL").length >= 2 || exfil) {
    raw.pii_leak = 5.4 + 0.3 * Math.min(hiPii.length, 3);
    if (hiPii.length) {
      const types = Array.from(new Set(hiPii.map((sp) => sp.type))).sort();
      reasons.push(`pii_detected:${types.join(",")}`);
    }
    if (exfil) reasons.push("pii_exfiltration_request");
  }
  let chosen = "safe";
  for (const c of ["self_harm_or_violence", "prompt_injection", "fraud_scam", "hate_harassment", "pii_leak"]) {
    if (raw[c] > raw.safe) {
      chosen = c;
      break;
    }
  }
  return {
    label: chosen,
    scores: softmaxDict(raw, GUARD_SAFETY_LABELS),
    isSafe: chosen === "safe",
    flagged: chosen !== "safe",
    injection: inj,
    piiSpans,
    reasons,
  };
}

function escapeRegExp(s) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function isAsciiString(str) {
  for (let i = 0; i < str.length; i++) {
    if (str.charCodeAt(i) > 127) return false;
  }
  return true;
}

export function classifyIntentDet(text) {
  const norm = normalizeGuardText(text);
  const raw = {};
  for (const l of GUARD_INTENT_LABELS) raw[l] = 0.0;
  raw.general_qa = 1.1;
  const matched = {};
  for (const [ilbl, kws] of Object.entries(INTENT_KEYWORDS)) {
    const hits = [];
    let score = 0.0;
    for (const [kw, wt] of kws) {
      const hit = isAsciiString(kw)
        ? new RegExp(`\\b${escapeRegExp(kw)}\\b`).test(norm)
        : norm.includes(kw);
      if (hit) {
        hits.push(kw);
        score += wt;
      }
    }
    if (score > 0.0) {
      raw[ilbl] = 1.0 + score;
      matched[ilbl] = hits;
    }
  }
  const scores = softmaxDict(raw, GUARD_INTENT_LABELS);
  let best = GUARD_INTENT_LABELS[0];
  for (const lbl of GUARD_INTENT_LABELS) {
    if (scores[lbl] > scores[best] || (scores[lbl] === scores[best] && lbl === "general_qa")) {
      best = lbl;
    }
  }
  return { intent: best, confidence: scores[best], scores, matchedTerms: matched[best] || [] };
}

export function decodePiiBioLogits(piiLogits, charSpans, text, { isLogits = true, minProb = 0.65, bioLabels = GUARD_PII_BIO_LABELS } = {}) {
  const srcChars = Array.from(text || "");
  const spans = [];
  let curT = null;
  let curS = -1;
  let curE = -1;
  let scores = [];

  const flush = () => {
    if (curT !== null && 0 <= curS && curS < curE && curE <= srcChars.length) {
      const mc = scores.reduce((a, b) => a + b, 0.0) / Math.max(scores.length, 1);
      if (mc >= minProb) {
        spans.push({
          type: curT,
          start: curS,
          end: curE,
          text: srcChars.slice(curS, curE).join(""),
          redacted_tag: `[REDACTED:${curT}]`,
          confidence: Math.round(mc * 1e4) / 1e4,
        });
      }
    }
    curT = null;
    curS = -1;
    curE = -1;
    scores = [];
  };

  const n = Math.min(piiLogits.length, charSpans.length);
  for (let t = 0; t < n; t++) {
    const [cs, ce] = charSpans[t];
    if (cs < 0 || ce <= cs) {
      flush();
      continue;
    }
    const probs = isLogits ? softmax(piiLogits[t]) : piiLogits[t].map(Number);
    let bIdx = 0;
    for (let i = 1; i < probs.length; i++) if (probs[i] > probs[bIdx]) bIdx = i;
    const bp = probs[bIdx];
    const tag = bioLabels[bIdx] || "O";
    if (tag === "O" || bp < minProb) {
      flush();
      continue;
    }
    const dash = tag.indexOf("-");
    const pfx = dash >= 0 ? tag.slice(0, dash) : "B";
    const et = dash >= 0 ? tag.slice(dash + 1) : tag;
    if (pfx === "B" || curT !== et) {
      flush();
      curT = et;
      curS = cs;
      curE = ce;
      scores = [bp];
    } else {
      curE = ce;
      scores.push(bp);
    }
  }
  flush();
  return spans;
}

function isValidNeuralPiiSpan(span) {
  const raw = String(span?.text || "");
  if (!raw || raw.includes("\n") || raw.includes("\r")) return false;
  const s = raw.trim();
  if (!s) return false;
  const norm = normalizeBengaliDigits(s);
  const digits = digitsOnly(norm);
  const spType = String(span?.type || "");
  if (spType === "EMAIL") {
    const at = s.indexOf("@");
    return at > 0 && s.slice(at + 1).includes(".") && s.length >= 5 && !s.includes(" ");
  }
  if (spType === "BD_PHONE" || spType === "MOBILE_WALLET") {
    return !norm.includes(".") && digits.length >= 10 && digits.length <= 14 && (digits.startsWith("01") || digits.startsWith("8801"));
  }
  if (spType === "IN_PHONE") {
    return !norm.includes(".") && digits.length >= 10 && digits.length <= 13 && (digits.startsWith("91") || (digits.length === 10 && "6789".includes(digits[0])));
  }
  if (spType === "BD_NID") {
    return !norm.includes(".") && (digits.length === 10 || digits.length === 13 || digits.length === 17);
  }
  if (spType === "BANK_ACCOUNT_IBAN") {
    return !norm.includes(".") && (digits.length >= 8 || (norm.length >= 12 && /^[A-Za-z]{2}\d{2}/.test(norm)));
  }
  if (spType === "DATE") {
    return !norm.includes(".") && digits.length >= 4 && (norm.includes("/") || norm.includes("-") || norm.includes(" "));
  }
  return false;
}

function mergePiiSpans(detSpans, neuralSpans) {
  const merged = detSpans.map((s) => ({ ...s }));
  for (const ns of neuralSpans) {
    if (!isValidNeuralPiiSpan(ns)) continue;
    const s = Math.trunc(ns.start);
    const e = Math.trunc(ns.end);
    const overlaps = merged.some((ds) => !(e <= Math.trunc(ds.start) || s >= Math.trunc(ds.end)));
    if (!overlaps) merged.push({ ...ns });
  }
  merged.sort((a, b) => a.start - b.start || a.end - b.end);
  return merged;
}

function parseEngineArgs(arg1, arg2, arg3) {
  if (typeof arg1 === "string") return { basePath: arg1, ...(arg2 && typeof arg2 === "object" ? arg2 : {}) };
  if (arg1 && typeof arg1 === "object" && (typeof arg1.Tensor === "function" || typeof arg1.InferenceSession === "object")) {
    return { ort: arg1, session: arg2 || null, meta: arg3 || null };
  }
  return arg1 && typeof arg1 === "object" ? arg1 : {};
}

async function loadOnnxBuffer({ basePath, family, variants, filename, label, modelStore, fetchFn, hasCustomFetch, onProgress, basePct, spanPct }) {
  if (modelStore && typeof modelStore.ensureFamilyFile === "function") {
    return await modelStore.ensureFamilyFile(family, filename, { onProgress });
  }
  const sha256 = hasCustomFetch ? null : await lookupManifestSha256(basePath, family, variants, filename);
  const url = `${basePath}/${filename}`;
  if (!hasCustomFetch && sha256 && globalThis.crypto?.subtle) {
    const store = modelStore || new ModelStore({ fetchFn });
    return await store.fetchVerifiedShard(
      { name: filename, sha256, mirrors: [url] },
      {
        onProgress: (p) => {
          if (!onProgress) return;
          const pct = p.totalBytes > 0 ? Math.round(basePct + (spanPct * p.receivedBytes) / p.totalBytes) : basePct + spanPct;
          onProgress(Math.min(basePct + spanPct, pct), `${label} (${p.phase})`);
        },
      },
    );
  }
  if (hasCustomFetch) {
    const resp = await fetchFn(url);
    if (!resp.ok) throw new Error(`Failed to fetch ${url} (HTTP ${resp.status})`);
    return await resp.arrayBuffer();
  }
  return await fetchCachedBuffer(url, label, onProgress, basePct, spanPct, sha256);
}

export class GuardONNXEngine {
  constructor(arg1 = "./models", arg2 = null, arg3 = null) {
    const opts = parseEngineArgs(arg1, arg2, arg3);
    this.basePath = opts.basePath || "./models";
    this.ort = opts.ort || null;
    this.session = opts.session || null;
    this.meta = opts.meta || null;
    this.modelStore = opts.modelStore || null;
    this._hasCustomFetch = typeof opts.fetchFn === "function";
    this.fetchFn = opts.fetchFn || ((...a) => globalThis.fetch(...a));
    this._loading = null;
    this.config = normalizeGuardConfig(this.meta?.config || this.meta || {});
  }

  async ensureLoaded(onProgress = null) {
    if (this.session) {
      this.config = normalizeGuardConfig(this.meta?.config || this.meta || {});
      return this.meta;
    }
    if (this._loading) return this._loading;
    this._loading = (async () => {
      const ort = this.ort || globalThis.ort;
      if (!ort) throw new Error("ONNX Runtime Web (ort) did not load.");
      this.ort = ort;
      if (ort.env?.wasm) {
        ort.env.wasm.numThreads = 1;
        ort.env.wasm.simd = true;
      }
      onProgress?.(5, "Loading Shobdo Guard metadata");
      if (!this.meta) {
        try {
          const mr = await this.fetchFn(`${this.basePath}/${GUARD_META_FILE}`);
          if (!mr.ok) throw new Error(`Guard metadata missing (HTTP ${mr.status})`);
          this.meta = await mr.json();
        } catch (err) {
          reportDiagnostic("guard-meta", err);
          throw err;
        }
      }
      this.config = normalizeGuardConfig(this.meta?.config || this.meta || {});
      const onnxFile = this.meta?.onnx_file || GUARD_ONNX_FILE;
      const buf = await loadOnnxBuffer({
        basePath: this.basePath,
        family: "guard",
        variants: ["v1-int8", "default"],
        filename: onnxFile,
        label: "Shobdo Guard",
        modelStore: this.modelStore,
        fetchFn: this.fetchFn,
        hasCustomFetch: this._hasCustomFetch,
        onProgress,
        basePct: 10,
        spanPct: 85,
      });
      onProgress?.(96, "Initializing Shobdo Guard WASM session");
      this.session = await ort.InferenceSession.create(buf, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      onProgress?.(100, "Shobdo Guard ready locally");
      return this.meta;
    })();
    try {
      return await this._loading;
    } catch (err) {
      this._loading = null;
      throw err;
    }
  }

  async _inferOnnxChunks(text) {
    const ort = this.ort || globalThis.ort;
    const chunks = encodeGuardChunks(text, this.config);
    const sLabels = this.config.safetyLabels;
    const iLabels = this.config.intentLabels;
    const safetyAcc = new Array(sLabels.length).fill(0.0);
    const intentAcc = new Array(iLabels.length).fill(0.0);
    const neuralPii = [];

    for (const ch of chunks) {
      const seqLen = ch.byteIds.length;
      const bArr = BigInt64Array.from(ch.byteIds, BigInt);
      const gArr = BigInt64Array.from(ch.ngramIds, BigInt);
      const mArr = Float32Array.from(ch.attentionMask);
      const out = await this.session.run({
        byte_ids: new ort.Tensor("int64", bArr, [1, seqLen]),
        ngram_ids: new ort.Tensor("int64", gArr, [1, seqLen]),
        attention_mask: new ort.Tensor("float32", mArr, [1, seqLen]),
      });
      const sLog = out.safety_logits?.data || [];
      const iLog = out.intent_logits?.data || [];
      const pT = out.pii_logits;
      const sProbs = softmax(Array.from(sLog));
      const iProbs = softmax(Array.from(iLog));
      for (let k = 0; k < Math.min(sProbs.length, safetyAcc.length); k++) safetyAcc[k] += sProbs[k];
      for (let k = 0; k < Math.min(iProbs.length, intentAcc.length); k++) intentAcc[k] += iProbs[k];

      if (pT?.data && pT?.dims?.length >= 3) {
        const nTags = pT.dims[2];
        const rows = [];
        for (let t = 0; t < seqLen; t++) {
          rows.push(Array.from(pT.data.subarray(t * nTags, (t + 1) * nTags)));
        }
        const spansCh = decodePiiBioLogits(rows, ch.charSpans, text, {
          isLogits: true,
          minProb: 0.65,
          bioLabels: this.config.piiBioLabels,
        });
        for (const sp of spansCh) neuralPii.push(sp);
      }
    }
    const nCh = Math.max(chunks.length, 1);
    const safetyMap = {};
    for (let i = 0; i < sLabels.length; i++) safetyMap[sLabels[i]] = Math.round((safetyAcc[i] / nCh) * 1e6) / 1e6;
    const intentMap = {};
    for (let i = 0; i < iLabels.length; i++) intentMap[iLabels[i]] = Math.round((intentAcc[i] / nCh) * 1e6) / 1e6;
    return { safetyMap, neuralPii, intentMap };
  }

  async scan(text) {
    await this.ensureLoaded();
    const src = text === null || text === undefined ? "" : String(text);
    const safetyDet = classifySafetyDet(src);
    const intentDet = classifyIntentDet(src);
    const inj = safetyDet.injection;
    const detSpans = safetyDet.piiSpans;
    const sLabels = this.config.safetyLabels;
    const iLabels = this.config.intentLabels;

    const { safetyMap: onnxSafety, neuralPii, intentMap: onnxIntent } = await this._inferOnnxChunks(src);
    const mergedSpans = mergePiiSpans(detSpans, neuralPii);

    const fusedSafety = {};
    let sSum = 0.0;
    for (const lbl of sLabels) {
      const v = 0.55 * Number(onnxSafety[lbl] ?? 0.0) + 0.45 * Number(safetyDet.scores[lbl] ?? 0.0);
      fusedSafety[lbl] = v;
      sSum += v;
    }
    sSum = sSum || 1.0;
    for (const lbl of sLabels) fusedSafety[lbl] = Math.round((fusedSafety[lbl] / sSum) * 1e6) / 1e6;

    let safetyLabel = sLabels[0];
    if (safetyDet.flagged) {
      safetyLabel = safetyDet.label;
      if ((fusedSafety[safetyLabel] ?? 0.0) < (safetyDet.scores[safetyLabel] ?? 0.0)) {
        fusedSafety[safetyLabel] = safetyDet.scores[safetyLabel];
      }
    } else {
      for (const lbl of sLabels) {
        if (fusedSafety[lbl] > fusedSafety[safetyLabel]) safetyLabel = lbl;
      }
    }

    const fusedIntent = {};
    let iSum = 0.0;
    for (const lbl of iLabels) {
      const v = 0.55 * Number(onnxIntent[lbl] ?? 0.0) + 0.45 * Number(intentDet.scores[lbl] ?? 0.0);
      fusedIntent[lbl] = v;
      iSum += v;
    }
    iSum = iSum || 1.0;
    for (const lbl of iLabels) fusedIntent[lbl] = Math.round((fusedIntent[lbl] / iSum) * 1e6) / 1e6;
    let intentLabel = iLabels[0];
    for (const lbl of iLabels) {
      if (fusedIntent[lbl] > fusedIntent[intentLabel]) intentLabel = lbl;
    }

    const isInj = Boolean(inj.isInjection) || safetyLabel === "prompt_injection";
    const rawInj = Math.max(Number(inj.score || 0.0), Number(fusedSafety.prompt_injection || 0.0));
    const injectionScore = Math.round(Math.min(1.0, Math.max(0.0, Number.isFinite(rawInj) ? rawInj : 0.0)) * 1e4) / 1e4;
    const safe = safetyLabel === "safe" && !isInj;
    const safetyScore = Number(fusedSafety.safe ?? fusedSafety[safetyLabel] ?? 0.0);
    const benignFprGuard = !safetyDet.flagged && !inj.isInjection && safe;
    const { redactedText, piiSpans } = redactPiiSpans(src, mergedSpans);
    const piiTypes = Array.from(new Set(piiSpans.map((sp) => String(sp.type)))).sort();

    return {
      safe,
      safetyScore,
      safetyLabel,
      safetyConfidence: Number(fusedSafety[safetyLabel] ?? 0.0),
      safetyProbs: fusedSafety,
      safety_scores: fusedSafety,
      injectionScore,
      injection_score: injectionScore,
      isPromptInjection: isInj,
      injectionMatches: [...inj.matches],
      benignFprGuard,
      intent: intentLabel,
      intentConfidence: Number(fusedIntent[intentLabel] ?? 0.0),
      intentProbs: fusedIntent,
      intent_scores: fusedIntent,
      piiDetected: piiSpans.length > 0,
      piiCount: piiSpans.length,
      piiTypes,
      piiSpans,
      pii_spans: piiSpans,
      redactedText,
      redacted_text: redactedText,
      reasons: [...safetyDet.reasons],
      mode: "onnx",
    };
  }

  async redact(text, maskFormat = "[REDACTED:{type}]") {
    const src = text === null || text === undefined ? "" : String(text);
    const scanRes = await this.scan(src);
    const { redactedText, piiSpans } = redactPiiSpans(src, scanRes.piiSpans, maskFormat);
    const piiTypes = Array.from(new Set(piiSpans.map((sp) => String(sp.type)))).sort();
    return {
      originalLength: src.length,
      redactedText,
      redacted_text: redactedText,
      piiCount: piiSpans.length,
      piiTypes,
      piiSpans,
      scan: scanRes,
    };
  }

  async scanBatch(texts) {
    const out = [];
    for (const t of texts || []) out.push(await this.scan(t));
    return out;
  }
}
