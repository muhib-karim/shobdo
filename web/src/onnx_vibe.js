/**
 * Browser/Worker/Node ONNX Runtime runner for Shobdo Vibe v1.0.
 * Implements bit-exact UTF-8 + FNV-1a 3-byte n-gram encoder parity with shobdo_vibe.config.
 * Worker-safe (no window/document), CSP-clean. License: Apache-2.0
 */

import { ModelStore } from "./model_store.js";
import { fetchCachedBuffer, lookupManifestSha256, reportDiagnostic } from "./shared.js";

export const VIBE_ONNX_FILE = "shobdo-vibe-v1-int8.onnx";
export const VIBE_META_FILE = "shobdo-vibe-meta.json";

export const VIBE_SENTIMENT_LABELS = Object.freeze(["negative", "neutral", "positive"]);
export const VIBE_EMOTION_LABELS = Object.freeze([
  "neutral",
  "joy",
  "anger",
  "sadness",
  "fear",
  "surprise",
  "disgust",
]);
export const VIBE_REGISTER_LABELS = Object.freeze([
  "cholit",
  "sadhu",
  "banglish",
  "regional_dialect",
]);
export const VIBE_URGENCY_LABELS = Object.freeze(["low", "medium", "high"]);

export const VIBE_DEFAULT_CONFIG = Object.freeze({
  maxLen: 192,
  byteVocab: 260,
  ngramBuckets: 8192,
  ngramDim: 32,
  dModel: 192,
  nHeads: 4,
  numLayers: 4,
  dFf: 512,
  dropout: 0.1,
  sentimentLabels: VIBE_SENTIMENT_LABELS,
  emotionLabels: VIBE_EMOTION_LABELS,
  registerLabels: VIBE_REGISTER_LABELS,
});

const PAD_ID = 0;
const CLS_ID = 1;
const SEP_ID = 2;
const UTF8_ENC = new TextEncoder();

function normalizeVibeConfig(raw = {}) {
  return {
    maxLen: Number(raw.maxLen ?? raw.max_len ?? VIBE_DEFAULT_CONFIG.maxLen),
    byteVocab: Number(raw.byteVocab ?? raw.byte_vocab ?? VIBE_DEFAULT_CONFIG.byteVocab),
    ngramBuckets: Number(raw.ngramBuckets ?? raw.ngram_buckets ?? VIBE_DEFAULT_CONFIG.ngramBuckets),
    dModel: Number(raw.dModel ?? raw.d_model ?? VIBE_DEFAULT_CONFIG.dModel),
    sentimentLabels: Array.isArray(raw.sentimentLabels || raw.sentiment_labels)
      ? [...(raw.sentimentLabels || raw.sentiment_labels)]
      : [...VIBE_SENTIMENT_LABELS],
    emotionLabels: Array.isArray(raw.emotionLabels || raw.emotion_labels)
      ? [...(raw.emotionLabels || raw.emotion_labels)]
      : [...VIBE_EMOTION_LABELS],
    registerLabels: Array.isArray(raw.registerLabels || raw.register_labels)
      ? [...(raw.registerLabels || raw.register_labels)]
      : [...VIBE_REGISTER_LABELS],
  };
}

export function fnv1a32Window(b0, b1, b2) {
  let h = 2166136261;
  const w = [b0 >>> 0, b1 >>> 0, b2 >>> 0];
  for (let i = 0; i < 3; i++) {
    h = Math.imul((h ^ w[i]) >>> 0, 16777619) >>> 0;
  }
  return h >>> 0;
}

export function encodeVibeText(text, config = {}) {
  const cfg = normalizeVibeConfig(config);
  const norm = (text === null || text === undefined ? "" : String(text)).normalize("NFC").trim();
  const rawBytes = UTF8_ENC.encode(norm).slice(0, cfg.maxLen - 2);
  const bIds = [CLS_ID];
  for (let i = 0; i < rawBytes.length; i++) {
    bIds.push(rawBytes[i] + 4);
  }
  bIds.push(SEP_ID);

  const nTok = bIds.length;
  const modBuckets = cfg.ngramBuckets - 1;
  const ngIds = new Array(cfg.maxLen);
  const byteIds = new Array(cfg.maxLen);
  const attentionMask = new Array(cfg.maxLen);

  for (let idx = 0; idx < cfg.maxLen; idx++) {
    if (idx < nTok) {
      const b0 = idx > 0 ? bIds[idx - 1] : 0;
      const b1 = bIds[idx];
      const b2 = idx + 1 < nTok ? bIds[idx + 1] : 0;
      byteIds[idx] = b1;
      ngIds[idx] = 1 + (fnv1a32Window(b0, b1, b2) % modBuckets);
      attentionMask[idx] = 1;
    } else {
      byteIds[idx] = PAD_ID;
      ngIds[idx] = PAD_ID;
      attentionMask[idx] = 0;
    }
  }

  return {
    byteIds,
    ngramIds: ngIds,
    attentionMask,
    byte_ids: byteIds,
    ngram_ids: ngIds,
    attention_mask: attentionMask,
  };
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

function sigmoid(x) {
  const v = Number(x);
  if (!Number.isFinite(v)) return 0.5;
  const c = Math.max(-60.0, Math.min(60.0, v));
  if (c >= 0.0) return 1.0 / (1.0 + Math.exp(-c));
  const ex = Math.exp(c);
  return ex / (1.0 + ex);
}

function urgencyToLabel(score) {
  const s = Number.isFinite(Number(score)) ? Number(score) : 0.0;
  if (s >= 0.65) return "high";
  if (s >= 0.35) return "medium";
  return "low";
}

function probsMap(probs, labels) {
  const out = {};
  let best = labels[0];
  let bestVal = -Infinity;
  for (let i = 0; i < labels.length; i++) {
    const val = Math.round((probs[i] ?? 0.0) * 1e6) / 1e6;
    out[labels[i]] = val;
    if (val > bestVal) {
      bestVal = val;
      best = labels[i];
    }
  }
  return { label: best, probs: out };
}

const NEGATION_TOKENS = new Set([
  "\u09a8\u09be", "\u09a8\u09be\u0987", "\u09a8\u09c7\u0987", "\u09a8\u09df", "\u09a8\u09af\u09bc",
  "na", "nai", "nei", "noy", "not", "no", "never", "dont", "don't", "didnt", "didn't", "isnt", "isn't",
]);

const POS_CUES = [
  ["\u0985\u09b8\u09be\u09a7\u09be\u09b0\u09a3", 1.8],
  ["\u09a6\u09be\u09b0\u09c1\u09a3", 1.6],
  ["\u099a\u09ae\u09ce\u0995\u09be\u09b0", 1.7],
  ["\u09ad\u09be\u09b2\u09cb", 1.3],
  ["\u09ad\u09be\u09b2", 1.2],
  ["\u09b8\u09c1\u09a8\u09cd\u09a6\u09b0", 1.4],
  ["\u0996\u09c1\u09b6\u09bf", 1.5],
  ["\u0986\u09a8\u09a8\u09cd\u09a6", 1.5],
  ["\u09a7\u09a8\u09cd\u09af\u09ac\u09be\u09a6", 1.4],
  ["\u09ad\u09be\u09b2\u09cb\u09ac\u09be\u09b8\u09bf", 1.7],
  ["\u09ad\u09be\u09b2\u09be", 1.2],
  ["bhalo", 1.3], ["valo", 1.3], ["sundor", 1.4], ["darun", 1.6], ["osadharon", 1.8],
  ["khushi", 1.5], ["dhonnobad", 1.4], ["bhalobashi", 1.7], ["valobashi", 1.7],
  ["good", 1.2], ["great", 1.5], ["awesome", 1.6], ["excellent", 1.7], ["love", 1.6],
  ["happy", 1.5], ["nice", 1.2], ["best", 1.5], ["wonderful", 1.6], ["amazing", 1.6], ["thanks", 1.3],
];

const NEG_CUES = [
  ["\u0996\u09be\u09b0\u09be\u09aa", 1.6],
  ["\u09ac\u09be\u099c\u09c7", 1.6],
  ["\u09ad\u09df\u09be\u09a8\u0995", 1.8],
  ["\u09ac\u09bf\u09b0\u0995\u09cd\u09a4", 1.5],
  ["\u09b0\u09be\u0997", 1.4],
  ["\u09a6\u09c1\u0983\u0996", 1.5],
  ["\u0995\u09b7\u09cd\u099f", 1.5],
  ["\u09b9\u09a4\u09be\u09b6", 1.6],
  ["\u09ac\u09bf\u09aa\u09a6", 1.6],
  ["\u0998\u09c3\u09a3\u09be", 1.8],
  ["\u099c\u0998\u09a8\u09cd\u09af", 1.9],
  ["\u09ad\u09df", 1.4], ["\u09ad\u09af\u09bc", 1.4], ["\u09a6\u09c1\u09b0\u09cd\u09a8\u09c0\u09a4\u09bf", 1.6],
  ["\u0986\u0997\u09c1\u09a8", 1.4], ["\u0986\u09a4\u0999\u09cd\u0995", 1.5], ["\u09a6\u09c1\u09b0\u09cd\u0998\u099f\u09a8\u09be", 1.6], ["\u0985\u09cd\u09af\u09be\u09ae\u09cd\u09ac\u09c1\u09b2\u09c7\u09a8\u09cd\u09b8", 1.1],
  ["kharap", 1.6], ["baje", 1.6], ["kosto", 1.5], ["dukkho", 1.5], ["rag", 1.4],
  ["birokto", 1.5], ["hotash", 1.6], ["noshto", 1.5], ["ghrina", 1.8],
  ["bad", 1.4], ["terrible", 1.8], ["awful", 1.8], ["horrible", 1.8], ["worst", 1.7],
  ["hate", 1.7], ["angry", 1.5], ["sad", 1.5], ["disgusting", 1.8], ["broken", 1.4], ["fail", 1.5],
];

const EMOTION_CUES = {
  joy: [
    ["\u0996\u09c1\u09b6\u09bf", 2.0], ["\u0986\u09a8\u09a8\u09cd\u09a6", 2.0], ["\u09a6\u09be\u09b0\u09c1\u09a3", 1.5],
    ["khushi", 2.0], ["anondo", 2.0], ["happy", 1.9], ["joy", 2.0], ["excited", 1.7], ["congrats", 1.6],
  ],
  anger: [
    ["\u09b0\u09be\u0997", 2.1], ["\u0995\u09cd\u09b7\u09cb\u09ad", 2.0], ["\u09ac\u09bf\u09b0\u0995\u09cd\u09a4", 1.7],
    ["rag", 2.0], ["furious", 2.1], ["angry", 2.1], ["rage", 2.0], ["birokto", 1.6],
  ],
  sadness: [
    ["\u09a6\u09c1\u0983\u0996", 2.1], ["\u0995\u09b7\u09cd\u099f", 2.0], ["\u0995\u09be\u09a8\u09cd\u09a8\u09be", 2.0], ["\u09ad\u09be\u09b2\u09be \u09a8\u09be", 1.9],
    ["dukkho", 2.0], ["kosto", 2.0], ["sad", 2.0], ["cry", 1.9], ["depressed", 2.0],
  ],
  fear: [
    ["\u09ad\u09df", 2.1], ["\u09ad\u09af\u09bc", 2.1], ["\u0986\u09a4\u0999\u09cd\u0995", 2.2], ["\u09ac\u09bf\u09aa\u09a6", 1.8],
    ["bhoy", 2.0], ["afraid", 2.0], ["scared", 2.0], ["fear", 2.0], ["panic", 2.0],
  ],
  surprise: [
    ["\u0985\u09ac\u09be\u0995", 2.2], ["\u0986\u09b6\u09cd\u099a\u09b0\u09cd\u09af", 2.1], ["\u09b9\u09a0\u09be\u09ce", 1.5],
    ["obak", 2.1], ["wow", 2.0], ["omg", 2.0], ["surprised", 2.1], ["shocked", 2.0],
  ],
  disgust: [
    ["\u0998\u09c3\u09a3\u09be", 2.2], ["\u099c\u0998\u09a8\u09cd\u09af", 2.2], ["\u09a8\u09cb\u0982\u09b0\u09be", 2.0],
    ["ghrina", 2.1], ["nongra", 2.0], ["disgusting", 2.2], ["gross", 2.0],
  ],
};

const SADHU_SUFFIX_RE = /(?:\u0987\u09df\u09be\u099b\u09bf|\u0987\u09df\u09be\u099b\u09c7|\u0987\u09df\u09be\u099b\u09c7\u09a8|\u0987\u09a4\u09c7\u099b\u09bf|\u0987\u09a4\u09c7\u099b\u09c7|\u0987\u09a4\u09c7\u099b\u09c7\u09a8|\u0987\u09df\u09be|\u0987\u09a4\u09c7|\u0987\u09b2\u09be\u09ae|\u0987\u09b2\u09c7\u09a8|\u0987\u09ac\u09c7\u09a8|\u0987\u09b2)/g;
const SADHU_WORDS = new Set([
  "\u09a4\u09be\u09b9\u09be", "\u09a4\u09be\u09b9\u09be\u09b0", "\u09af\u09be\u09b9\u09be", "\u0987\u09b9\u09be",
  "\u09ae\u09b8\u09cd\u09a4\u0995", "\u0997\u09c3\u09b9", "\u09ac\u09ce\u09b8\u09b0", "\u0985\u09a4\u0983\u09aa\u09b0",
  "\u0995\u09b0\u09bf\u09df\u09be", "\u09af\u09be\u0987\u09df\u09be", "\u09b9\u0987\u09df\u09be", "\u09ac\u09b2\u09bf\u09df\u09be",
]);

const REGIONAL_WORDS = new Set([
  "\u0986\u0987\u099c", "\u0995\u09be\u0987\u09b2", "\u09b9\u09c1\u09a8\u09cb", "\u0995\u0987\u09a4\u09be\u099b\u09bf",
  "\u09af\u09be\u0987\u09a4\u09be\u099b\u09bf", "\u0997\u09c7\u09b8\u09bf", "\u0995\u09b0\u09b8\u09bf", "\u0996\u09be\u0987\u09b8\u09bf",
  "\u0985\u0987\u099b\u09c7", "\u0985\u0987\u09ac\u09cb", "\u09af\u09be\u0987\u09df\u09c1\u09ae", "\u0986\u0981\u0987",
  "\u09a4\u09c1\u0981\u0987", "\u09b9\u09c7\u0987\u09a1\u09be", "\u0995\u09bf\u09a4\u09be", "\u09ad\u09be\u09b2\u09be",
  "\u0986\u09ae\u09be\u0997\u09cb", "\u09a4\u09cb\u09ae\u09be\u0997\u09cb", "\u0995\u09bf\u09b2\u09cd\u09b2\u09be\u0987",
]);

const BANGLISH_WORDS = new Set([
  "ami", "tumi", "apni", "kemon", "bhalo", "valo", "kharap", "baje", "korbo", "korchi",
  "hoyeche", "hoise", "bhai", "vai", "ekhon", "ajke", "kivabe", "keno", "amar", "tomar",
  "khub", "onek", "joruri", "ekhoni", "taratari", "bachao", "dorkar", "lagbe", "nai",
]);

const URGENCY_CUES = [
  ["\u099c\u09b0\u09c1\u09b0\u09bf", 2.4], ["\u099c\u09b0\u09c1\u09b0\u09c0", 2.4],
  ["\u098f\u0996\u09a8\u0987", 2.1], ["\u09a4\u09be\u09dc\u09be\u09a4\u09be\u09dc\u09bf", 1.9],
  ["\u09a6\u09cd\u09b0\u09c1\u09a4", 1.7], ["\u09b8\u09be\u09b9\u09be\u09af\u09cd\u09af", 1.8],
  ["\u09ac\u09be\u0981\u099a\u09be\u0993", 2.5], ["\u09ac\u09bf\u09aa\u09a6", 2.0],
  ["\u0987\u09ae\u09be\u09b0\u09cd\u099c\u09c7\u09a8\u09cd\u09b8\u09bf", 2.5],
  ["urgent", 2.4], ["emergency", 2.6], ["asap", 2.1], ["immediately", 2.2], ["help", 1.7],
  ["sos", 2.5], ["999", 2.4], ["911", 2.4], ["critical", 2.1], ["joruri", 2.4], ["ekhoni", 2.1], ["bachao", 2.5],
];

export function analyzeVibeLexical(text, config = {}) {
  const t0 = performance.now();
  const cfg = normalizeVibeConfig(config);
  const src = text === null || text === undefined ? "" : String(text);
  const low = src.normalize("NFC").trim().toLowerCase();
  const tokens = low.match(/[\p{L}\p{M}\p{N}_']+/gu) || [];
  const tokenSet = new Set(tokens);

  let posScore = 0.0;
  let negScore = 0.0;
  for (const [phrase, w] of POS_CUES) {
    if (phrase.includes(" ") ? low.includes(phrase) : tokenSet.has(phrase)) posScore += w;
  }
  for (const [phrase, w] of NEG_CUES) {
    if (phrase.includes(" ") ? low.includes(phrase) : tokenSet.has(phrase)) negScore += w;
  }

  const posWords = new Set(POS_CUES.filter(([p]) => !p.includes(" ")).map(([p]) => p));
  const negWords = new Set(NEG_CUES.filter(([p]) => !p.includes(" ")).map(([p]) => p));
  for (let i = 0; i < tokens.length; i++) {
    const win = tokens.slice(Math.max(0, i - 2), Math.min(tokens.length, i + 3));
    if (win.some((w) => NEGATION_TOKENS.has(w))) {
      if (posWords.has(tokens[i])) {
        posScore -= 1.2;
        negScore += 1.3;
      } else if (negWords.has(tokens[i])) {
        negScore -= 0.8;
        posScore += 0.6;
      }
    }
  }

  let neuScore = posScore < 0.8 && negScore < 0.8 ? 0.9 : 0.15;
  if (Math.abs(posScore - negScore) < 0.35 && posScore > 0.0 && negScore > 0.0) neuScore += 1.1;
  const sentRes = probsMap(softmax([negScore, neuScore, posScore]), cfg.sentimentLabels);

  const emoScores = {};
  for (const lbl of cfg.emotionLabels) emoScores[lbl] = 0.0;
  emoScores.neutral = 0.85;
  for (const [emo, cues] of Object.entries(EMOTION_CUES)) {
    for (const [phrase, w] of cues) {
      if (phrase.includes(" ") ? low.includes(phrase) : tokenSet.has(phrase)) emoScores[emo] += w;
    }
  }
  if (Math.max(...cfg.emotionLabels.filter((e) => e !== "neutral").map((e) => emoScores[e])) >= 1.2) {
    emoScores.neutral = 0.1;
  }
  const emoRes = probsMap(softmax(cfg.emotionLabels.map((l) => emoScores[l])), cfg.emotionLabels);

  const sadhuMatches = low.match(SADHU_SUFFIX_RE) || [];
  let sadhuHits = sadhuMatches.length;
  let regionalHits = 0;
  let banglishHits = 0;
  for (const t of tokens) {
    if (SADHU_WORDS.has(t)) sadhuHits += 1;
    if (REGIONAL_WORDS.has(t)) regionalHits += 1;
    if (BANGLISH_WORDS.has(t)) banglishHits += 1;
  }

  let bnChars = 0;
  let latinChars = 0;
  for (let i = 0; i < low.length; i++) {
    const cp = low.charCodeAt(i);
    if (cp >= 0x0980 && cp <= 0x09ff) bnChars += 1;
    else if (cp >= 97 && cp <= 122) latinChars += 1;
  }
  const latinRatio = latinChars / Math.max(1, bnChars + latinChars);

  const regScores = { cholit: 0.9, sadhu: 0.0, banglish: 0.0, regional_dialect: 0.0 };
  if (sadhuHits > 0) regScores.sadhu = 1.4 + 0.9 * sadhuHits;
  if (regionalHits > 0) regScores.regional_dialect = 1.35 + 0.95 * regionalHits;
  if (banglishHits > 0 || (latinRatio >= 0.65 && bnChars === 0)) {
    regScores.banglish = 1.2 + 1.4 * latinRatio + 0.8 * banglishHits;
  }
  if (sadhuHits === 0 && regionalHits === 0 && banglishHits === 0 && bnChars > 0) {
    regScores.cholit += 1.2;
  }
  const regRes = probsMap(softmax(cfg.registerLabels.map((l) => regScores[l])), cfg.registerLabels);

  let urgLogit = -2.1;
  for (const [phrase, w] of URGENCY_CUES) {
    if (phrase.includes(" ") ? low.includes(phrase) : tokenSet.has(phrase)) urgLogit += w;
  }
  const exclam = Math.min(4, (src.match(/!/g) || []).length);
  if (exclam > 0) urgLogit += 0.45 * exclam;
  const urgency = Math.round(sigmoid(urgLogit) * 1e6) / 1e6;
  const urgencyLabel = urgencyToLabel(urgency);
  const latencyMs = Math.round((performance.now() - t0) * 10000) / 10000;

  return {
    sentiment: sentRes.label,
    sentiment_probs: sentRes.probs,
    sentimentProbs: sentRes.probs,
    emotion: emoRes.label,
    emotion_probs: emoRes.probs,
    emotionProbs: emoRes.probs,
    register: regRes.label,
    register_probs: regRes.probs,
    registerProbs: regRes.probs,
    urgency,
    urgency_label: urgencyLabel,
    urgencyLabel,
    pooled_dim: cfg.dModel,
    pooledDim: cfg.dModel,
    latency_ms: latencyMs,
    latencyMs,
    fallback_mode: true,
    fallbackMode: true,
  };
}

function parseEngineArgs(arg1, arg2, arg3) {
  if (typeof arg1 === "string") return { basePath: arg1, ...(arg2 && typeof arg2 === "object" ? arg2 : {}) };
  if (arg1 && typeof arg1 === "object" && (typeof arg1.Tensor === "function" || typeof arg1.InferenceSession === "object")) {
    return { ort: arg1, session: arg2 || null, meta: arg3 || null };
  }
  return arg1 && typeof arg1 === "object" ? arg1 : {};
}

async function loadVibeOnnxBuffer({ basePath, filename, modelStore, fetchFn, hasCustomFetch, onProgress }) {
  if (modelStore && typeof modelStore.ensureFamilyFile === "function") {
    return await modelStore.ensureFamilyFile("vibe", filename, { onProgress });
  }
  const sha256 = hasCustomFetch ? null : await lookupManifestSha256(basePath, "vibe", ["v1-int8", "default"], filename);
  const url = `${basePath}/${filename}`;
  if (!hasCustomFetch && sha256 && globalThis.crypto?.subtle) {
    const store = modelStore || new ModelStore({ fetchFn });
    return await store.fetchVerifiedShard(
      { name: filename, sha256, mirrors: [url] },
      {
        onProgress: (p) => {
          if (!onProgress) return;
          const pct = p.totalBytes > 0 ? Math.round(10 + (85 * p.receivedBytes) / p.totalBytes) : 95;
          onProgress(Math.min(95, pct), `Shobdo Vibe (${p.phase})`);
        },
      },
    );
  }
  if (hasCustomFetch) {
    const resp = await fetchFn(url);
    if (!resp.ok) throw new Error(`Failed to fetch ${url} (HTTP ${resp.status})`);
    return await resp.arrayBuffer();
  }
  return await fetchCachedBuffer(url, "Shobdo Vibe", onProgress, 10, 85, sha256);
}

export class VibeONNXEngine {
  constructor(arg1 = "./models", arg2 = null, arg3 = null) {
    const opts = parseEngineArgs(arg1, arg2, arg3);
    this.basePath = opts.basePath || "./models";
    this.ort = opts.ort || null;
    this.session = opts.session || null;
    this.meta = opts.meta || null;
    this.modelStore = opts.modelStore || null;
    this._hasCustomFetch = typeof opts.fetchFn === "function";
    this.fetchFn = opts.fetchFn || ((...a) => globalThis.fetch(...a));
    this.fallbackMode = opts.fallbackMode === true;
    this.allowFallback = opts.allowFallback !== false && opts.fallbackMode !== false;
    this._loading = null;
    this.config = normalizeVibeConfig(this.meta?.config || this.meta || {});
  }

  async ensureLoaded(onProgress = null) {
    if (this.fallbackMode) return this.meta;
    if (this.session) {
      this.config = normalizeVibeConfig(this.meta?.config || this.meta || {});
      return this.meta;
    }
    if (this._loading) return this._loading;
    this._loading = (async () => {
      try {
        const ort = this.ort || globalThis.ort;
        if (!ort) throw new Error("ONNX Runtime Web (ort) did not load.");
        this.ort = ort;
        if (ort.env?.wasm) {
          ort.env.wasm.numThreads = 1;
          ort.env.wasm.simd = true;
        }
        onProgress?.(5, "Loading Shobdo Vibe metadata");
        if (!this.meta) {
          const mr = await this.fetchFn(`${this.basePath}/${VIBE_META_FILE}`);
          if (!mr.ok) throw new Error(`Vibe metadata missing (HTTP ${mr.status})`);
          this.meta = await mr.json();
        }
        this.config = normalizeVibeConfig(this.meta?.config || this.meta || {});
        const onnxFile = this.meta?.onnx_file || VIBE_ONNX_FILE;
        const buf = await loadVibeOnnxBuffer({
          basePath: this.basePath,
          filename: onnxFile,
          modelStore: this.modelStore,
          fetchFn: this.fetchFn,
          hasCustomFetch: this._hasCustomFetch,
          onProgress,
        });
        onProgress?.(96, "Initializing Shobdo Vibe WASM session");
        this.session = await ort.InferenceSession.create(buf, {
          executionProviders: ["wasm"],
          graphOptimizationLevel: "all",
        });
        onProgress?.(100, "Shobdo Vibe ready locally");
        return this.meta;
      } catch (err) {
        reportDiagnostic("vibe-load", err);
        if (this.allowFallback) {
          this.fallbackMode = true;
          this.session = null;
          return this.meta;
        }
        throw err;
      }
    })();
    try {
      return await this._loading;
    } catch (err) {
      this._loading = null;
      throw err;
    }
  }

  async analyze(text) {
    await this.ensureLoaded();
    if (this.fallbackMode || !this.session) {
      return analyzeVibeLexical(text, this.config);
    }

    const t0 = performance.now();
    const ort = this.ort || globalThis.ort;
    const enc = encodeVibeText(text, this.config);
    const seqLen = enc.byteIds.length;
    const out = await this.session.run({
      byte_ids: new ort.Tensor("int64", BigInt64Array.from(enc.byteIds, BigInt), [1, seqLen]),
      ngram_ids: new ort.Tensor("int64", BigInt64Array.from(enc.ngramIds, BigInt), [1, seqLen]),
      attention_mask: new ort.Tensor("int64", BigInt64Array.from(enc.attentionMask, BigInt), [1, seqLen]),
    });

    const sLog = Array.from(out.sentiment_logits?.data || [0, 0, 0]);
    const eLog = Array.from(out.emotion_logits?.data || [0, 0, 0, 0, 0, 0, 0]);
    const rLog = Array.from(out.register_logits?.data || [0, 0, 0, 0]);
    const uRaw = Number(out.urgency_logit?.data?.[0] ?? 0.0);
    const pooledDim = Number(out.pooled?.dims?.[1] ?? out.pooled?.data?.length ?? this.config.dModel);

    const sentRes = probsMap(softmax(sLog), this.config.sentimentLabels);
    const emoRes = probsMap(softmax(eLog), this.config.emotionLabels);
    const regRes = probsMap(softmax(rLog), this.config.registerLabels);
    const urgency = Math.round(sigmoid(uRaw) * 1e6) / 1e6;
    const urgencyLabel = urgencyToLabel(urgency);
    const latencyMs = Math.round((performance.now() - t0) * 10000) / 10000;

    return {
      sentiment: sentRes.label,
      sentiment_probs: sentRes.probs,
      sentimentProbs: sentRes.probs,
      emotion: emoRes.label,
      emotion_probs: emoRes.probs,
      emotionProbs: emoRes.probs,
      register: regRes.label,
      register_probs: regRes.probs,
      registerProbs: regRes.probs,
      urgency,
      urgency_label: urgencyLabel,
      urgencyLabel,
      pooled_dim: pooledDim,
      pooledDim,
      latency_ms: latencyMs,
      latencyMs,
      fallback_mode: false,
      fallbackMode: false,
    };
  }

  async analyzeBatch(texts) {
    const out = [];
    for (const t of texts || []) out.push(await this.analyze(t));
    return out;
  }
}
