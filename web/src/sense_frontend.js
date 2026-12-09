/**
 * 1:1 JavaScript port of shobdo_sense/frontend.py: 20-dim Bangla-Latin articulatory encoder frontend
 * + SentencePiece decoder for Shobdo Sense browser inference via ONNX Runtime Web.
 * License: Apache-2.0
 */

import { pyJsonDumpsSorted, sha256HexSync } from "./shared.js";

export const FEATURE_DIM = 20;
export const MODES_V1 = ["<bn>", "<mix>", "<dialect>", "<fix>"];
export const MODES_V2 = [...MODES_V1, "<roman>", "<norm>", "<g2p>", "<en>", "<register>", "<punct>"];

const _BN_RANGES = [
  [0x0981, 0x0983], [0x0985, 0x098C], [0x098F, 0x0990], [0x0993, 0x09A8], [0x09AA, 0x09B0], [0x09B2, 0x09B2],
  [0x09B6, 0x09B9], [0x09BC, 0x09C4], [0x09C7, 0x09C8], [0x09CB, 0x09CE], [0x09D7, 0x09D7], [0x09DC, 0x09DD],
  [0x09DF, 0x09E3], [0x09E6, 0x09EF],
];
export const SYMBOLS_V1 = [
  "<pad>", "<bos>", "<eos>", "<unk>", ...MODES_V1,
  ...Array.from({ length: 95 }, (_, i) => String.fromCharCode(32 + i)),
  ..._BN_RANGES.flatMap(([lo, hi]) => Array.from({ length: hi - lo + 1 }, (_, i) => String.fromCharCode(lo + i))),
  "\u0964", "\u0965", "\u200c", "\u200d",
];
export const SYMBOLS_V2 = [
  ...SYMBOLS_V1, "<roman>", "<norm>", "<g2p>", "<en>", "<register>", "<punct>",
  "\u09f3", "\u2013", "\u2014", "\u2026",
];
export const SENSE_FRONTEND_FINGERPRINT = sha256HexSync(
  pyJsonDumpsSorted({ feature_dim: FEATURE_DIM, frontend: "shobdo-sense", symbols: SYMBOLS_V1, version: 1 })
);
export const SENSE_FRONTEND_FINGERPRINT_V2 = sha256HexSync(
  pyJsonDumpsSorted({ feature_dim: FEATURE_DIM, frontend: "shobdo-sense", symbols: SYMBOLS_V2, version: 2 })
);

const BN_INDEP_VOWELS = new Set("অআইঈউঊঋএঐওঔ");
const BN_VOWEL_SIGNS = new Set("\u09be\u09bf\u09c0\u09c1\u09c2\u09c3\u09c7\u09c8\u09cb\u09cc\u09d7");
const BN_CONSONANTS = new Set("কখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহ\u09dc\u09dd\u09df\u09ce");
const LATIN_VOWELS = new Set("aeiouAEIOU");
const VELAR = new Set("কখগঘঙ\u0982kKgGcCqQxX");
const PALATAL = new Set("চছজঝঞশষসয\u09dfjJyYsSzZ");
const RETROFLEX = new Set("টঠডঢণ\u09dc\u09ddrR");
const DENTAL = new Set("তথদধনলর\u09cetTdDnNlL");
const LABIAL = new Set("পফবভমpPbBfFvVmMwW");
const ASPIRATED = new Set("খঘছঝঠঢথধফভ\u09ddহ\u0983hH");
const VOICED_NASAL_SIB = new Set("গঘঙজঝঞডঢণদধনবভমযরলহ\u09dc\u09dd\u09dfঙঞণনম\u0981\u0982শষসচছgGjJdDbBvVzZmMnNlLrRyYwWsS");
const BN_DIGITS = new Set("০১২৩৪৫৬৭৮৯");
const PUNCT = new Set(".,!?;:'\"()-\u2013\u2014/\\|।॥");

export function normalizeSenseInput(text) {
  return text
    .normalize("NFC")
    .replace(/\u09a1\u09bc/g, "\u09dc")
    .replace(/\u09a2\u09bc/g, "\u09dd")
    .replace(/\u09af\u09bc/g, "\u09df")
    .trim()
    .replace(/\s+/g, " ");
}

export function charFeatures(ch, isWordStart, isWordEnd) {
  const cp = ch.length === 1 ? ch.charCodeAt(0) : 0;
  const isBn = (cp >= 0x0980 && cp <= 0x09ff) || ch === "\u0964" || ch === "\u0965";
  const isLatin = (ch >= "a" && ch <= "z") || (ch >= "A" && ch <= "Z");
  const isDigit = (ch >= "0" && ch <= "9") || BN_DIGITS.has(ch);
  const isVowel = BN_INDEP_VOWELS.has(ch) || BN_VOWEL_SIGNS.has(ch) || LATIN_VOWELS.has(ch);
  const isCons = BN_CONSONANTS.has(ch) || (isLatin && !LATIN_VOWELS.has(ch));
  return [
    isBn ? 1 : 0,
    isLatin ? 1 : 0,
    (ch >= "A" && ch <= "Z") ? 1 : 0,
    isDigit ? 1 : 0,
    ch === " " ? 1 : 0,
    PUNCT.has(ch) ? 1 : 0,
    isWordStart ? 1 : 0,
    isWordEnd ? 1 : 0,
    isVowel ? 1 : 0,
    BN_VOWEL_SIGNS.has(ch) ? 1 : 0,
    isCons ? 1 : 0,
    ch === "\u09cd" ? 1 : 0,
    (ch === "\u0981" || ch === "\u0982" || ch === "\u0983") ? 1 : 0,
    VELAR.has(ch) ? 1 : 0,
    PALATAL.has(ch) ? 1 : 0,
    RETROFLEX.has(ch) ? 1 : 0,
    DENTAL.has(ch) ? 1 : 0,
    LABIAL.has(ch) ? 1 : 0,
    ASPIRATED.has(ch) ? 1 : 0,
    VOICED_NASAL_SIB.has(ch) ? 1 : 0,
  ];
}

export function encodeSenseSource(text, mode, symbols = null, maxLen = 256, schema = 1) {
  const effSchema = Number(schema) >= 2 || (!symbols && !MODES_V1.includes(mode) && MODES_V2.includes(mode)) ? 2 : 1;
  const syms = symbols && symbols.length ? symbols : (effSchema === 2 ? SYMBOLS_V2 : SYMBOLS_V1);
  const charToId = new Map(syms.map((s, i) => [s, i]));
  const unkId = charToId.get("<unk>");
  const eosId = charToId.get("<eos>");
  const modeId = charToId.get(mode);
  if (modeId === undefined) throw new Error(`Unknown Sense mode: ${mode}`);

  const norm = normalizeSenseInput(text);
  const chars = [...norm].slice(0, maxLen - 2);
  const ids = [modeId];
  const feats = [new Array(FEATURE_DIM).fill(0)];
  for (let i = 0; i < chars.length; i++) {
    const ch = chars[i];
    const prevSpace = i === 0 || chars[i - 1] === " ";
    const nextSpace = i === chars.length - 1 || chars[i + 1] === " ";
    ids.push(charToId.has(ch) ? charToId.get(ch) : unkId);
    feats.push(charFeatures(ch, ch !== " " && prevSpace, ch !== " " && nextSpace));
  }
  ids.push(eosId);
  feats.push(new Array(FEATURE_DIM).fill(0));
  return { ids, feats };
}

const _P2I_CACHE = new WeakMap();

export function mixLatinBiasIds(text, pieces) {
  const words = text.match(/[A-Za-z]{2,}/g);
  if (!words || !words.length) return [];
  let p2i = _P2I_CACHE.get(pieces);
  if (!p2i || p2i._len !== pieces.length) {
    p2i = new Map();
    for (let i = 3; i < pieces.length; i++) p2i.set(pieces[i], i);
    p2i._len = pieces.length;
    _P2I_CACHE.set(pieces, p2i);
  }
  const ids = new Set();
  for (const w of words) {
    const lo = w.toLowerCase();
    const cap = lo[0].toUpperCase() + lo.slice(1);
    for (const v of [w, lo, cap]) {
      let hit = false;
      for (const key of ["\u2581" + v, v]) {
        const tid = p2i.get(key);
        if (tid !== undefined) { ids.add(tid); hit = true; }
      }
      if (!hit) {
        for (const cand of ["\u2581" + v, v]) {
          let pos = 0;
          const seg = [];
          while (pos < cand.length) {
            let bestEnd = -1, bestTid = -1;
            for (let end = cand.length; end > pos + 1; end--) {
              const tid = p2i.get(cand.slice(pos, end));
              if (tid !== undefined) { bestEnd = end; bestTid = tid; break; }
            }
            if (bestTid < 0) { seg.length = 0; break; }
            pos = bestEnd; seg.push(bestTid);
          }
          if (seg.length) { for (const tid of seg) ids.add(tid); break; }
        }
      }
    }
  }
  return Array.from(ids).sort((a, b) => a - b);
}

export function decodeSentencePiece(ids, pieces) {
  let out = "";
  for (const id of ids) {
    if (id <= 2) continue;
    const p = pieces[id] ?? "";
    out += p;
  }
  out = out.replace(/\u2581/g, " ").trim().normalize("NFC");
  if (out.includes("\u09bc")) {
    out = out.replace(/\u09a1\u09bc/g, "\u09dc").replace(/\u09a2\u09bc/g, "\u09dd").replace(/\u09af\u09bc/g, "\u09df");
  }
  return out;
}
