/**
 * 1:1 JS port of shobdo_sense/frontend.py: 20-dim Bangla-Latin encoder frontend + SentencePiece decoder.
 * License: Apache-2.0
 */

import { pyJsonDumpsSorted, sha256HexSync } from "./shared.js";

export const FEATURE_DIM = 20;
export const MODES_V1 = ["<bn>", "<mix>", "<dialect>", "<fix>"];
export const MODES_V2 = [...MODES_V1, "<roman>", "<norm>", "<g2p>", "<en>", "<register>", "<punct>"];
const _BN_RANGES = [[0x0981, 0x0983], [0x0985, 0x098C], [0x098F, 0x0990], [0x0993, 0x09A8], [0x09AA, 0x09B0], [0x09B2, 0x09B2], [0x09B6, 0x09B9], [0x09BC, 0x09C4], [0x09C7, 0x09C8], [0x09CB, 0x09CE], [0x09D7, 0x09D7], [0x09DC, 0x09DD], [0x09DF, 0x09E3], [0x09E6, 0x09EF]];
export const SYMBOLS_V1 = ["<pad>", "<bos>", "<eos>", "<unk>", ...MODES_V1, ...Array.from({ length: 95 }, (_, i) => String.fromCharCode(32 + i)), ..._BN_RANGES.flatMap(([lo, hi]) => Array.from({ length: hi - lo + 1 }, (_, i) => String.fromCharCode(lo + i))), "\u0964", "\u0965", "\u200c", "\u200d"];
export const SYMBOLS_V2 = [...SYMBOLS_V1, "<roman>", "<norm>", "<g2p>", "<en>", "<register>", "<punct>", "\u09f3", "\u2013", "\u2014", "\u2026"];
export const SENSE_FRONTEND_FINGERPRINT = sha256HexSync(pyJsonDumpsSorted({ feature_dim: FEATURE_DIM, frontend: "shobdo-sense", symbols: SYMBOLS_V1, version: 1 }));
export const SENSE_FRONTEND_FINGERPRINT_V2 = sha256HexSync(pyJsonDumpsSorted({ feature_dim: FEATURE_DIM, frontend: "shobdo-sense", symbols: SYMBOLS_V2, version: 2 }));

const BN_INDEP = new Set("অআইঈউঊঋএঐওঔ"), BN_SIGNS = new Set("\u09be\u09bf\u09c0\u09c1\u09c2\u09c3\u09c7\u09c8\u09cb\u09cc\u09d7"), BN_CONS = new Set("কখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহ\u09dc\u09dd\u09df\u09ce");
const LAT_VOW = new Set("aeiouAEIOU"), VELAR = new Set("কখগঘঙ\u0982kKgGcCqQxX"), PALATAL = new Set("চছজঝঞশষসয\u09dfjJyYsSzZ"), RETROFLEX = new Set("টঠডঢণ\u09dc\u09ddrR");
const DENTAL = new Set("তথদধনলর\u09cetTdDnNlL"), LABIAL = new Set("পফবভমpPbBfFvVmMwW"), ASPIRATED = new Set("খঘছঝঠঢথধফভ\u09ddহ\u0983hH");
const VOICED_NS = new Set("গঘঙজঝঞডঢণদধনবভমযরলহ\u09dc\u09dd\u09dfঙঞণনম\u0981\u0982শষসচছgGjJdDbBvVzZmMnNlLrRyYwWsS"), BN_DIGITS = new Set("০১২৩৪৫৬৭৮৯"), PUNCT = new Set(".,!?;:'\"()-\u2013\u2014/\\|।॥");

export const normalizeSenseInput = (text) => text.normalize("NFC").replace(/\u09a1\u09bc/g, "\u09dc").replace(/\u09a2\u09bc/g, "\u09dd").replace(/\u09af\u09bc/g, "\u09df").trim().replace(/\s+/g, " ");

export function charFeatures(ch, isWordStart, isWordEnd) {
  const cp = ch.length === 1 ? ch.charCodeAt(0) : 0, isBn = (cp >= 0x0980 && cp <= 0x09ff) || ch === "\u0964" || ch === "\u0965", isLat = (ch >= "a" && ch <= "z") || (ch >= "A" && ch <= "Z");
  return [
    isBn, isLat, ch >= "A" && ch <= "Z", (ch >= "0" && ch <= "9") || BN_DIGITS.has(ch), ch === " ", PUNCT.has(ch), isWordStart, isWordEnd,
    BN_INDEP.has(ch) || BN_SIGNS.has(ch) || LAT_VOW.has(ch), BN_SIGNS.has(ch), BN_CONS.has(ch) || (isLat && !LAT_VOW.has(ch)), ch === "\u09cd",
    ch === "\u0981" || ch === "\u0982" || ch === "\u0983", VELAR.has(ch), PALATAL.has(ch), RETROFLEX.has(ch), DENTAL.has(ch), LABIAL.has(ch), ASPIRATED.has(ch), VOICED_NS.has(ch),
  ].map((b) => (b ? 1 : 0));
}

export function encodeSenseSource(text, mode, symbols = null, maxLen = 256, schema = 1) {
  const effSchema = Number(schema) >= 2 || (!symbols && !MODES_V1.includes(mode) && MODES_V2.includes(mode)) ? 2 : 1;
  const syms = symbols?.length ? symbols : (effSchema === 2 ? SYMBOLS_V2 : SYMBOLS_V1), charToId = new Map(syms.map((s, i) => [s, i]));
  const unkId = charToId.get("<unk>"), eosId = charToId.get("<eos>"), modeId = charToId.get(mode);
  if (modeId === undefined) throw new Error(`Unknown Sense mode: ${mode}`);
  const chars = [...normalizeSenseInput(text)].slice(0, maxLen - 2), ids = [modeId], feats = [new Array(FEATURE_DIM).fill(0)];
  for (let i = 0; i < chars.length; i++) {
    const ch = chars[i]; ids.push(charToId.has(ch) ? charToId.get(ch) : unkId);
    feats.push(charFeatures(ch, ch !== " " && (i === 0 || chars[i - 1] === " "), ch !== " " && (i === chars.length - 1 || chars[i + 1] === " ")));
  }
  ids.push(eosId); feats.push(new Array(FEATURE_DIM).fill(0));
  return { ids, feats };
}

const _P2I_CACHE = new WeakMap();
export function mixLatinBiasIds(text, pieces) {
  const words = text.match(/[A-Za-z]{2,}/g); if (!words?.length) return [];
  let p2i = _P2I_CACHE.get(pieces);
  if (!p2i || p2i._len !== pieces.length) { p2i = new Map(); for (let i = 3; i < pieces.length; i++) p2i.set(pieces[i], i); p2i._len = pieces.length; _P2I_CACHE.set(pieces, p2i); }
  const ids = new Set();
  for (const w of words) {
    const lo = w.toLowerCase(), cap = lo[0].toUpperCase() + lo.slice(1);
    for (const v of [w, lo, cap]) {
      let hit = false;
      for (const k of ["\u2581" + v, v]) { const tid = p2i.get(k); if (tid !== undefined) { ids.add(tid); hit = true; } }
      if (!hit) for (const cand of ["\u2581" + v, v]) {
        let pos = 0; const seg = [];
        while (pos < cand.length) {
          let be = -1, bt = -1; for (let e = cand.length; e > pos + 1; e--) { const tid = p2i.get(cand.slice(pos, e)); if (tid !== undefined) { be = e; bt = tid; break; } }
          if (bt < 0) { seg.length = 0; break; } pos = be; seg.push(bt);
        }
        if (seg.length) { seg.forEach((t) => ids.add(t)); break; }
      }
    }
  }
  return Array.from(ids).sort((a, b) => a - b);
}

export function decodeSentencePiece(ids, pieces) {
  let out = ids.map((id) => (id > 2 ? (pieces[id] ?? "") : "")).join("").replace(/\u2581/g, " ").trim().normalize("NFC");
  return out.includes("\u09bc") ? out.replace(/\u09a1\u09bc/g, "\u09dc").replace(/\u09a2\u09bc/g, "\u09dd").replace(/\u09af\u09bc/g, "\u09df") : out;
}
