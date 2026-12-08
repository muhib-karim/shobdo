/**
 * 1:1 zero-dependency ESM mirror of shobdo_read/{vocab,postprocess}.py (anisotropic unclip, CTC, confidence gate).
 * Worker-safe (no window/document). License: Apache-2.0
 */

import { SYMBOLS_V1 } from "./sense_frontend.js";

export const READ_SYMBOLS = ["<blank>", ...SYMBOLS_V1];
const KAR_SIGNS = new Set("\u09be\u09bf\u09c0\u09c1\u09c2\u09c3\u09c4\u09c7\u09c8\u09cb\u09cc\u09d7");
const HASANTA = "\u09cd";

export function normalizeOcrNfc(text) {
  let s = String(text || "").normalize("NFC");
  if (s.includes("\u09bc")) {
    s = s.replace(/\u09a1\u09bc/g, "\u09dc").replace(/\u09a2\u09bc/g, "\u09dd").replace(/\u09af\u09bc/g, "\u09df");
  }
  return s.replace(/\s+/g, " ").trim();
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

export function shouldRouteToSenseFix(text, meanConf, threshold = 0.92) {
  if (!isValidBengaliNfc(text)) return true;
  return Number(meanConf) < threshold;
}

export function unclipBoxAnisotropic([x0, y0, x1, y1], { unclipX = 1.4, unclipY = 1.9 } = {}) {
  const h = Math.max(1.0, y1 - y0);
  const dx = 0.5 * h * Math.max(0.0, unclipX - 1.0);
  const dy = 0.5 * h * Math.max(0.0, unclipY - 1.0);
  return [x0 - dx, y0 - dy, x1 + dx, y1 + dy];
}

export function sortReadingOrder(lines) {
  if (!lines.length) return [];
  const avgH = lines.reduce((a, b) => a + Math.max(1.0, b.box[3] - b.box[1]), 0) / lines.length;
  const band = Math.max(4.0, 0.5 * avgH);
  return [...lines].sort((a, b) => (Math.floor(a.box[1] / band) - Math.floor(b.box[1] / band)) || (a.box[0] - b.box[0]));
}

export function ctcDecodeWithConf(frames, blankId = 0, symbols = READ_SYMBOLS) {
  const syms = symbols && symbols.length ? symbols : READ_SYMBOLS;
  const chars = [];
  const probs = [];
  let prev = blankId;
  for (const [tid, prob] of frames) {
    if (tid !== blankId && tid !== prev && tid > 0 && tid < syms.length) {
      const sym = syms[tid];
      if (!(sym.startsWith("<") && sym.endsWith(">"))) {
        chars.push(sym);
        probs.push(prob);
      }
    }
    prev = tid;
  }
  const text = normalizeOcrNfc(chars.join(""));
  const conf = probs.length ? Math.round((probs.reduce((a, b) => a + b, 0) / probs.length) * 10000) / 10000 : 0.0;
  return { text, conf };
}
