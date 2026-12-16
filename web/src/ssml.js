/**
 * 1:1 zero-dependency ESM mirror of shobdo_voice/ssml.py (SSML-Lite parser). License: Apache-2.0
 */

const TAG_RE = /<(\/?)(prosody|break|emphasis|lang|phoneme)([^>]*?)(\/?)>/gi, ATTR_RE = /([a-zA-Z0-9:_-]+)\s*=\s*(?:'([^']*)'|"([^"]*)")/g;
const NUM_RE = /^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$/;
export const RATE_MIN = 0.25, RATE_MAX = 2.5, PITCH_ST_MIN = -12.0, PITCH_ST_MAX = 12.0, BREAK_MS_MIN = 0, BREAK_MS_MAX = 5000;

const parseAttrs = (raw) => { const out = {}; ATTR_RE.lastIndex = 0; for (let m; (m = ATTR_RE.exec(raw)) !== null; ) out[m[1].toLowerCase()] = m[2] !== undefined ? m[2] : m[3]; return out; };
const clamp = (v, lo, hi) => { const o = Math.max(lo, Math.min(hi, v)); return o === 0 ? 0.0 : o; };
function parseFiniteFloat(raw, field) {
  const s = String(raw).trim();
  if (!s || !NUM_RE.test(s)) throw new Error(`Invalid numeric SSML ${field}: ${JSON.stringify(raw)}`);
  const v = Number(s); if (!Number.isFinite(v)) throw new Error(`Non-finite SSML ${field}: ${JSON.stringify(raw)}`); return v;
}
function parseTimeMs(val) {
  const s = String(val).trim().toLowerCase(), ms = s.endsWith("ms") ? parseFiniteFloat(s.slice(0, -2), "break time") : s.endsWith("s") ? parseFiniteFloat(s.slice(0, -1), "break time") * 1000.0 : parseFiniteFloat(s, "break time");
  if (!Number.isFinite(ms)) throw new Error(`Non-finite SSML break time: ${JSON.stringify(val)}`);
  return Math.floor(clamp(ms, BREAK_MS_MIN, BREAK_MS_MAX) + 0.5);
}

export function parseSSML(text) {
  const segments = [], stack = [{ rate: 1.0, pitch_st: 0.0, emphasis: false, lang: "bn", phonemes: null }];
  let pos = 0; TAG_RE.lastIndex = 0;
  const emit = (chunk) => {
    const cleaned = chunk.replace(/\s+/g, " ").trim(); if (!cleaned) return;
    const c = stack[stack.length - 1]; segments.push({ text: cleaned, break_ms: 0, rate: c.rate, pitch_st: c.pitch_st, emphasis: c.emphasis, lang: c.lang, phonemes: c.phonemes ? [...c.phonemes] : null });
  };
  for (let m; (m = TAG_RE.exec(text)) !== null; ) {
    emit(text.slice(pos, m.index)); pos = m.index + m[0].length;
    const isClose = m[1] === "/", tag = m[2].toLowerCase(), attrs = parseAttrs(m[3]), isSelf = m[4] === "/";
    if (tag === "break") {
      const c = stack[stack.length - 1];
      segments.push({ text: "", break_ms: parseTimeMs(attrs.time !== undefined ? attrs.time : "250ms"), rate: c.rate, pitch_st: c.pitch_st, emphasis: c.emphasis, lang: c.lang, phonemes: null });
      continue;
    }
    if (isClose) { if (stack.length > 1) stack.pop(); continue; }
    const nxt = { ...stack[stack.length - 1] };
    if (tag === "emphasis") nxt.emphasis = true;
    else if (tag === "prosody") {
      if (attrs.rate !== undefined) nxt.rate = clamp(parseFiniteFloat(attrs.rate, "rate"), RATE_MIN, RATE_MAX);
      if (attrs.pitch !== undefined) nxt.pitch_st = clamp(parseFiniteFloat(String(attrs.pitch).trim().toLowerCase().replace(/st$/, ""), "pitch"), PITCH_ST_MIN, PITCH_ST_MAX);
    } else if (tag === "lang") nxt.lang = (attrs["xml:lang"] || attrs.lang || "bn").split("-")[0].toLowerCase();
    else if (tag === "phoneme") { const pv = (attrs.ph || "").trim(); nxt.phonemes = pv ? pv.split(/\s+/) : null; }
    if (!isSelf) stack.push(nxt);
  }
  emit(text.slice(pos));
  return segments;
}
