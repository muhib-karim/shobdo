/**
 * 1:1 zero-dependency ESM mirror of shobdo_voice/ssml.py (SSML-Lite parser).
 * Worker-safe (no window/document). License: Apache-2.0
 */

const TAG_RE = /<(\/?)(prosody|break|emphasis|lang|phoneme)([^>]*?)(\/?)>/gi;
const ATTR_RE = /([a-zA-Z0-9:_-]+)\s*=\s*(?:'([^']*)'|"([^"]*)")/g;
const NUM_RE = /^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$/;

export const RATE_MIN = 0.25;
export const RATE_MAX = 2.5;
export const PITCH_ST_MIN = -12.0;
export const PITCH_ST_MAX = 12.0;
export const BREAK_MS_MIN = 0;
export const BREAK_MS_MAX = 5000;

function parseAttrs(raw) {
  const out = {};
  ATTR_RE.lastIndex = 0;
  let m;
  while ((m = ATTR_RE.exec(raw)) !== null) {
    out[m[1].toLowerCase()] = m[2] !== undefined ? m[2] : m[3];
  }
  return out;
}

function parseFiniteFloat(raw, field) {
  const s = String(raw).trim();
  if (!s || !NUM_RE.test(s)) {
    throw new Error(`Invalid numeric SSML ${field}: ${JSON.stringify(raw)}`);
  }
  const val = Number(s);
  if (!Number.isFinite(val)) {
    throw new Error(`Non-finite SSML ${field}: ${JSON.stringify(raw)}`);
  }
  return val;
}

function clamp(val, lo, hi) {
  const out = Math.max(lo, Math.min(hi, val));
  return out === 0 ? 0.0 : out;
}

function parseRate(val) {
  return clamp(parseFiniteFloat(val, "rate"), RATE_MIN, RATE_MAX);
}

function parseTimeMs(val) {
  const s = String(val).trim().toLowerCase();
  let ms;
  if (s.endsWith("ms")) {
    ms = parseFiniteFloat(s.slice(0, -2), "break time");
  } else if (s.endsWith("s")) {
    ms = parseFiniteFloat(s.slice(0, -1), "break time") * 1000.0;
  } else {
    ms = parseFiniteFloat(s, "break time");
  }
  if (!Number.isFinite(ms)) {
    throw new Error(`Non-finite SSML break time: ${JSON.stringify(val)}`);
  }
  const clamped = clamp(ms, BREAK_MS_MIN, BREAK_MS_MAX);
  return Math.floor(clamped + 0.5);
}

function parsePitchSt(val) {
  let s = String(val).trim().toLowerCase();
  if (s.endsWith("st")) s = s.slice(0, -2);
  return clamp(parseFiniteFloat(s, "pitch"), PITCH_ST_MIN, PITCH_ST_MAX);
}

export function parseSSML(text) {
  const segments = [];
  const stack = [{ rate: 1.0, pitch_st: 0.0, emphasis: false, lang: "bn", phonemes: null }];
  let pos = 0;

  const emitText = (chunk) => {
    const cleaned = chunk.replace(/\s+/g, " ").trim();
    if (!cleaned) return;
    const cur = stack[stack.length - 1];
    segments.push({
      text: cleaned,
      break_ms: 0,
      rate: cur.rate,
      pitch_st: cur.pitch_st,
      emphasis: cur.emphasis,
      lang: cur.lang,
      phonemes: cur.phonemes ? [...cur.phonemes] : null,
    });
  };

  TAG_RE.lastIndex = 0;
  let m;
  while ((m = TAG_RE.exec(text)) !== null) {
    emitText(text.slice(pos, m.index));
    pos = m.index + m[0].length;
    const isClose = m[1] === "/";
    const tag = m[2].toLowerCase();
    const attrs = parseAttrs(m[3]);
    const isSelf = m[4] === "/";

    if (tag === "break") {
      const ms = parseTimeMs(attrs.time !== undefined ? attrs.time : "250ms");
      const cur = stack[stack.length - 1];
      segments.push({
        text: "",
        break_ms: ms,
        rate: cur.rate,
        pitch_st: cur.pitch_st,
        emphasis: cur.emphasis,
        lang: cur.lang,
        phonemes: null,
      });
      continue;
    }
    if (isClose) {
      if (stack.length > 1) stack.pop();
      continue;
    }
    const nxt = { ...stack[stack.length - 1] };
    if (tag === "emphasis") nxt.emphasis = true;
    else if (tag === "prosody") {
      if (attrs.rate !== undefined) nxt.rate = parseRate(attrs.rate);
      if (attrs.pitch !== undefined) nxt.pitch_st = parsePitchSt(attrs.pitch);
    } else if (tag === "lang") {
      const lv = attrs["xml:lang"] || attrs.lang || "bn";
      nxt.lang = lv.split("-")[0].toLowerCase();
    } else if (tag === "phoneme") {
      const pv = (attrs.ph || "").trim();
      nxt.phonemes = pv ? pv.split(/\s+/) : null;
    }
    if (!isSelf) stack.push(nxt);
  }
  emitText(text.slice(pos));
  return segments;
}
