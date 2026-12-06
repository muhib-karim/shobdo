/**
 * 1:1 zero-dependency ESM mirror of shobdo_voice/ssml.py (SSML-Lite parser).
 * Worker-safe (no window/document). License: Apache-2.0
 */

const TAG_RE = /<(\/?)(prosody|break|emphasis|lang|phoneme)([^>]*?)(\/?)>/gi;
const ATTR_RE = /([a-zA-Z0-9:_-]+)\s*=\s*(?:'([^']*)'|"([^"]*)")/g;

function parseAttrs(raw) {
  const out = {};
  ATTR_RE.lastIndex = 0;
  let m;
  while ((m = ATTR_RE.exec(raw)) !== null) {
    out[m[1].toLowerCase()] = m[2] !== undefined ? m[2] : m[3];
  }
  return out;
}

function parseTimeMs(val) {
  const s = String(val).trim().toLowerCase();
  if (s.endsWith("ms")) return Math.max(0, Math.round(Number(s.slice(0, -2))));
  if (s.endsWith("s")) return Math.max(0, Math.round(Number(s.slice(0, -1)) * 1000));
  return Math.max(0, Math.round(Number(s)));
}

function parsePitchSt(val) {
  let s = String(val).trim().toLowerCase();
  if (s.endsWith("st")) s = s.slice(0, -2);
  return Number(s);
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
      const ms = parseTimeMs(attrs.time || "250ms");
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
      if (attrs.rate !== undefined) nxt.rate = Number(attrs.rate);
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
