/**
 * @shobdo/phonology - Zero-dependency Bengali text normalization & Phonology v2.0 G2P contracts.
 * Mirrors shobdo_norm/, shobdo_voice/text.py, and shobdo_sense/frontend.py bit-for-bit.
 */

export interface PhonemizeOptions {
  readonly mode?: "phonological" | "naive";
  readonly rules?: "v1" | "v2";
  readonly schema?: 1 | 2;
  readonly normalize?: boolean;
}

export interface PhonemizedResult {
  readonly symbols: readonly string[];
  readonly ids: readonly number[];
  readonly weights: readonly number[];
  /** @deprecated Alias kept for backward compatibility; prefer `weights` (matches web/src/phonology.js). */
  readonly weight?: readonly number[];
  readonly unknown: readonly string[];
}

export interface NormalizationOptions {
  readonly expandLatin?: boolean;
  readonly yearCenturyStyle?: boolean;
}

export interface NormalizationResult {
  readonly input: string;
  readonly normalized: string;
  readonly schemaVersion: 1 | 2;
}

export interface VoiceResolution {
  readonly voice: string;
  readonly voiceIndex: number;
  readonly locale: "bn-IN" | "bn-BD";
  readonly gender: "female" | "male";
}

export const SHOBDO_SCHEMA_VERSION = 2 as const;
export const VOICE_V1_VOCAB_SIZE = 46 as const;
export const VOICE_V2_VOCAB_SIZE = 67 as const;
export const SENSE_V1_VOCAB_SIZE = 187 as const;
export const SENSE_V2_VOCAB_SIZE = 197 as const;
export const SENSE_FEATURE_DIM = 20 as const;

export const ALLOWED_SENSE_MODES = [
  "<bn>",
  "<mix>",
  "<dialect>",
  "<fix>",
  "<roman>",
  "<norm>",
  "<g2p>",
  "<en>",
  "<register>",
  "<punct>",
] as const;

export type SenseMode = (typeof ALLOWED_SENSE_MODES)[number];

export const SENSE_MODES_V1 = ["<bn>", "<mix>", "<dialect>", "<fix>"] as const;

export const VOICE_V1_SPEAKERS = ["female", "male"] as const;
export const VOICE_V2_SPEAKERS = ["in_female", "in_male", "bd_female", "bd_male"] as const;
export const VOICE_V2_LOCALES = ["bn-IN", "bn-BD", "en-US"] as const;

export type VoiceSpeakerV1 = (typeof VOICE_V1_SPEAKERS)[number];
export type VoiceSpeakerV2 = (typeof VOICE_V2_SPEAKERS)[number];
export type VoiceLocale = (typeof VOICE_V2_LOCALES)[number];

/** Append-only v1 voice phoneme inventory (46 symbols, frozen for v0.x checkpoints). */
export const VOICE_SYMBOLS_V1 = [
  "<pad>", "<bos>", "<eos>", "<sp>", "<unk>",
  ",", "?", "!", "|", "||",
  "O", "o", "a", "i", "u", "e", "E", "oi", "ou",
  "O~", "o~", "a~", "i~", "u~", "e~", "E~",
  "k", "g", "N", "c", "j", "w", "q", "R", "t", "d",
  "n", "p", "b", "m", "y", "r", "l", "S", "s", "h",
] as const;

/** Append-only unified v2 voice phoneme inventory (67 symbols: 46 v1 + 18 EN bilingual + oi~, ou~, <br>). */
export const VOICE_SYMBOLS_V2 = [
  ...VOICE_SYMBOLS_V1,
  "I", "U", "@", "3", "V", "A", "ai", "au", "ei",
  "f", "v", "T", "D", "z", "Z", "r\\", "W", "L",
  "oi~", "ou~", "<br>",
] as const;

export const VOICE_SYMBOL_TO_ID_V1: Readonly<Record<string, number>> = Object.freeze(
  Object.fromEntries(VOICE_SYMBOLS_V1.map((s, i) => [s, i]))
);

export const VOICE_SYMBOL_TO_ID_V2: Readonly<Record<string, number>> = Object.freeze(
  Object.fromEntries(VOICE_SYMBOLS_V2.map((s, i) => [s, i]))
);

const SENSE_BN_RANGES: readonly (readonly [number, number])[] = [
  [0x0981, 0x0983], [0x0985, 0x098c], [0x098f, 0x0990], [0x0993, 0x09a8],
  [0x09aa, 0x09b0], [0x09b2, 0x09b2], [0x09b6, 0x09b9], [0x09bc, 0x09c4],
  [0x09c7, 0x09c8], [0x09cb, 0x09ce], [0x09d7, 0x09d7], [0x09dc, 0x09dd],
  [0x09df, 0x09e3], [0x09e6, 0x09ef],
];

/** Canonical Sense v1 character & mode inventory (187 symbols). */
export const SENSE_SYMBOLS_V1: readonly string[] = Object.freeze([
  "<pad>", "<bos>", "<eos>", "<unk>",
  ...SENSE_MODES_V1,
  ...Array.from({ length: 95 }, (_, i) => String.fromCharCode(32 + i)),
  ...SENSE_BN_RANGES.flatMap(([lo, hi]) =>
    Array.from({ length: hi - lo + 1 }, (_, i) => String.fromCharCode(lo + i))
  ),
  "\u0964", "\u0965", "\u200c", "\u200d",
]);

/** Canonical Sense v2 character & 10-mode inventory (197 symbols). */
export const SENSE_SYMBOLS_V2: readonly string[] = Object.freeze([
  ...SENSE_SYMBOLS_V1,
  "<roman>", "<norm>", "<g2p>", "<en>", "<register>", "<punct>",
  "\u09f3", "\u2013", "\u2014", "\u2026",
]);

const SHA256_K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

/** Deterministic JSON serializer matching Python `json.dumps(val, sort_keys=True, ensure_ascii=False)`. */
export function pyJsonDumpsSorted(val: unknown): string {
  if (val === null || typeof val !== "object") return JSON.stringify(val);
  if (Array.isArray(val)) return `[${val.map(pyJsonDumpsSorted).join(", ")}]`;
  const rec = val as Record<string, unknown>;
  const keys = Object.keys(rec).sort();
  return `{${keys.map((k) => `${JSON.stringify(k)}: ${pyJsonDumpsSorted(rec[k])}`).join(", ")}}`;
}

/** Zero-dependency synchronous FIPS 180-4 SHA-256 hex digest (browser, WebWorker, and Node). */
export function sha256HexSync(input: string | Uint8Array): string {
  const bytes = typeof input === "string" ? new TextEncoder().encode(input) : input;
  const bitLen = bytes.length * 8;
  const padLen = Math.ceil((bytes.length + 9) / 64) * 64;
  const buf = new Uint8Array(padLen);
  buf.set(bytes);
  buf[bytes.length] = 0x80;
  const dv = new DataView(buf.buffer);
  dv.setUint32(padLen - 8, Math.floor(bitLen / 0x100000000), false);
  dv.setUint32(padLen - 4, bitLen >>> 0, false);

  let h0 = 0x6a09e667;
  let h1 = 0xbb67ae85;
  let h2 = 0x3c6ef372;
  let h3 = 0xa54ff53a;
  let h4 = 0x510e527f;
  let h5 = 0x9b05688c;
  let h6 = 0x1f83d9ab;
  let h7 = 0x5be0cd19;

  const w = new Uint32Array(64);
  const rotr = (x: number, n: number): number => (x >>> n) | (x << (32 - n));

  for (let off = 0; off < padLen; off += 64) {
    for (let i = 0; i < 16; i += 1) w[i] = dv.getUint32(off + i * 4, false);
    for (let i = 16; i < 64; i += 1) {
      const s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >>> 3);
      const s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
    }
    let a = h0;
    let b = h1;
    let c = h2;
    let d = h3;
    let e = h4;
    let f = h5;
    let g = h6;
    let h = h7;
    for (let i = 0; i < 64; i += 1) {
      const S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const ch = (e & f) ^ (~e & g);
      const t1 = (h + S1 + ch + SHA256_K[i] + w[i]) >>> 0;
      const S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const t2 = (S0 + maj) >>> 0;
      h = g;
      g = f;
      f = e;
      e = (d + t1) >>> 0;
      d = c;
      c = b;
      b = a;
      a = (t1 + t2) >>> 0;
    }
    h0 = (h0 + a) >>> 0;
    h1 = (h1 + b) >>> 0;
    h2 = (h2 + c) >>> 0;
    h3 = (h3 + d) >>> 0;
    h4 = (h4 + e) >>> 0;
    h5 = (h5 + f) >>> 0;
    h6 = (h6 + g) >>> 0;
    h7 = (h7 + h) >>> 0;
  }

  return [h0, h1, h2, h3, h4, h5, h6, h7].map((x) => x.toString(16).padStart(8, "0")).join("");
}

export function voiceFrontendIdentity(schema: 1 | 2 = 2): {
  readonly frontend: "shobdo-bn";
  readonly frontend_version: 1 | 2;
  readonly symbols: readonly string[];
} {
  if (schema !== 1 && schema !== 2) {
    throw new RangeError(`Unsupported Voice symbol schema: ${String(schema)} (expected 1 or 2)`);
  }
  return {
    frontend: "shobdo-bn",
    frontend_version: schema,
    symbols: schema === 1 ? VOICE_SYMBOLS_V1 : VOICE_SYMBOLS_V2,
  };
}

export function voiceFrontendFingerprint(schema: 1 | 2 = 2): string {
  return sha256HexSync(pyJsonDumpsSorted(voiceFrontendIdentity(schema)));
}

export const VOICE_FRONTEND_FINGERPRINT_V1: string = voiceFrontendFingerprint(1);
export const VOICE_FRONTEND_FINGERPRINT_V2: string = voiceFrontendFingerprint(2);

export function senseFrontendIdentity(schema: 1 | 2 = 2): {
  readonly feature_dim: typeof SENSE_FEATURE_DIM;
  readonly frontend: "shobdo-sense";
  readonly symbols: readonly string[];
  readonly version: 1 | 2;
} {
  if (schema !== 1 && schema !== 2) {
    throw new RangeError(`Unsupported Sense symbol schema: ${String(schema)} (expected 1 or 2)`);
  }
  return {
    feature_dim: SENSE_FEATURE_DIM,
    frontend: "shobdo-sense",
    symbols: schema === 1 ? SENSE_SYMBOLS_V1 : SENSE_SYMBOLS_V2,
    version: schema,
  };
}

export function senseFrontendFingerprint(schema: 1 | 2 = 2): string {
  return sha256HexSync(pyJsonDumpsSorted(senseFrontendIdentity(schema)));
}

export const SENSE_FRONTEND_FINGERPRINT_V1: string = senseFrontendFingerprint(1);
export const SENSE_FRONTEND_FINGERPRINT_V2: string = senseFrontendFingerprint(2);

/** Fail-closed guard verifying a model sidecar's frontend_fingerprint matches the runtime inventory. */
export function assertFrontendFingerprint(
  modelFingerprint: string | null | undefined,
  schema: 1 | 2 = 2,
  family: "voice" | "sense" = "voice"
): void {
  const expected = family === "voice" ? voiceFrontendFingerprint(schema) : senseFrontendFingerprint(schema);
  if (!modelFingerprint || modelFingerprint.toLowerCase() !== expected) {
    throw new Error(
      `${family} schema v${schema} frontend_fingerprint mismatch: model=${String(modelFingerprint)} runtime=${expected}`
    );
  }
}

/** Normalize locale tags (`bn-IN`, `bn_in`, `in`, `bn-BD`, `bn_bd`, `bd`) into canonical BCP-47 Bangla locale. */
export function normalizeLocaleTag(locale?: string | null): "bn-IN" | "bn-BD" {
  const raw = String(locale ?? "bn-IN").trim().toLowerCase().replaceAll("_", "-");
  if (!raw || raw === "bn-in" || raw === "in" || raw === "kolkata" || raw === "bn") return "bn-IN";
  if (raw === "bn-bd" || raw === "bd" || raw === "dhaka") return "bn-BD";
  throw new RangeError(`Unsupported Bangla voice locale: ${String(locale)} (expected 'bn-IN' or 'bn-BD')`);
}

/**
 * Normalize legacy (`female`/`male`), hyphenated (`in-female`, `bd-male`), and locale-qualified
 * (`bn-IN:female`, `bn-BD:male`) voice IDs against a checkpoint's available speaker list.
 */
export function normalizeVoiceId(
  voice: string,
  availableVoices: readonly string[] = VOICE_V2_SPEAKERS,
  locale?: string
): VoiceResolution {
  const raw = String(voice ?? "").trim();
  if (!raw) {
    throw new RangeError("Voice identifier must be a non-empty string");
  }
  const normalized = raw.toLowerCase().replace(/[\s:/-]+/g, "_").replace(/^_+|_+$/g, "");
  let resolvedLocale: "bn-IN" | "bn-BD" = locale ? normalizeLocaleTag(locale) : "bn-IN";
  let gender: "female" | "male" | null = null;
  let candidate = normalized;

  if (normalized === "female" || normalized === "male") {
    gender = normalized;
    if (availableVoices.includes(normalized)) {
      candidate = normalized;
    } else {
      const prefix = resolvedLocale === "bn-BD" ? "bd" : "in";
      candidate = `${prefix}_${normalized}`;
    }
  } else {
    const match = /^(?:bn_)?(in|bd)_(female|male)$/.exec(normalized);
    if (match) {
      const reg = match[1];
      const gen = match[2] as "female" | "male";
      resolvedLocale = reg === "bd" ? "bn-BD" : "bn-IN";
      gender = gen;
      candidate = `${reg}_${gen}`;
    }
  }

  const idx = availableVoices.indexOf(candidate);
  if (idx < 0) {
    throw new RangeError(
      `Unknown voice ${JSON.stringify(voice)}; expected one of ${JSON.stringify(availableVoices)}`
    );
  }

  if (candidate.startsWith("bd_")) resolvedLocale = "bn-BD";
  else if (candidate.startsWith("in_")) resolvedLocale = "bn-IN";
  if (!gender) {
    gender = candidate.endsWith("female") ? "female" : "male";
  }

  return {
    voice: candidate,
    voiceIndex: idx,
    locale: resolvedLocale,
    gender,
  };
}

/** Canonical NFC normalization with nukta recomposition for Bengali Unicode. */
export function canonicalBanglaNfc(text: string): string {
  const nfc = String(text ?? "").normalize("NFC");
  if (!nfc.includes("\u09bc")) return nfc;
  return nfc
    .replaceAll("\u09a1\u09bc", "\u09dc")
    .replaceAll("\u09a2\u09bc", "\u09dd")
    .replaceAll("\u09af\u09bc", "\u09df");
}

/** Validate token IDs fail-closed against schema v1 (46) or v2 (67) bounds. */
export function validateSchemaIds(ids: readonly number[], expectedSchema: 1 | 2 = 2): void {
  if (expectedSchema !== 1 && expectedSchema !== 2) {
    throw new RangeError(`Unsupported schema v${String(expectedSchema)} (expected 1 or 2)`);
  }
  const maxId = expectedSchema === 1 ? VOICE_V1_VOCAB_SIZE : VOICE_V2_VOCAB_SIZE;
  for (let i = 0; i < ids.length; i += 1) {
    const id = ids[i];
    if (!Number.isInteger(id) || id < 0 || id >= maxId) {
      throw new RangeError(`Token ID ${id} at index ${i} out of bounds for schema v${expectedSchema} [0, ${maxId})`);
    }
  }
}

// ---------------------------------------------------------------------------
// Deterministic 10-stage Bengali text normalizer (mirrors shobdo_norm/ bit-for-bit)
// ---------------------------------------------------------------------------

export const BN_NUMS_0_99: readonly string[] = Object.freeze(
  (
    "শূন্য এক দুই তিন চার পাঁচ ছয় সাত আট নয় দশ এগারো বারো তেরো চৌদ্দ পনেরো ষোলো সতেরো আঠারো উনিশ " +
    "বিশ একুশ বাইশ তেইশ চব্বিশ পঁচিশ ছাব্বিশ সাতাশ আটাশ উনত্রিশ ত্রিশ একত্রিশ বত্রিশ তেত্রিশ চৌত্রিশ পঁয়ত্রিশ ছত্রিশ সাঁইত্রিশ আটত্রিশ উনচল্লিশ " +
    "চল্লিশ একচল্লিশ বিয়াল্লিশ তেতাল্লিশ চুয়াল্লিশ পঁয়তাল্লিশ ছেচল্লিশ সাতচল্লিশ আটচল্লিশ উনপঞ্চাশ পঞ্চাশ একান্ন বায়ান্ন তিপ্পান্ন চুয়ান্ন পঞ্চান্ন ছাপ্পান্ন সাতান্ন আটান্ন উনষাট " +
    "ষাট একষট্টি বাষট্টি তেষট্টি চৌষট্টি পঁয়ষট্টি ছেষট্টি সাতষট্টি আটষট্টি উনসত্তর সত্তর একাত্তর বাহাত্তর তিয়াত্তর চুয়াত্তর পঁচাত্তর ছিয়াত্তর সাতাত্তর আটাত্তর উনআশি " +
    "আশি একাশি বিরাশি তিরাশি চুরাশি পঁচাশি ছিয়াশি সাতাশি আটাশি উননব্বই নব্বই একানব্বই বিরানব্বই তিরানব্বই চুরানব্বই পঁচানব্বই ছিয়ানব্বই সাতানব্বই আটানব্বই নিরানব্বই"
  ).split(" ")
);

export const TATSAMA_ORDINALS: Readonly<Record<number, string>> = Object.freeze({
  1: "প্রথম", 2: "দ্বিতীয়", 3: "তৃতীয়", 4: "চতুর্থ", 5: "পঞ্চম",
  6: "ষষ্ঠ", 7: "সপ্তম", 8: "অষ্টম", 9: "নবম", 10: "দশম",
  11: "একাদশ", 12: "দ্বাদশ", 13: "ত্রয়োদশ", 14: "চতুর্দশ", 15: "পঞ্চদশ",
  16: "ষোড়শ", 17: "সপ্তদশ", 18: "অষ্টাদশ", 19: "ঊনবিংশ", 20: "বিংশ",
});

export const DATE_ORDINALS: Readonly<Record<number, string>> = Object.freeze({
  1: "পহেলা", 2: "দোসরা", 3: "তেসরা", 4: "চৌঠা",
  5: "পাঁচই", 6: "ছয়ই", 7: "সাতই", 8: "আটই", 9: "নয়ই", 10: "দশই",
  11: "এগারোই", 12: "বারোই", 13: "তেরোই", 14: "চৌদ্দই", 15: "পনেরোই",
  16: "ষোলোই", 17: "সতেরোই", 18: "আঠারোই",
  19: "উনিশে", 20: "বিশে", 21: "একুশে", 22: "বাইশে", 23: "তেইশে",
  24: "চব্বিশে", 25: "পঁচিশে", 26: "ছাব্বিশে", 27: "সাতাশে", 28: "আটাশে",
  29: "উনত্রিশে", 30: "ত্রিশে", 31: "একত্রিশে",
});

export const MONTH_NAMES: Readonly<Record<number, string>> = Object.freeze({
  1: "জানুয়ারি", 2: "ফেব্রুয়ারি", 3: "মার্চ", 4: "এপ্রিল", 5: "মে", 6: "জুন",
  7: "জুলাই", 8: "আগস্ট", 9: "সেপ্টেম্বর", 10: "অক্টোবর", 11: "নভেম্বর", 12: "ডিসেম্বর",
});

const ALL_MONTHS: readonly string[] = [
  ...Object.values(MONTH_NAMES),
  "বৈশাখ", "জ্যৈষ্ঠ", "আষাঢ়", "শ্রাবণ", "ভাদ্র", "আশ্বিন",
  "কার্তিক", "অগ্রহায়ণ", "পৌষ", "মাঘ", "ফাল্গুন", "চৈত্র",
].sort((a, b) => b.length - a.length);

const ZWJ = "\u200d";
const ZWNJ = "\u200c";
const RY_SEQ = "র\u200d\u09cdয";
const INVISIBLE_CONTROL_RE = /[\ufeff\u200b\u200e\u200f\u202a-\u202e\u2066-\u2069]/g;

const CURRENCIES: Readonly<Record<string, readonly [string, string]>> = Object.freeze({
  "৳": ["টাকা", "পয়সা"], "Tk.": ["টাকা", "পয়সা"], "Tk": ["টাকা", "পয়সা"], "BDT": ["টাকা", "পয়সা"],
  "₹": ["রুপি", "পয়সা"], "Rs.": ["রুপি", "পয়সা"], "Rs": ["রুপি", "পয়সা"],
  "$": ["ডলার", "সেন্ট"], "USD": ["ডলার", "সেন্ট"], "€": ["ইউরো", "সেন্ট"], "£": ["পাউন্ড", "পেন্স"],
});

const UNITS: readonly (readonly [string, string])[] = [
  ["°সে", "ডিগ্রি সেলসিয়াস"], ["°C", "ডিগ্রি সেলসিয়াস"], ["°F", "ডিগ্রি ফারেনহাইট"],
  ["°ফা", "ডিগ্রি ফারেনহাইট"], ["°", "ডিগ্রি"],
  ["কি.মি.", "কিলোমিটার"], ["কিমি", "কিলোমিটার"], ["km", "কিলোমিটার"],
  ["কে.জি.", "কিলোগ্রাম"], ["কেজি", "কিলোগ্রাম"], ["kg", "কিলোগ্রাম"],
  ["মি.লি.", "মিলিলিটার"], ["মিলি", "মিলিলিটার"], ["ml", "মিলিলিটার"],
  ["সে.মি.", "সেন্টিমিটার"], ["সেমি", "সেন্টিমিটার"], ["cm", "সেন্টিমিটার"],
  ["মি.মি.", "মিলিমিটার"], ["mm", "মিলিমিটার"],
  ["টিবি", "টেরাবাইট"], ["TB", "টেরাবাইট"],
  ["জিবি", "গিগাবাইট"], ["GB", "গিগাবাইট"],
  ["এমবি", "মেগাবাইট"], ["MB", "মেগাবাইট"],
  ["কেবি", "কিলোবাইট"], ["KB", "কিলোবাইট"],
  ["মি.", "মিটার"],
];
const UNIT_MAP: Readonly<Record<string, string>> = Object.freeze(Object.fromEntries(UNITS));

const ABBREVS: readonly (readonly [string, string])[] = [
  ["খ্রি.পূ.", "খ্রিষ্টপূর্ব"], ["বি.দ্র.", "বিশেষ দ্রষ্টব্য"], ["অধ্যা.", "অধ্যাপক"],
  ["ক্যাপ্ট.", "ক্যাপ্টেন"], ["অ্যাড.", "অ্যাডভোকেট"], ["ইঞ্জি.", "ইঞ্জিনিয়ার"],
  ["ব্রি.", "ব্রিগেডিয়ার"], ["খ্রি.", "খ্রিষ্টাব্দ"], ["প্রো.", "প্রফেসর"],
  ["ডা.", "ডাক্তার"], ["মোঃ", "মোহাম্মদ"], ["মো.", "মোহাম্মদ"],
  ["লি.", "লিমিটেড"], ["পৃ.", "পৃষ্ঠা"], ["মে.", "মেজর"],
  ["নং.", "নম্বর"], ["নং", "নম্বর"], ["ড.", "ডক্টর"],
];
const ABBREV_MAP: Readonly<Record<string, string>> = Object.freeze(Object.fromEntries(ABBREVS));

const ACRONYMS_WORD: Readonly<Record<string, string>> = Object.freeze({
  COVID: "কোভিড", NASA: "নাসা", UNESCO: "ইউনেস্কো", UNICEF: "ইউনিসেফ",
  SAARC: "সার্ক", NATO: "ন্যাটো", BRAC: "ব্র্যাক", BUET: "বুয়েট",
  ASEAN: "আসিয়ান", FIFA: "ফিফা", ISRO: "ইসরো", OPEC: "ওপেক",
  LASER: "লেজার", RADAR: "রাডার", WASM: "ওয়াজম", ONNX: "অনিক্স",
});

const LATIN_LETTERS: Readonly<Record<string, string>> = Object.freeze({
  A: "এ", B: "বি", C: "সি", D: "ডি", E: "ই", F: "এফ", G: "জি", H: "এইচ", I: "আই",
  J: "জে", K: "কে", L: "এল", M: "এম", N: "এন", O: "ও", P: "পি", Q: "কিউ", R: "আর",
  S: "এস", T: "টি", U: "ইউ", V: "ভি", W: "ডব্লিউ", X: "এক্স", Y: "ওয়াই", Z: "জেড",
});

const CORE_EN_BN_WORDS: Readonly<Record<string, string>> = Object.freeze({
  office: "অফিস", meeting: "মিটিং", email: "ইমেইল", phone: "ফোন", laptop: "ল্যাপটপ",
  server: "সার্ভার", browser: "ব্রাউজার", hospital: "হাসপাতাল", doctor: "ডক্টর",
  school: "স্কুল", college: "কলেজ", university: "ইউনিভার্সিটি", bank: "ব্যাংক",
  card: "কার্ড", order: "অর্ডার", delivery: "ডেলিভারি", ticket: "টিকিট",
  project: "প্রজেক্ট", deadline: "ডেডলাইন", deploy: "ডিপ্লয়", download: "ডাউনলোড",
  upload: "আপলোড", whatsapp: "হোয়াটসঅ্যাপ", hello: "হ্যালো",
});

const LTS_DIGRAPHS: readonly (readonly [string, string])[] = [
  ["tion", "শন"], ["sion", "শন"], ["sh", "শ"], ["ch", "চ"], ["th", "থ"],
  ["ph", "ফ"], ["kh", "খ"], ["gh", "ঘ"], ["bh", "ভ"], ["dh", "ধ"],
  ["ng", "ং"], ["ck", "ক"], ["qu", "কু"], ["ee", "ই"], ["oo", "উ"],
  ["ai", "আই"], ["au", "অ"], ["ea", "ই"], ["ou", "আউ"], ["ow", "আউ"],
  ["oy", "অয়"], ["oi", "অয়"],
];
const LTS_CONS: Readonly<Record<string, string>> = Object.freeze({
  b: "ব", c: "ক", d: "ড", f: "ফ", g: "গ", h: "হ", j: "জ",
  k: "ক", l: "ল", m: "ম", n: "ন", p: "প", q: "ক", r: "র",
  s: "স", t: "ট", v: "ভ", w: "ও", x: "ক্স", y: "ই", z: "জ",
});
const LTS_VOWEL_IND: Readonly<Record<string, string>> = Object.freeze({
  a: "অ্যা", e: "এ", i: "ই", o: "ও", u: "উ",
});
const LTS_VOWEL_SIGN: Readonly<Record<string, string>> = Object.freeze({
  a: "\u09be", e: "\u09c7", i: "\u09bf", o: "\u09cb", u: "\u09c1",
});

function escRe(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

export function toAsciiDigits(s: string): string {
  return s.replace(/[০-৯]/g, (d) => String(d.charCodeAt(0) - 0x09e6));
}

export function digitsToBangla(s: string): string {
  return [...toAsciiDigits(s)]
    .filter((ch) => ch >= "0" && ch <= "9")
    .map((d) => BN_NUMS_0_99[Number(d)])
    .join(" ");
}

export function numberToBangla(n: number): string {
  if (n < 0) return `মাইনাস ${numberToBangla(-n)}`;
  if (n < 100) return BN_NUMS_0_99[n];
  let rem = n;
  const parts: string[] = [];
  const scales: readonly (readonly [number, string])[] = [
    [10_000_000, "কোটি"], [100_000, "লক্ষ"], [1_000, "হাজার"], [100, "শো"],
  ];
  for (const [unit, name] of scales) {
    if (rem >= unit) {
      const q = Math.floor(rem / unit);
      rem %= unit;
      if (unit === 100 && q < 10) parts.push(`${BN_NUMS_0_99[q]}শো`);
      else parts.push(`${numberToBangla(q)} ${name}`);
    }
  }
  if (rem > 0) parts.push(BN_NUMS_0_99[rem]);
  return parts.join(" ");
}

export function ordinalToBangla(n: number, form: "tatsama" | "date" | "tomo" = "tatsama"): string {
  if (form === "date") return DATE_ORDINALS[n] ?? `${numberToBangla(n)}শে`;
  if (form === "tatsama" && TATSAMA_ORDINALS[n]) return TATSAMA_ORDINALS[n];
  return `${numberToBangla(n)}তম`;
}

export function yearToBangla(year: number, centuryStyle = true): string {
  if (centuryStyle && year >= 1100 && year <= 1999) {
    const c = Math.floor(year / 100);
    const rem = year % 100;
    const head = `${BN_NUMS_0_99[c]}শো`;
    return rem === 0 ? head : `${head} ${BN_NUMS_0_99[rem]}`;
  }
  return numberToBangla(year);
}

export function decimalToBangla(intStr: string, fracStr: string): string {
  const iClean = toAsciiDigits(intStr).replace(/,/g, "");
  const fClean = toAsciiDigits(fracStr);
  const iWord = iClean ? numberToBangla(Number(iClean)) : "শূন্য";
  return `${iWord} দশমিক ${digitsToBangla(fClean)}`;
}

export function spellAcronym(token: string): string {
  return [...token]
    .filter((ch) => /[A-Za-z]/.test(ch))
    .map((ch) => LATIN_LETTERS[ch.toUpperCase()] ?? ch)
    .join(" ");
}

export function latinToBanglaLts(word: string): string {
  const w = word.toLowerCase();
  if (!w) return "";
  const out: string[] = [];
  let i = 0;
  let lastIsCons = false;
  while (i < w.length) {
    let matched = false;
    for (const [dg, bn] of LTS_DIGRAPHS) {
      if (w.startsWith(dg, i)) {
        if ((dg === "ee" || dg === "oo" || dg === "ea") && lastIsCons) {
          out.push(dg !== "oo" ? "\u09bf" : "\u09c1");
          lastIsCons = false;
        } else {
          out.push(bn);
          lastIsCons = ["sh", "ch", "th", "ph", "kh", "gh", "bh", "dh", "ck"].includes(dg);
        }
        i += dg.length;
        matched = true;
        break;
      }
    }
    if (matched) continue;
    const ch = w[i];
    if (LTS_VOWEL_IND[ch]) {
      if (ch === "e" && i === w.length - 1 && w.length > 2) {
        i += 1;
        lastIsCons = false;
        continue;
      }
      out.push(lastIsCons ? LTS_VOWEL_SIGN[ch] : LTS_VOWEL_IND[ch]);
      lastIsCons = false;
    } else if (LTS_CONS[ch]) {
      const cBn = ch === "c" && i + 1 < w.length && "eiy".includes(w[i + 1]) ? "স" : LTS_CONS[ch];
      out.push(cBn);
      lastIsCons = !["w", "y", "x"].includes(ch);
    }
    i += 1;
  }
  return out.join("") || spellAcronym(word);
}

export function expandLatinToken(tok: string): string {
  if (ACRONYMS_WORD[tok]) return ACRONYMS_WORD[tok];
  if (/^[A-Z]{2,6}$/.test(tok)) return spellAcronym(tok);
  const low = tok.toLowerCase();
  if (CORE_EN_BN_WORDS[low]) return CORE_EN_BN_WORDS[low];
  if (low.endsWith("s") && low.length > 3 && CORE_EN_BN_WORDS[low.slice(0, -1)]) {
    return `${CORE_EN_BN_WORDS[low.slice(0, -1)]}স`;
  }
  if (tok.length === 1) return LATIN_LETTERS[tok.toUpperCase()] ?? tok;
  return latinToBanglaLts(tok);
}

function expandCurrency(sym: string, intPart: string, fracPart: string | null, scale: string | null): string {
  const [major, minor] = CURRENCIES[sym];
  if (scale) {
    const num = fracPart
      ? decimalToBangla(intPart, fracPart)
      : numberToBangla(Number(toAsciiDigits(intPart).replace(/,/g, "")));
    return `${num} ${scale} ${major}`;
  }
  const iVal = Number(toAsciiDigits(intPart).replace(/,/g, ""));
  if (!fracPart) return `${numberToBangla(iVal)} ${major}`;
  const fAscii = toAsciiDigits(fracPart);
  if (fAscii.length <= 2) {
    const fVal = Number(fAscii.padEnd(2, "0"));
    if (fVal === 0) return `${numberToBangla(iVal)} ${major}`;
    return `${numberToBangla(iVal)} ${major} ${numberToBangla(fVal)} ${minor}`;
  }
  return `${decimalToBangla(intPart, fracPart)} ${major}`;
}

const D = "[০-৯0-9]";
const DGROUP = "[০-৯0-9]+(?:,[০-৯0-9]+)*";
const NEG_BOUNDARY = "(?<![^\\s(\\[{])";
const PHONE_BD_RE = new RegExp(`(?<![০-৯0-9])(\\+?(?:৮৮|88))?(?:০১|01)[৩-৯3-9]${D}{2}[-\\s]?${D}{6}(?![০-৯0-9])`, "g");
const PHONE_INTL_RE = new RegExp(`(?<!\\S)\\+(${D}{1,3})[-\\s]?(${D}{3,5})[-\\s]?(${D}{4,8})(?![০-৯0-9])`, "g");
const PHONE_ZERO_LONG_RE = new RegExp(`(?<![০-৯0-9])(?:০|0)${D}{9,14}(?![০-৯0-9])`, "g");
const CURR_PREFIX_RE = new RegExp(`(${NEG_BOUNDARY}-)?(৳|₹|\\$|€|£|Tk\\.|Tk|BDT|Rs\\.|Rs|USD)\\s*(${DGROUP})(?:\\.(${D}+))?(?:\\s*(কোটি|লক্ষ|লাখ|হাজার|মিলিয়ন|বিলিয়ন))?`, "g");
const CURR_POSTFIX_RE = new RegExp(`(${NEG_BOUNDARY}-)?(${DGROUP})(?:\\.(${D}+))?\\s*(৳|BDT|USD)(?!\\w)`, "g");
const TIME_RE = new RegExp(`(?<![০-৯0-9])(${D}{1,2}):(${D}{2})(?::(${D}{2}))?(?:\\s*(AM|PM|am|pm))?(?![০-৯0-9A-Za-z])`, "g");
const DATE_ISO_RE = new RegExp(`(?<![০-৯0-9])(?<![০-৯0-9][/-])(${D}{4})([/-])(${D}{1,2})\\2(${D}{1,2})(?![০-৯0-9]|[/-][০-৯0-9])`, "g");
const DATE_NUM_RE = new RegExp(`(?<![০-৯0-9])(${D}{1,2})[/-](${D}{1,2})[/-](${D}{4})(?![০-৯0-9])`, "g");
const DATE_ORD_RE = new RegExp(`(?<![০-৯0-9])(${D}{1,2})(লা|রা|ঠা|ই|শে)(?=\\s|$|[।|,?!])`, "g");
const YEAR_AFTER_MONTH_RE = new RegExp(`(${ALL_MONTHS.map(escRe).join("|")})\\s+(${D}{4})(?![০-৯0-9])`, "g");
const YEAR_BEFORE_SAL_RE = new RegExp(`(?<![০-৯0-9])(${D}{4})\\s+(সাল|সালে|সালের|খ্রি\\.|খ্রিষ্টাব্দ)`, "g");
const PCT_RE = new RegExp(`(${NEG_BOUNDARY}-)?(${DGROUP}(?:\\.${D}+)?)\\s*%`, "g");
const RANGE_RE = new RegExp(`(?<![০-৯0-9+A-Za-z])(${D}+)[-\u2013](${D}+)(?![০-৯0-9A-Za-z])`, "g");
const UNIT_RE = new RegExp(`(${DGROUP}(?:\\.${D}+)?)\\s*(${UNITS.map(([k]) => escRe(k)).join("|")})(?![A-Za-z\\u0980-\\u09FF])`, "g");
const ABBREV_RE = new RegExp(`(?<![\\u0980-\\u09FF])(${ABBREVS.map(([k]) => escRe(k)).join("|")})(?=\\s|$|[।|,?!])`, "g");
const DECIMAL_RE = new RegExp(`(${NEG_BOUNDARY}-)?(?<![০-৯0-9])(${DGROUP})\\.(${D}+)(?![০-৯0-9])`, "g");
const FRACTION_RE = new RegExp(`(${NEG_BOUNDARY}-)?(?<![০-৯0-9])(${D}+)\\/(${D}+)(?![০-৯0-9])`, "g");
const TATSAMA_ORD_RE = new RegExp(`(?<![০-৯0-9])(${D}{1,2})(ম|য়|র্থ|ষ্ঠ|শ)(?=\\s|$|[।|,?!])`, "g");
const TOMO_ORD_RE = new RegExp(`(?<![০-৯0-9])(${D}+)তম(?=\\s|$|[।|,?!])`, "g");
const NEG_NUM_RE = new RegExp(`${NEG_BOUNDARY}-(${DGROUP})(?=\\s|$|[।|,?!)\\]}])`, "g");
const CARDINAL_RE = new RegExp(`(?<![০-৯0-9])(${DGROUP})(?![০-৯0-9])`, "g");
const DOTTED_ACRONYM_RE = /\b(?:[A-Za-z]\.){2,6}/g;
const LATIN_BN_HYPHEN_RE = /\b([A-Za-z]{2,})-([\u0980-\u09FF]+)/g;
const ALNUM_SPLIT_RE = /(?<![A-Za-z০-৯0-9])([A-Za-z]+)-?([0-9০-৯]+)(?![A-Za-z০-৯0-9])|(?<![A-Za-z০-৯0-9])([0-9০-৯]+)-?([A-Za-z]+)(?![A-Za-z০-৯0-9])/g;
const LATIN_TOKEN_RE = /\b[A-Za-z]+\b/g;

/** Run the 10-stage deterministic Bengali text normalization pipeline (mirrors shobdo_norm.normalize_text). */
export function normalizeText(text: string, options: NormalizationOptions = {}): string {
  const expandLatin = options.expandLatin ?? true;
  const yearCenturyStyle = options.yearCenturyStyle ?? true;

  // Stage 1: Unicode NFC, invisible/bidi control stripping, nukta recomposition, double danda, and ZWJ/ZWNJ sanitization preserving র‍্য
  let out = canonicalBanglaNfc(String(text ?? "").replace(INVISIBLE_CONTROL_RE, ""));
  out = out.replace(/।।/g, "॥").replace(/\|\|/g, "॥");
  if (out.includes(ZWJ) || out.includes(ZWNJ)) {
    out = out.replaceAll(RY_SEQ, "\uE000").replaceAll(ZWJ, "").replaceAll(ZWNJ, "").replaceAll("\uE000", RY_SEQ);
  }

  // Stage 2: Phone numbers
  const phoneSub = (m: string): string => (m.startsWith("+") ? "প্লাস " : "") + digitsToBangla(m);
  out = out.replace(PHONE_BD_RE, phoneSub);
  out = out.replace(PHONE_INTL_RE, phoneSub);
  out = out.replace(PHONE_ZERO_LONG_RE, phoneSub);

  // Stage 3: Currency
  out = out.replace(
    CURR_PREFIX_RE,
    (_m: string, neg: string | undefined, sym: string, intPart: string, fracPart?: string, scale?: string) =>
      `${neg ? "মাইনাস " : ""}${expandCurrency(sym, intPart, fracPart ?? null, scale ?? null)}`
  );
  out = out.replace(
    CURR_POSTFIX_RE,
    (_m: string, neg: string | undefined, intPart: string, fracPart: string | undefined, sym: string) =>
      `${neg ? "মাইনাস " : ""}${expandCurrency(sym, intPart, fracPart ?? null, null)}`
  );

  // Stage 4: Times, dates, and years
  out = out.replace(
    TIME_RE,
    (_m: string, h: string, min: string, sec?: string, ampm?: string) => {
      const hh = Number(toAsciiDigits(h));
      const mm = Number(toAsciiDigits(min));
      const parts = [`${numberToBangla(hh)}টা`];
      if (mm > 0) parts.push(numberToBangla(mm));
      if (sec) {
        const ss = Number(toAsciiDigits(sec));
        if (ss > 0) parts.push(`${numberToBangla(ss)} সেকেন্ড`);
      }
      if (ampm) parts.push(ampm.toUpperCase() === "AM" ? "এ এম" : "পি এম");
      return parts.join(" ");
    }
  );
  out = out.replace(DATE_ISO_RE, (m: string, y: string, _sep: string, mo: string, d: string) => {
    const yyyy = Number(toAsciiDigits(y));
    const mm = Number(toAsciiDigits(mo));
    const dd = Number(toAsciiDigits(d));
    if (yyyy < 1000 || yyyy > 2999 || mm < 1 || mm > 12 || dd < 1 || dd > 31) return m;
    return `${ordinalToBangla(dd, "date")} ${MONTH_NAMES[mm]} ${yearToBangla(yyyy, yearCenturyStyle)}`;
  });
  out = out.replace(DATE_NUM_RE, (m: string, d: string, mo: string, y: string) => {
    const dd = Number(toAsciiDigits(d));
    const mm = Number(toAsciiDigits(mo));
    const yyyy = Number(toAsciiDigits(y));
    if (dd < 1 || dd > 31 || mm < 1 || mm > 12) return m;
    return `${ordinalToBangla(dd, "date")} ${MONTH_NAMES[mm]} ${yearToBangla(yyyy, yearCenturyStyle)}`;
  });
  out = out.replace(DATE_ORD_RE, (m: string, d: string) => {
    const dd = Number(toAsciiDigits(d));
    if (dd < 1 || dd > 31) return m;
    return ordinalToBangla(dd, "date");
  });
  out = out.replace(YEAR_AFTER_MONTH_RE, (m: string, mon: string, y: string) => {
    const yyyy = Number(toAsciiDigits(y));
    if (yyyy < 1000 || yyyy > 2199) return m;
    return `${mon} ${yearToBangla(yyyy, yearCenturyStyle)}`;
  });
  out = out.replace(YEAR_BEFORE_SAL_RE, (m: string, y: string, suf: string) => {
    const yyyy = Number(toAsciiDigits(y));
    if (yyyy < 1000 || yyyy > 2199) return m;
    return `${yearToBangla(yyyy, yearCenturyStyle)} ${suf}`;
  });

  // Stage 5: Percentages & numeric ranges
  out = out.replace(PCT_RE, (_m: string, neg: string | undefined, raw: string) => {
    const prefix = neg ? "মাইনাস " : "";
    if (raw.includes(".")) {
      const [a, b] = raw.split(".");
      return `${prefix}${decimalToBangla(a, b)} শতাংশ`;
    }
    return `${prefix}${numberToBangla(Number(toAsciiDigits(raw).replace(/,/g, "")))} শতাংশ`;
  });
  out = out.replace(
    RANGE_RE,
    (_m: string, a: string, b: string) =>
      `${numberToBangla(Number(toAsciiDigits(a)))} থেকে ${numberToBangla(Number(toAsciiDigits(b)))}`
  );

  // Stage 6: Units
  out = out.replace(UNIT_RE, (_m: string, num: string, u: string) => `${num} ${UNIT_MAP[u]}`);

  // Stage 7: Abbreviations
  out = out.replace(ABBREV_RE, (_m: string, ab: string) => ABBREV_MAP[ab]);

  // Stage 8: Decimals & fractions
  out = out.replace(
    DECIMAL_RE,
    (_m: string, neg: string | undefined, a: string, b: string) =>
      `${neg ? "মাইনাস " : ""}${decimalToBangla(a, b)}`
  );
  out = out.replace(
    FRACTION_RE,
    (_m: string, neg: string | undefined, a: string, b: string) =>
      `${neg ? "মাইনাস " : ""}${numberToBangla(Number(toAsciiDigits(a)))} বাই ${numberToBangla(Number(toAsciiDigits(b)))}`
  );

  // Stage 9: Ordinals & unary negatives
  out = out.replace(TATSAMA_ORD_RE, (m: string, d: string) => {
    const n = Number(toAsciiDigits(d));
    if (n < 1 || n > 20) return m;
    return ordinalToBangla(n, "tatsama");
  });
  out = out.replace(TOMO_ORD_RE, (_m: string, d: string) => `${numberToBangla(Number(toAsciiDigits(d)))}তম`);
  out = out.replace(
    NEG_NUM_RE,
    (_m: string, d: string) => `মাইনাস ${numberToBangla(Number(toAsciiDigits(d).replace(/,/g, "")))}`
  );

  // Stage 10: Bilingual Latin
  if (expandLatin) {
    out = out.replace(DOTTED_ACRONYM_RE, (m: string) => spellAcronym(m.replace(/\./g, "")));
    out = out.replace(
      LATIN_BN_HYPHEN_RE,
      (_m: string, lat: string, bn: string) => `${expandLatinToken(lat)} ${bn}`
    );
    out = out.replace(
      ALNUM_SPLIT_RE,
      (_m: string, w1?: string, n1?: string, n2?: string, w2?: string) =>
        w1 !== undefined && n1 !== undefined
          ? `${expandLatinToken(w1)} ${numberToBangla(Number(toAsciiDigits(n1)))}`
          : `${numberToBangla(Number(toAsciiDigits(n2 ?? "0")))} ${expandLatinToken(w2 ?? "")}`
    );
    out = out.replace(LATIN_TOKEN_RE, (m: string) => expandLatinToken(m));
  }

  // Remaining cardinals
  out = out.replace(CARDINAL_RE, (_m: string, raw: string) => {
    const ascii = toAsciiDigits(raw);
    const hasComma = ascii.includes(",");
    const clean = ascii.replace(/,/g, "");
    return !hasComma && clean.length > 12 ? digitsToBangla(clean) : numberToBangla(Number(clean));
  });

  return canonicalBanglaNfc(out).replace(/\s+/g, " ").trim();
}

/** Structured wrapper returning input, normalized text, and schema version. */
export function normalizeBanglaText(text: string, options: NormalizationOptions = {}): NormalizationResult {
  const input = String(text ?? "");
  return {
    input,
    normalized: normalizeText(input, options),
    schemaVersion: SHOBDO_SCHEMA_VERSION,
  };
}
