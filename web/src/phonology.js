/**
 * 1:1 JavaScript port of shobdo_voice/text.py: Standard Colloquial Bengali phonological front-end (v1 + v2.0).
 * Runs identically in Node.js (parity CI), browsers, and Web Workers (no window/document).
 * License: Apache-2.0
 */

import { normalizeText } from "./normalizer.js";
import { PHONOLOGY_V2_DATA } from "./phonology_v2_data.js";
import { pyJsonDumpsSorted, sha256HexSync } from "./shared.js";

export const PAD = "<pad>";
export const BOS = "<bos>";
export const EOS = "<eos>";
export const SP = "<sp>";
export const UNK = "<unk>";
export const DANDA = "|";
export const DOUBLE_DANDA = "||";

export const SPECIALS = [PAD, BOS, EOS, SP, UNK];
export const PUNCTUATION = [",", "?", "!", DANDA, DOUBLE_DANDA];
export const ORAL_VOWELS = ["O", "o", "a", "i", "u", "e", "E", "oi", "ou"];
export const NASAL_VOWELS = ["O~", "o~", "a~", "i~", "u~", "e~", "E~"];
export const VOWELS = [...ORAL_VOWELS, ...NASAL_VOWELS];
export const CONSONANTS = [
  "k", "g", "N", "c", "j", "w", "q", "R", "t", "d", "n",
  "p", "b", "m", "y", "r", "l", "S", "s", "h",
];
export const PHONES = [...VOWELS, ...CONSONANTS];
export const SYMBOLS_V1 = [...SPECIALS, ...PUNCTUATION, ...PHONES];
export const SYMBOLS = SYMBOLS_V1;
export const SYMBOL_TO_ID = Object.fromEntries(SYMBOLS_V1.map((s, i) => [s, i]));

export const EN_VOWELS_V2 = ["I", "U", "@", "3", "V", "A", "ai", "au", "ei"];
export const EN_CONSONANTS_V2 = ["f", "v", "T", "D", "z", "Z", "r\\", "W", "L"];
export const EXTRA_V2 = ["oi~", "ou~", "<br>"];
export const SYMBOLS_V2 = [...SYMBOLS_V1, ...EN_VOWELS_V2, ...EN_CONSONANTS_V2, ...EXTRA_V2];
export const SYMBOL_TO_ID_V2 = Object.fromEntries(SYMBOLS_V2.map((s, i) => [s, i]));

export const VOWELS_V2 = [...VOWELS, ...EN_VOWELS_V2, "oi~", "ou~"];
export const CONSONANTS_V2 = [...CONSONANTS, ...EN_CONSONANTS_V2];
export const PHONES_V2 = [...VOWELS_V2, ...CONSONANTS_V2];
export const VOWEL_SET = new Set(VOWELS);
export const VOWEL_SET_V2 = new Set(VOWELS_V2);
export const CONSONANT_SET = new Set(CONSONANTS_V2);
export const PHONE_SET = new Set(PHONES);
export const PHONE_SET_V2 = new Set(PHONES_V2);
export const NASAL_VOWEL_MAP = {
  O: "O~", o: "o~", a: "a~", i: "i~", u: "u~", e: "e~", E: "E~",
};
export const NASAL_VOWEL_MAP_V2 = { ...NASAL_VOWEL_MAP, oi: "oi~", ou: "ou~" };

const HASANTA = "\u09cd";
const NUKTA = "\u09bc";
const CHANDRABINDU = "\u0981";
const ANUSVARA = "\u0982";
const VISARGA = "\u0983";
const KHANDA_TA = "\u09ce";
const ZWJ = "\u200d";
const ZWNJ = "\u200c";
const RY_SEQ = "র" + ZWJ + HASANTA + "য";

const INDEPENDENT_VOWELS = {
  "অ": ["O"], "আ": ["a"], "ই": ["i"], "ঈ": ["i"],
  "উ": ["u"], "ঊ": ["u"], "ঋ": ["r", "i"],
  "এ": ["e"], "ঐ": ["oi"], "ও": ["o"], "ঔ": ["ou"],
};

const VOWEL_SIGNS = {
  "\u09be": ["a"], "\u09bf": ["i"], "\u09c0": ["i"],
  "\u09c1": ["u"], "\u09c2": ["u"], "\u09c3": ["r", "i"],
  "\u09c7": ["e"], "\u09c8": ["oi"], "\u09cb": ["o"],
  "\u09cc": ["ou"], "\u09d7": ["ou"],
};

const CONSONANT_MAP = {
  "ক": ["k", false], "খ": ["k", true], "গ": ["g", false], "ঘ": ["g", true], "ঙ": ["N", false],
  "চ": ["c", false], "ছ": ["c", true], "জ": ["j", false], "ঝ": ["j", true], "ঞ": ["n", false],
  "ট": ["w", false], "ঠ": ["w", true], "ড": ["q", false], "ঢ": ["q", true], "ণ": ["n", false],
  "ত": ["t", false], "থ": ["t", true], "দ": ["d", false], "ধ": ["d", true], "ন": ["n", false],
  "প": ["p", false], "ফ": ["p", true], "ব": ["b", false], "ভ": ["b", true], "ম": ["m", false],
  "য": ["j", false], "র": ["r", false], "ল": ["l", false],
  "শ": ["S", false], "ষ": ["S", false], "স": ["S", false], "হ": ["h", false],
  "\u09dc": ["R", false], "\u09dd": ["R", true], "\u09df": ["y", false],
};

function composeNukta(s) {
  return s
    .replace(/\u09a1\u09bc/g, "\u09dc")
    .replace(/\u09a2\u09bc/g, "\u09dd")
    .replace(/\u09af\u09bc/g, "\u09df");
}

const TATSAMA_PREF_1 = new Set(PHONOLOGY_V2_DATA.tatsama_prefixes_1.map(composeNukta));
const TATSAMA_PREF_2 = new Set(PHONOLOGY_V2_DATA.tatsama_prefixes_2.map(composeNukta));
const MEDIAL_O_WORDS = new Set(PHONOLOGY_V2_DATA.medial_o_words.map(composeNukta));
const COMPOUND_FIRST = [...new Set(PHONOLOGY_V2_DATA.compound_first_stems.map(composeNukta))].sort((a, b) => b.length - a.length);
const COMPOUND_SECOND = new Set(PHONOLOGY_V2_DATA.compound_second_stems.map(composeNukta));
const HOMOGRAPHS = new Set(PHONOLOGY_V2_DATA.homographs.map(composeNukta));
const LOANWORD_FINAL_CLUSTERS = new Set(PHONOLOGY_V2_DATA.loanword_final_clusters.map((c) => c.join("+")));
const V2_TO_V1_IDS = Object.fromEntries(
  Object.entries(PHONOLOGY_V2_DATA.v2_to_v1_map).map(([k, v]) => [SYMBOL_TO_ID_V2[k], v.map((s) => SYMBOL_TO_ID[s])])
);

const FINAL_O_WORDS = new Set([
  "ছোট", "বড়", "ভাল", "কাল", "কোন", "মত", "কত", "যত", "তত", "শত",
  "গত", "নত", "হত", "মৃত", "হৃত", "কৃত", "ধৃত", "সত", "দৃঢ়", "গূঢ়",
  "প্রিয়", "শ্রেয়", "নব", "যুব", "শুভ", "তব", "মম", "পর", "দর",
  "হল", "গেল", "এল", "কর", "বল", "চল", "ধর", "পড়", "শোন", "দেখ",
  "জান", "মান", "আন", "রাখ", "থাক", "ভালো", "কালো", "কোনো", "মতো",
  "বার", "তের", "চৌদ্দ", "পনের", "ষোল", "সতের", "আঠার", "উনিশ",
  "দুটো", "তিনটে", "এত", "ওত", "যেন", "কেন", "হেন", "মেন", "নিজ",
].map(composeNukta));

const MONO_RAISE_O_WORDS = new Set([
  "মন", "বন", "জন", "ধন", "ক্ষণ", "গুণ", "পুণ্য", "চোখ", "লোক", "রোগ",
  "শোক", "ভোগ", "যোগ", "বোধ", "ক্রোধ", "লোভ", "ক্ষোভ", "দোষ", "রোষ",
  "ঘোষ", "পোষ", "ভোর", "চোর", "জোর", "ডোর", "মোর", "তোর", "ঘোর",
  "ছোট", "বড়", "কোন", "হল", "মতো", "মত", "কত", "যত", "তত", "এত",
].map(composeNukta));

const LOWER_AE_PREFIXES = [
  "এক", "এখন", "এমন", "এত", "এলাকা", "একা", "একে", "একটা", "একটি", "একজন",
  "কেন", "যেন", "হেন", "দেখা", "দেখে", "খেলা", "খেলে", "লেখা", "লেখে",
  "বেলা", "মেলা", "ফেলা", "চেনা", "চেনে", "গেল", "গেলা", "ভেলা", "ঠেলা",
  "কেমন", "যেমন", "তেমন", "সেমন", "বেশি", "বেশ", "নেতা", "নেওয়া", "দেওয়া",
  "হেলা", "সেকেলে", "এবার", "এভাবে", "এখানে", "এখনো", "এখনই", "একদম",
].map(composeNukta);

const M_PHALA_KEEP_M = new Set(["ক", "গ", "ঙ", "ট", "ণ", "ন", "ম", "ল"]);
const B_PHALA_KEEP_B = new Set(["গ", "ম", "ব"]);
const S_DENTAL_FOLLOW = new Set(["ত", "থ", "ন", "র", "ল"]);
const S_STOP_FOLLOW = new Set(["ট", "ঠ", "প", "ফ", "ক", "খ"]);

const MARKS_TO_TOKEN = {
  "।": DANDA, "|": DANDA, ".": DANDA, "॥": DOUBLE_DANDA,
  ",": ",", ";": ",", ":": ",", "…": ",", "\u2013": ",", "\u2014": ",", "-": ",",
  "?": "?", "!": "!",
};

const BN_NUMS_0_99 = [
  "শূন্য", "এক", "দুই", "তিন", "চার", "পাঁচ", "ছয়", "সাত", "আট", "নয়",
  "দশ", "এগারো", "বারো", "তেরো", "চৌদ্দ", "পনেরো", "ষোলো", "সতেরো", "আঠারো", "উনিশ",
  "বিশ", "একুশ", "বাইশ", "তেইশ", "চব্বিশ", "পঁচিশ", "ছাব্বিশ", "সাতাশ", "আটাশ", "উনত্রিশ",
  "ত্রিশ", "একত্রিশ", "বত্রিশ", "তেত্রিশ", "চৌত্রিশ", "পঁয়ত্রিশ", "ছত্রিশ", "সাঁইত্রিশ", "আটত্রিশ", "উনচল্লিশ",
  "চল্লিশ", "একচল্লিশ", "বিয়াল্লিশ", "তেতাল্লিশ", "চুয়াল্লিশ", "পঁয়তাল্লিশ", "ছেচল্লিশ", "সাতচল্লিশ", "আটচল্লিশ", "উনপঞ্চাশ",
  "পঞ্চাশ", "একান্ন", "বায়ান্ন", "তিপ্পান্ন", "চুয়ান্ন", "পঞ্চান্ন", "ছাপ্পান্ন", "সাতান্ন", "আটান্ন", "উনষাট",
  "ষাট", "একষট্টি", "বাষট্টি", "তেষট্টি", "চৌষট্টি", "পঁয়ষট্টি", "ছেষট্টি", "সাতষট্টি", "আটষট্টি", "উনসত্তর",
  "সত্তর", "একাত্তর", "বাহাত্তর", "তিয়াত্তর", "চুয়াত্তর", "পঁচাত্তর", "ছিয়াত্তর", "সাতাত্তর", "আটাত্তর", "উনআশি",
  "আশি", "একাশি", "বিরাশি", "তিরাশি", "চুরাশি", "পঁচাশি", "ছিয়াশি", "সাতাশি", "আটাশি", "উননব্বই",
  "নব্বই", "একানব্বই", "বিরানব্বই", "তিরানব্বই", "চুরানব্বই", "পঁচানব্বই", "ছিয়ানব্বই", "সাতানব্বই", "আটানব্বই", "নিরানব্বই",
];

export function numberToBangla(n) {
  if (n < 0) return "মাইনাস " + numberToBangla(-n);
  if (n < 100) return BN_NUMS_0_99[n];
  const parts = [];
  for (const [unit, name] of [[10000000, "কোটি"], [100000, "লক্ষ"], [1000, "হাজার"], [100, "শো"]]) {
    if (n >= unit) {
      const q = Math.floor(n / unit);
      n = n % unit;
      if (unit === 100) {
        parts.push(q < 10 ? BN_NUMS_0_99[q] + "শো" : numberToBangla(q) + " " + name);
      } else {
        parts.push(numberToBangla(q) + " " + name);
      }
    }
  }
  if (n > 0) parts.push(BN_NUMS_0_99[n]);
  return parts.join(" ");
}

export function normalizeBangla(text) {
  let out = composeNukta(text.normalize("NFC"));
  out = out.replace(/।।/g, "॥").replace(/\|\|/g, "॥");
  out = out.replaceAll(RY_SEQ, "\uE000");
  out = out.replace(new RegExp(`[${ZWJ}${ZWNJ}]`, "g"), "");
  out = out.replace(/\uE000/g, RY_SEQ);
  out = out.replace(/[০-৯0-9]+/g, (m) => {
    const ascii = m.replace(/[০-৯]/g, (d) => String(d.charCodeAt(0) - 0x09e6));
    if (ascii.length > 9) return [...ascii].map((d) => BN_NUMS_0_99[Number(d)]).join(" ");
    return numberToBangla(Number(ascii));
  });
  out = composeNukta(out);
  out = out.replace(/['"`´‘’‚‛“”„‟«»‹›()[\]{}]/g, "");
  return out.replace(/\s+/g, " ").trim();
}

export function validateSchemaIds(ids, expectedSchema = 1) {
  const limit = expectedSchema === 1 ? SYMBOLS_V1.length : SYMBOLS_V2.length;
  for (const tid of ids) {
    if (tid < 0 || tid >= limit) {
      if (expectedSchema === 1 && tid < SYMBOLS_V2.length) {
        throw new Error("Checkpoint expects schema=1 (46 symbols); pass schema=1 or projectV2ToV1()");
      }
      throw new Error(`Token ID ${tid} out of range for schema=${expectedSchema} (vocab=${limit})`);
    }
  }
}

export function projectV2ToV1(ids) {
  const out = [];
  for (const tid of ids) {
    if (tid >= 0 && tid < SYMBOLS_V1.length) out.push(tid);
    else if (V2_TO_V1_IDS[tid]) out.push(...V2_TO_V1_IDS[tid]);
    else throw new Error(`Unknown schema=2 token ID: ${tid}`);
  }
  return out;
}

function segmentAksharas(word) {
  const units = [];
  const unknown = [];
  let i = 0;
  const n = word.length;

  while (i < n) {
    const ch = word[i];
    if (word.startsWith(RY_SEQ, i)) {
      const start = i;
      i += 4;
      let vowelSign = null;
      let nasal = false;
      if (i < n && VOWEL_SIGNS[word[i]]) { vowelSign = word[i]; i++; }
      if (i < n && word[i] === CHANDRABINDU) { nasal = true; i++; }
      units.push({ kind: "C", consonants: ["র", "য"], vowelSign, hasantaEnd: false, nasal, rySpecial: true, raw: word.slice(start, i) });
      continue;
    }
    if (INDEPENDENT_VOWELS[ch]) {
      const start = i;
      i++;
      let nasal = false;
      if (i < n && word[i] === CHANDRABINDU) { nasal = true; i++; }
      units.push({ kind: "V", letter: ch, consonants: [], vowelSign: null, hasantaEnd: false, nasal, rySpecial: false, raw: word.slice(start, i) });
      continue;
    }
    if (CONSONANT_MAP[ch]) {
      const start = i;
      const cons = [ch];
      i++;
      let hasantaEnd = false;
      while (i < n && word[i] === HASANTA) {
        if (i + 1 < n && CONSONANT_MAP[word[i + 1]]) {
          cons.push(word[i + 1]);
          i += 2;
        } else {
          hasantaEnd = true;
          i++;
          break;
        }
      }
      let vowelSign = null;
      if (!hasantaEnd && i < n && VOWEL_SIGNS[word[i]]) { vowelSign = word[i]; i++; }
      let nasal = false;
      if (i < n && word[i] === CHANDRABINDU) { nasal = true; i++; }
      if (i < n && word[i] === NUKTA) { i++; }
      units.push({ kind: "C", consonants: cons, vowelSign, hasantaEnd, nasal, rySpecial: false, raw: word.slice(start, i) });
      continue;
    }
    if (ch === KHANDA_TA) { units.push({ kind: "K", consonants: [], vowelSign: null, hasantaEnd: true, nasal: false, rySpecial: false, raw: ch }); i++; continue; }
    if (ch === ANUSVARA) { units.push({ kind: "M", consonants: [], vowelSign: null, hasantaEnd: true, nasal: false, rySpecial: false, raw: ch }); i++; continue; }
    if (ch === VISARGA) { units.push({ kind: "H", consonants: [], vowelSign: null, hasantaEnd: true, nasal: false, rySpecial: false, raw: ch }); i++; continue; }
    if (ch === CHANDRABINDU) { if (units.length) units[units.length - 1].nasal = true; i++; continue; }
    if (ch === ZWJ || ch === ZWNJ || ch === NUKTA || ch === "\u09f7" || ch === "\u09fa") { i++; continue; }
    const cp = String.fromCodePoint(word.codePointAt(i));
    unknown.push(cp);
    units.push({ kind: "U", consonants: [], vowelSign: null, hasantaEnd: false, nasal: false, rySpecial: false, raw: cp });
    i += cp.length;
  }
  return { units, unknown };
}

function emitSingleCons(letter, schema, loanS) {
  if (schema === 2 && letter === "ফ") return ["f"];
  if (loanS && letter === "স") return ["s"];
  const [base, asp] = CONSONANT_MAP[letter];
  return asp ? [base, "h"] : [base];
}

function emitCons(letter, nextLetter = null, sContext = true, schema = 1, loanS = false) {
  if (!nextLetter && !sContext) {
    const [base, asp] = CONSONANT_MAP[letter];
    return asp ? [base, "h"] : [base];
  }
  let [base, asp] = CONSONANT_MAP[letter];
  if (sContext && nextLetter) {
    if (((letter === "স" || letter === "শ") && S_DENTAL_FOLLOW.has(nextLetter)) || (letter === "স" && S_STOP_FOLLOW.has(nextLetter))) {
      return ["s"];
    }
    if (asp && nextLetter !== "র" && nextLetter !== "ল") {
      return [schema === 2 && letter === "ফ" ? "f" : base];
    }
  }
  return emitSingleCons(letter, schema, loanS);
}

function nasalizeLastVowel(arr, schema = 1) {
  const nmap = schema === 2 ? NASAL_VOWEL_MAP_V2 : NASAL_VOWEL_MAP;
  for (let i = arr.length - 1; i >= 0; i--) {
    if (nmap[arr[i]]) {
      arr[i] = nmap[arr[i]];
      return true;
    }
  }
  return false;
}

function unitHasHighVowel(u) {
  if (!u) return false;
  if (u.kind === "V") return ["ই", "ঈ", "উ", "ঊ", "ঋ"].includes(u.letter);
  if (u.kind === "C") return ["\u09bf", "\u09c0", "\u09c1", "\u09c2", "\u09c3"].includes(u.vowelSign);
  return false;
}

function unitHasKshaOrGya(u) {
  if (!u || u.kind !== "C" || u.consonants.length < 2) return false;
  const [c0, c1] = u.consonants;
  return (c0 === "ক" && c1 === "ষ") || (c0 === "জ" && c1 === "ঞ");
}

function splitCompound(word) {
  if (word.length < 4) return null;
  for (const first of COMPOUND_FIRST) {
    if (word.length > first.length + 1 && word.startsWith(first)) {
      const rest = word.slice(first.length);
      if (COMPOUND_SECOND.has(rest)) return [first, rest];
    }
  }
  return null;
}

function isLoanwordWord(word, units) {
  if (word.includes("\u09cdয\u09be") || word.includes(RY_SEQ)) return true;
  const hasPha = units.some((u) => u.kind === "C" && u.consonants.includes("ফ"));
  if (hasPha && units.some((u) => u.kind === "C" && u.consonants.length === 1 && u.consonants[0] === "স")) return true;
  const lastU = units.length ? units[units.length - 1] : null;
  if (lastU && lastU.kind === "C" && lastU.consonants.length >= 2) {
    const lc = lastU.consonants;
    if (["ট", "ঠ", "ড", "ঢ"].includes(lc[lc.length - 1]) || LOANWORD_FINAL_CLUSTERS.has(lc.join("+"))) return true;
  }
  return false;
}

function isLoanwordFinalCluster(cons, word) {
  if (cons.length < 2) return false;
  if (["ট", "ঠ", "ড", "ঢ"].includes(cons[cons.length - 1])) return true;
  if (LOANWORD_FINAL_CLUSTERS.has(cons.join("+"))) return true;
  if (cons.length === 2 && cons[0] === "ঙ" && cons[1] === "ক" && word.includes("\u09cdয\u09be")) return true;
  return false;
}

function tatsamaPrefixBlocksDeletion(units, idx) {
  if (units.length < 4) return false;
  if (idx === 1) {
    const u0 = units[0].raw;
    const u01 = units[0].raw + units[1].raw;
    if (TATSAMA_PREF_2.has(u01) || TATSAMA_PREF_1.has(u0)) return true;
  } else if (idx === 2) {
    const u01 = units[0].raw + units[1].raw;
    if (TATSAMA_PREF_2.has(u01)) return true;
  }
  return false;
}

function analyzeStem(word, mode = "phonological", trace = null, { rules = "v2", schema = 1 } = {}) {
  const { units, unknown } = segmentAksharas(word);
  if (!units.length) return { phones: [], weights: [], unknown };

  const isPhon = mode === "phonological";
  const isV2 = rules === "v2" && isPhon;
  const loanWord = isV2 ? isLoanwordWord(word, units) : false;
  const vset = schema === 2 ? VOWEL_SET_V2 : VOWEL_SET;

  const phones = [];
  const vowelRecords = [];
  const nUnits = units.length;
  const isFinalOExc = FINAL_O_WORDS.has(word);
  const isMonoRaise = MONO_RAISE_O_WORDS.has(word);
  const isLowerAeWord = LOWER_AE_PREFIXES.some((p) => word === p || (p.length >= 3 && word.startsWith(p)));
  let prevDropped = false;

  for (let idx = 0; idx < nUnits; idx++) {
    const u = units[idx];
    const isFirst = idx === 0;
    const isLast = idx === nUnits - 1;
    const nextU = idx + 1 < nUnits ? units[idx + 1] : null;
    const prevU = idx > 0 ? units[idx - 1] : null;

    if (u.kind === "U") { phones.push(UNK); prevDropped = false; continue; }
    if (u.kind === "K") {
      phones.push("t"); prevDropped = false;
      if (trace) trace.push({ unit: u.raw, rule: "khanda_ta", detail: "ৎ -> coda /t/ (no schwa)" });
      continue;
    }
    if (u.kind === "M") { phones.push("N"); prevDropped = false; continue; }
    if (u.kind === "H") {
      prevDropped = false;
      if (isPhon && nextU && nextU.kind === "C" && nextU.consonants.length) {
        const [base] = CONSONANT_MAP[nextU.consonants[0]];
        phones.push(base);
        if (trace) trace.push({ unit: u.raw, rule: "visarga_gemination", detail: `ঃ geminates following /${base}/` });
      } else {
        phones.push("h");
      }
      continue;
    }
    if (u.kind === "V") {
      prevDropped = false;
      let vSeq = [...INDEPENDENT_VOWELS[u.letter]];
      let vOrigin = "ind_v";
      const isEncliticV = isLast && !isFirst && (u.letter === "ই" || u.letter === "ও");
      if (isPhon) {
        if (u.letter === "অ" && ((nextU && (unitHasHighVowel(nextU) || unitHasKshaOrGya(nextU))) || isMonoRaise)) {
          vSeq = ["o"];
          if (trace) trace.push({ unit: u.raw, rule: "vowel_harmony", detail: "অ -> /o/ before high vowel or ক্ষ/জ্ঞ" });
        } else if (u.letter === "এ" && isFirst && isLowerAeWord && !unitHasHighVowel(nextU)) {
          vSeq = ["E"];
          vOrigin = "ae_lower";
          if (trace) trace.push({ unit: u.raw, rule: "ae_lowering", detail: "এ -> /æ/ (open front lowering)" });
        }
      }
      if (u.nasal) nasalizeLastVowel(vSeq, schema);
      for (const p of vSeq) {
        phones.push(p);
        if (vset.has(p)) {
          const closed = Boolean((nextU && (nextU.kind === "K" || nextU.kind === "M")) || (nextU && nextU.kind === "C" && nextU.consonants.length >= 2));
          vowelRecords.push([phones.length - 1, closed, vOrigin, idx, isEncliticV]);
        }
      }
      continue;
    }

    const cons = u.consonants;
    let vsign = u.vowelSign;
    let nasal = u.nasal;
    let geminatedPrevNasal = false;
    let forceAe = false;
    let emittedCons = [];
    const isIyaFinal = isV2 && isLast && !isFirst && cons.length === 1 && cons[0] === "\u09df" &&
      vsign === null && !u.hasantaEnd && prevU && prevU.kind === "C" && prevU.vowelSign === "\u09c0";

    if (mode === "naive") {
      for (let ci = 0; ci < cons.length; ci++) {
        emittedCons.push(...emitCons(cons[ci], cons[ci + 1] || null, false, 1, false));
      }
    } else if (
      cons.length === 1 && cons[0] === "\u09df" && (vsign !== null || isIyaFinal) && phones.length > 0 && vset.has(phones[phones.length - 1])
    ) {
      if (trace) trace.push({ unit: u.raw, rule: "intervocalic_y_hiatus", detail: "silent intervocalic orthographic য় glide" });
    } else if (cons.length === 1) {
      const loanS = isV2 && cons[0] === "স" && loanWord && (isLast || isFirst || !nextU);
      emittedCons = emitSingleCons(cons[0], schema, loanS);
    } else if (u.rySpecial) {
      emittedCons = ["r", "y"];
      if (vsign === null || vsign === "\u09be") forceAe = true;
      if (trace) trace.push({ unit: u.raw, rule: "ry_cluster", detail: "র‍্য -> /r y æ/" });
    } else if (cons.length === 2 && cons[0] === "ক" && cons[1] === "ষ") {
      emittedCons = isFirst ? ["k", "h"] : ["k", "k", "h"];
      if (trace) trace.push({ unit: u.raw, rule: isFirst ? "ksha_initial" : "ksha_medial", detail: isFirst ? "initial ক্ষ -> /kʰ/" : "medial ক্ষ -> geminate /kkʰ/" });
    } else if (cons.length === 3 && cons[0] === "ক" && cons[1] === "ষ" && cons[2] === "ম") {
      emittedCons = ["k", "k", "h"];
      nasal = true;
      if (trace) trace.push({ unit: u.raw, rule: "kshma", detail: "ক্ষ্ম -> /kkʰ/ + nasalization" });
    } else if (cons.length === 3 && cons[0] === "ক" && cons[1] === "ষ" && cons[2] === "য") {
      emittedCons = ["k", "k", "h"];
      if (trace) trace.push({ unit: u.raw, rule: "kshya", detail: "ক্ষ্য -> /kkʰ/" });
    } else if (cons.length === 2 && cons[0] === "জ" && cons[1] === "ঞ") {
      emittedCons = isFirst ? ["g"] : ["g", "g"];
      if (isFirst && vsign === "\u09be") forceAe = true;
      nasal = true;
      if (trace) trace.push({ unit: u.raw, rule: isFirst ? "gya_initial" : "gya_medial", detail: isFirst ? "initial জ্ঞ -> /gæ̃/" : "medial জ্ঞ -> geminate /gg/ + nasalization" });
    } else if (cons.length === 2 && cons[0] === "হ" && cons[1] === "ম") {
      emittedCons = ["m", "m", "h"];
      if (trace) trace.push({ unit: u.raw, rule: "hma", detail: "হ্ম -> /mmʰ/" });
    } else if (cons.length === 2 && cons[0] === "হ" && cons[1] === "য") {
      if (isFirst) {
        emittedCons = ["h"];
        if (vsign === null || vsign === "\u09be") forceAe = true;
        if (trace) trace.push({ unit: u.raw, rule: "hya_initial", detail: "initial হ্য -> /hæ/" });
      } else {
        emittedCons = ["j", "j", "h"];
        if (trace) trace.push({ unit: u.raw, rule: "hya", detail: "হ্য -> /dʒdʒʰ/" });
      }
    } else if (cons.length === 2 && cons[0] === "হ" && (cons[1] === "ন" || cons[1] === "ণ")) {
      emittedCons = ["n", "n", "h"];
      if (trace) trace.push({ unit: u.raw, rule: "hna", detail: `হ\u09cd${cons[1]} -> /nnʰ/` });
    } else if (cons.length === 2 && cons[0] === "হ" && cons[1] === "ল") {
      emittedCons = ["l", "l", "h"];
      if (trace) trace.push({ unit: u.raw, rule: "hla", detail: "হ্ল -> /llʰ/" });
    } else if (cons.length === 2 && cons[0] === "ষ" && cons[1] === "ণ") {
      emittedCons = ["S", "n"];
    } else if (cons.length === 2 && cons[1] === "য" && cons[0] !== "র") {
      const c0 = cons[0];
      if (isFirst) {
        emittedCons = emitSingleCons(c0, schema, false);
        if (vsign === null || vsign === "\u09be") {
          const canRaiseJophola = isV2 ? (vsign === null) : true;
          if (canRaiseJophola && unitHasHighVowel(nextU)) {
            vsign = "\u09c7";
            if (trace) trace.push({ unit: u.raw, rule: "jophola_initial_raised", detail: `initial ${c0}্য before high vowel -> /e/` });
          } else {
            forceAe = true;
            if (trace) trace.push({ unit: u.raw, rule: "jophola_initial_ae", detail: `initial ${c0}্য -> /æ/` });
          }
        }
      } else if (prevU && prevU.hasantaEnd) {
        emittedCons = emitSingleCons(c0, schema, false);
        if (trace) trace.push({ unit: u.raw, rule: "jophola_post_coda", detail: `post-coda ${c0}্য -> non-geminate` });
      } else {
        const [base, asp] = CONSONANT_MAP[c0];
        emittedCons = asp ? [base, base, "h"] : [base, base];
        if (trace) trace.push({ unit: u.raw, rule: "jophola_geminate", detail: `medial ${c0}্য -> geminate /${base}${base}/` });
      }
    } else if (cons.length === 2 && cons[1] === "ব" && cons[0] !== "র") {
      const c0 = cons[0];
      if (isFirst) {
        emittedCons = emitSingleCons(c0, schema, false);
        if (trace) trace.push({ unit: u.raw, rule: "bophola_initial", detail: `initial ${c0}্ব -> silent ব` });
      } else if (B_PHALA_KEEP_B.has(c0) || (c0 === "দ" && word.startsWith("উদ"))) {
        emittedCons = [...emitSingleCons(c0, schema, false), "b"];
      } else if (prevU && prevU.hasantaEnd) {
        emittedCons = emitSingleCons(c0, schema, false);
        if (trace) trace.push({ unit: u.raw, rule: "bophola_post_coda", detail: `post-coda ${c0}্ব -> non-geminate` });
      } else {
        const [base, asp] = CONSONANT_MAP[c0];
        emittedCons = asp ? [base, base, "h"] : [base, base];
        if (trace) trace.push({ unit: u.raw, rule: "bophola_geminate", detail: `medial ${c0}্ব -> geminate /${base}${base}/` });
      }
    } else if (cons.length === 2 && cons[1] === "ম" && cons[0] !== "র") {
      const c0 = cons[0];
      if (isFirst) {
        emittedCons = emitSingleCons(c0, schema, false);
        nasal = true;
        if (trace) trace.push({ unit: u.raw, rule: "mophola_initial", detail: `initial ${c0}্ম -> silent ম + nasalization` });
      } else if (M_PHALA_KEEP_M.has(c0)) {
        emittedCons = [...emitSingleCons(c0, schema, false), "m"];
      } else if (prevU && prevU.hasantaEnd) {
        emittedCons = emitSingleCons(c0, schema, false);
        nasal = true;
        if (trace) trace.push({ unit: u.raw, rule: "mophola_post_coda", detail: `post-coda ${c0}্ম -> non-geminate` });
      } else {
        const [base, asp] = CONSONANT_MAP[c0];
        emittedCons = asp ? [base, base, "h"] : [base, base];
        nasal = true;
        geminatedPrevNasal = true;
        if (trace) trace.push({ unit: u.raw, rule: "mophola_geminate", detail: `medial ${c0}্ম -> geminate /${base}${base}/ + nasalization` });
      }
    } else {
      let emitC = cons;
      if (cons.length >= 3 && (cons[cons.length - 1] === "য" || (cons[cons.length - 1] === "ব" && !B_PHALA_KEEP_B.has(cons[cons.length - 2])))) {
        if (cons[cons.length - 1] === "য" && isFirst && (vsign === null || vsign === "\u09be")) forceAe = true;
        emitC = cons.slice(0, -1);
      }
      for (let ci = 0; ci < emitC.length; ci++) {
        emittedCons.push(...emitCons(emitC[ci], emitC[ci + 1] || null, true, schema, isV2 && loanWord && emitC[ci] === "স"));
      }
    }

    phones.push(...emittedCons);

    let vSeq = [];
    let vOrigin = "vsign";
    if (u.hasantaEnd) {
      vSeq = [];
    } else if (forceAe) {
      vSeq = ["E"];
      vOrigin = "force_ae";
    } else if (vsign !== null) {
      vSeq = [...VOWEL_SIGNS[vsign]];
      if (isPhon && vsign === "\u09c7" && isFirst && isLowerAeWord && !unitHasHighVowel(nextU)) {
        vSeq = ["E"];
        vOrigin = "ae_lower";
        if (trace) trace.push({ unit: u.raw, rule: "ae_lowering", detail: "ে -> /æ/ (front-low stem)" });
      }
    } else if (!isPhon) {
      vSeq = ["O"];
      vOrigin = "inherent";
    } else {
      vOrigin = "inherent";
      let dropSchwa = false;
      let raiseO = false;
      if (isLast && !isFirst) {
        if (isIyaFinal) {
          raiseO = true;
          if (trace) trace.push({ unit: u.raw, rule: "tatsama_final_iya", detail: "kept final /o/ in -ঈয় suffix" });
        } else if (cons.length >= 2) {
          if (isV2 && isLoanwordFinalCluster(cons, word)) {
            dropSchwa = true;
            if (trace) trace.push({ unit: u.raw, rule: "loanword_cluster_final_drop", detail: `dropped final schwa on loanword cluster ${u.raw}` });
          } else {
            raiseO = true;
            if (trace) trace.push({ unit: u.raw, rule: "final_schwa_kept_conjunct", detail: "kept final /o/ after consonant cluster or visarga" });
          }
        } else if (prevU && prevU.kind === "H") {
          raiseO = true;
          if (trace) trace.push({ unit: u.raw, rule: "final_schwa_kept_conjunct", detail: "kept final /o/ after consonant cluster or visarga" });
        } else if (cons.length === 1 && cons[0] === "হ") {
          raiseO = true;
        } else if (isV2 && nUnits >= 3 && (
          (cons.length === 1 && cons[0] === "ত" && prevU && prevU.kind === "C" && (prevU.vowelSign === "\u09bf" || (prevU.consonants.length === 1 && prevU.consonants[0] === "হ" && prevU.vowelSign === null))) ||
          (cons.length === 1 && (cons[0] === "ম" || cons[0] === "র") && prevU && prevU.kind === "C" && prevU.consonants.length === 1 && prevU.consonants[0] === "ত" && prevU.vowelSign === null) ||
          (nUnits >= 4 && cons.length === 1 && cons[0] === "\u09df" && prevU && prevU.kind === "C" && prevU.consonants.length === 1 && prevU.consonants[0] === "ম" && prevU.vowelSign === null)
        )) {
          raiseO = true;
          if (trace) trace.push({ unit: u.raw, rule: "tatsama_final_o_suffix", detail: `kept final /o/ on tatsama suffix ${u.raw}` });
        } else if (isFinalOExc) {
          raiseO = true;
          if (trace) trace.push({ unit: u.raw, rule: "final_schwa_lexical", detail: `kept final /o/ in lexicalized '${word}'` });
        } else if (cons.length === 1 && cons[0] === "\u09df" && prevU && prevU.kind === "C" && prevU.vowelSign === null) {
          dropSchwa = true;
          if (trace) trace.push({ unit: u.raw, rule: "schwa_deletion_final", detail: "dropped word-final schwa after য়" });
        } else {
          dropSchwa = true;
          if (trace) trace.push({ unit: u.raw, rule: "schwa_deletion_final", detail: `অ-লোপ: dropped word-final schwa on ${u.raw}` });
        }
      } else if (
        idx === nUnits - 2 && !isFirst && cons.length === 1 && cons[0] !== "হ" &&
        (!prevU || prevU.kind !== "H") && nextU && nextU.kind === "V" && (nextU.letter === "ও" || nextU.letter === "ই")
      ) {
        dropSchwa = true;
        if (trace) trace.push({ unit: u.raw, rule: "schwa_deletion_enclitic", detail: `অ-লোপ: dropped schwa before enclitic ${nextU.letter}` });
      } else if (!isFirst && !isLast) {
        const prevHasVowel = prevU !== null && !prevU.hasantaEnd && (prevU.kind === "V" || prevU.kind === "C") && !prevDropped;
        const lastU = units[nUnits - 1];
        const isGenLocE = nextU && nextU.vowelSign === "\u09c7" && !["দ", "ক", "ছ", "ব", "ল"].includes(nextU.consonants[0]) && (
          idx === nUnits - 2 || (idx === nUnits - 3 && lastU.kind === "C" && lastU.consonants.length === 1 && lastU.consonants[0] === "র" && lastU.vowelSign === null)
        );
        if (
          cons.length === 1 && prevHasVowel && nextU && nextU.kind === "C" && nextU.consonants.length === 1 &&
          nextU.vowelSign !== null && !(isV2 && tatsamaPrefixBlocksDeletion(units, idx)) &&
          nUnits >= 3 && (
            (idx === 1 && (
              prevU.kind === "V" || prevU.vowelSign !== null || nUnits >= 4 ||
              (["\u09c7", "\u09bf", "\u09cb"].includes(nextU.vowelSign) && (
                nextU.consonants[0] === "ছ" || (["র", "ল", "\u09dc"].includes(cons[0]) && ["ত", "ব", "ল"].includes(nextU.consonants[0]))
              ))
            )) || (idx >= 2 && !isGenLocE)
          )
        ) {
          dropSchwa = true;
          if (trace) trace.push({ unit: u.raw, rule: "schwa_deletion_medial", detail: `অ-লোপ: dropped medial schwa in ${u.raw}` });
        }
      }
      if (!dropSchwa) {
        if (nextU && (unitHasHighVowel(nextU) || unitHasKshaOrGya(nextU))) {
          raiseO = true;
          if (trace) trace.push({ unit: u.raw, rule: "vowel_harmony", detail: `স্বরসঙ্গতি: ${u.raw} অ -> /o/ before high vowel/ক্ষ/জ্ঞ` });
        } else if (isFirst && cons.length >= 2 && cons[1] === "র") {
          raiseO = true;
          if (trace) trace.push({ unit: u.raw, rule: "rphola_raise_o", detail: `initial র-ফলা raises ${u.raw} অ -> /o/` });
        } else if (isFirst && isMonoRaise) {
          raiseO = true;
          if (trace) trace.push({ unit: u.raw, rule: "lexical_raise_o", detail: `raised অ -> /o/ in '${word}'` });
        } else if (isV2 && !isFirst && !isLast && (
          (nextU && (nextU.kind === "V" || (nextU.kind === "C" && nextU.vowelSign !== null))) ||
          MEDIAL_O_WORDS.has(word)
        )) {
          raiseO = true;
          if (trace) trace.push({ unit: u.raw, rule: "tatsama_medial_raise_o", detail: `retained non-initial open অ -> /o/ in ${u.raw}` });
        } else if (!isFirst && isLast) {
          raiseO = true;
        }
        vSeq = raiseO ? ["o"] : ["O"];
      }
    }
    if (isPhon && !vSeq.length && cons.length === 1 && CONSONANT_MAP[cons[0]][1] && !(isV2 && cons[0] === "ফ")) {
      phones.pop();
      if (trace) trace.push({ unit: u.raw, rule: "coda_deaspiration", detail: `coda deaspiration on ${u.raw}` });
    }
    prevDropped = !vSeq.length && !u.hasantaEnd;

    if (nasal && vSeq.length) nasalizeLastVowel(vSeq, schema);
    else if ((nasal || geminatedPrevNasal) && !vSeq.length) nasalizeLastVowel(phones, schema);

    for (const p of vSeq) {
      phones.push(p);
      if (vset.has(p)) {
        const closed = Boolean((nextU && (nextU.kind === "K" || nextU.kind === "M")) || (nextU && nextU.kind === "C" && nextU.consonants.length >= 2));
        vowelRecords.push([phones.length - 1, closed, vOrigin, idx, false]);
      }
    }
  }

  // v2 Rule 3: 2-pass syllable-level regressive vowel harmony after schwa deletion
  if (isV2 && vowelRecords.length >= 2) {
    const hasFollowingHigh = new Array(vowelRecords.length).fill(false);
    let seenHigh = false;
    for (let si = vowelRecords.length - 1; si >= 0; si--) {
      const [vIdx, , , , isEnc] = vowelRecords[si];
      hasFollowingHigh[si] = seenHigh;
      if (!isEnc && ["i", "u", "i~", "u~"].includes(phones[vIdx])) seenHigh = true;
      else if (phones[vIdx] !== "e" && phones[vIdx] !== "e~") seenHigh = false;
    }
    for (let si = vowelRecords.length - 2; si >= 0; si--) {
      const [vIdx, , origin] = vowelRecords[si];
      const [nxtIdx, , , , nxtEnc] = vowelRecords[si + 1];
      const curV = phones[vIdx];
      const nxtV = phones[nxtIdx];
      if (si === 0 && origin === "inherent" && (curV === "O" || curV === "O~")) {
        if ((!nxtEnc && ["i", "u", "i~", "u~"].includes(nxtV)) || ((nxtV === "e" || nxtV === "e~") && hasFollowingHigh[si])) {
          phones[vIdx] = curV.endsWith("~") ? "o~" : "o";
          if (trace) trace.push({ unit: word, rule: "regressive_verb_harmony", detail: "post-deletion syllable harmony O -> /o/" });
        }
      } else if (si === 0 && origin === "ae_lower" && (curV === "E" || curV === "E~") && hasFollowingHigh[si]) {
        phones[vIdx] = curV.endsWith("~") ? "e~" : "e";
        if (trace) trace.push({ unit: word, rule: "ae_harmony_cancel", detail: "high vowel cancels front lowering E -> /e/" });
      }
    }
  }

  const weights = new Array(phones.length).fill(0);
  for (let si = 0; si < vowelRecords.length; si++) {
    const [vIdx, isClosed] = vowelRecords[si];
    const nextV = si + 1 < vowelRecords.length ? vowelRecords[si + 1][0] : phones.length;
    let coda = 0;
    for (let k = vIdx + 1; k < nextV; k++) {
      if (CONSONANT_SET.has(phones[k]) && phones[k] !== "h") coda++;
    }
    const heavy = isClosed || si === 0 || coda >= 2 || (si === vowelRecords.length - 1 && coda >= 1);
    weights[vIdx] = heavy ? 2 : 1;
  }
  return { phones, weights, unknown };
}

export function wordToPhonemes(rawWord, mode = "phonological", trace = null, { rules = "v2", schema = 1 } = {}) {
  const word = composeNukta(rawWord);
  if (rules === "v2" && mode === "phonological") {
    const split = splitCompound(word);
    if (split) {
      const [left, right] = split;
      if (trace) trace.push({ unit: word, rule: "compound_split", detail: `compound split: ${left} + ${right}` });
      const l = analyzeStem(left, mode, trace, { rules, schema });
      const r = analyzeStem(right, mode, trace, { rules, schema });
      return {
        phones: [...l.phones, ...r.phones],
        weights: [...l.weights, ...r.weights],
        unknown: [...l.unknown, ...r.unknown],
      };
    }
  }
  return analyzeStem(word, mode, trace, { rules, schema });
}

const PIECE_RE = /(\s+|[।|.॥,;:…\u2013\u2014\-?!])/;
const WORD_INTERNAL_HYPHEN_RE = /(?<=[^\s-])-(?=[^\s-])/g;

function shouldInvokeG2pFallback(word) {
  if (HOMOGRAPHS.has(word)) return true;
  if (splitCompound(word)) return false;
  return segmentAksharas(word).units.length >= 5;
}

function weightsForPhones(phones, schema = 1) {
  const vset = schema === 2 ? VOWEL_SET_V2 : VOWEL_SET;
  const vPos = [];
  for (let i = 0; i < phones.length; i++) if (vset.has(phones[i])) vPos.push(i);
  const weights = new Array(phones.length).fill(0);
  for (let si = 0; si < vPos.length; si++) {
    const vi = vPos[si];
    const nv = si + 1 < vPos.length ? vPos[si + 1] : phones.length;
    let coda = 0;
    for (let k = vi + 1; k < nv; k++) if (CONSONANT_SET.has(phones[k]) && phones[k] !== "h") coda++;
    weights[vi] = (si === 0 || coda >= 2 || (si === vPos.length - 1 && coda >= 1)) ? 2 : 1;
  }
  return weights;
}

export function phonemize(text, mode = "phonological", { rules = "v2", schema = 1, normalize = false, g2pFallback = null } = {}) {
  if (schema !== 1 && schema !== 2) throw new Error(`Unsupported schema=${schema}; expected 1 or 2`);
  let cleaned;
  if (normalize) {
    cleaned = normalizeText(text)
      .replace(/[()[\]{}]+/g, " ")
      .replace(/['"`´‘’‚‛“”„‟«»‹›()[\]{}]/g, "")
      .replace(/\s+/g, " ")
      .trim();
  } else {
    cleaned = normalizeBangla(text);
  }
  if (!cleaned) throw new Error("nothing to pronounce");
  if (rules === "v2") cleaned = cleaned.replace(WORD_INTERNAL_HYPHEN_RE, " ");

  const s2i = schema === 2 ? SYMBOL_TO_ID_V2 : SYMBOL_TO_ID;
  const pset = schema === 2 ? PHONE_SET_V2 : PHONE_SET;
  const symbols = [BOS];
  const weights = [0];
  const unknown = [];
  const pieces = cleaned.split(PIECE_RE).filter(Boolean);

  for (let pi = 0; pi < pieces.length; pi++) {
    const piece = pieces[pi];
    if (/^\s+$/.test(piece)) {
      const last = symbols[symbols.length - 1];
      if (last !== BOS && last !== SP && last !== "<br>" && !PUNCTUATION.includes(last)) {
        symbols.push(SP);
        weights.push(0);
      }
    } else if (MARKS_TO_TOKEN[piece]) {
      const tok = MARKS_TO_TOKEN[piece];
      if (symbols[symbols.length - 1] === SP) { symbols.pop(); weights.pop(); }
      const last = symbols[symbols.length - 1];
      if (last !== tok && last !== BOS) { symbols.push(tok); weights.push(0); }
    } else {
      let usedFallback = false;
      if (g2pFallback && shouldInvokeG2pFallback(piece)) {
        const leftCtx = pieces.slice(Math.max(0, pi - 4), pi).join("").trim();
        const rightCtx = pieces.slice(pi + 1, pi + 5).join("").trim();
        const cand = g2pFallback(piece, leftCtx, rightCtx);
        if (Array.isArray(cand) && cand.length && cand.every((s) => s2i[s] !== undefined)) {
          symbols.push(...cand);
          weights.push(...weightsForPhones(cand, schema));
          usedFallback = true;
        }
      }
      if (!usedFallback) {
        const r = wordToPhonemes(piece, mode, null, { rules, schema });
        unknown.push(...r.unknown);
        if (r.phones.length) { symbols.push(...r.phones); weights.push(...r.weights); }
      }
    }
  }
  if (symbols[symbols.length - 1] === SP) { symbols.pop(); weights.pop(); }
  symbols.push(EOS);
  weights.push(0);
  if (!symbols.some((s) => pset.has(s))) throw new Error("nothing to pronounce");
  const ids = symbols.map((s) => s2i[s] ?? s2i[UNK]);
  return { symbols, ids, weights, unknown };
}

export function splitUtterances(text, maxTokens = 200, { rules = "v2", normalize = true } = {}) {
  const raw = text.trim();
  if (!raw) return [];
  const sentences = raw.split(/(?<=[।|?!॥])\s+/).map((s) => s.trim()).filter(Boolean);
  const chunks = [];
  let cur = [];
  const tokLen = (s) => {
    try { return phonemize(s, "phonological", { rules, normalize }).ids.length; }
    catch { return 0; }
  };
  for (const sent of sentences) {
    if (tokLen(sent) > maxTokens) {
      if (cur.length) { chunks.push(cur.join(" ")); cur = []; }
      const clauses = sent.split(/(?<=[,;:])\s+/).map((c) => c.trim()).filter(Boolean);
      for (const clause of clauses) {
        if (tokLen(clause) <= maxTokens) { chunks.push(clause); continue; }
        let buf = [];
        for (const w of clause.split(/\s+/)) {
          const trial = [...buf, w].join(" ");
          if (buf.length && tokLen(trial) > maxTokens) { chunks.push(buf.join(" ")); buf = [w]; }
          else buf.push(w);
        }
        if (buf.length) chunks.push(buf.join(" "));
      }
      continue;
    }
    const trial = [...cur, sent].join(" ");
    if (cur.length && tokLen(trial) > maxTokens) { chunks.push(cur.join(" ")); cur = [sent]; }
    else cur.push(sent);
  }
  if (cur.length) chunks.push(cur.join(" "));
  return chunks;
}

export const VOICE_FRONTEND_FINGERPRINT = sha256HexSync(
  pyJsonDumpsSorted({ frontend: "shobdo-bn", frontend_version: 1, symbols: SYMBOLS_V1 })
);
export const VOICE_FRONTEND_FINGERPRINT_V2 = sha256HexSync(
  pyJsonDumpsSorted({ frontend: "shobdo-bn", frontend_version: 2, symbols: SYMBOLS_V2 })
);

export function traceText(text, { rules = "v2", schema = 1, normalize = false } = {}) {
  const cleaned = normalize
    ? normalizeText(text).replace(/[()[\]{}]+/g, " ").replace(/['"`´‘’‚‛“”„‟«»‹›()[\]{}]/g, "").replace(/\s+/g, " ").trim()
    : normalizeBangla(text);
  const cleanedTok = rules === "v2" ? cleaned.replace(WORD_INTERNAL_HYPHEN_RE, " ") : cleaned;
  const words = [];
  for (const piece of cleanedTok.split(PIECE_RE)) {
    if (!piece || /^\s+$/.test(piece) || MARKS_TO_TOKEN[piece]) continue;
    const rulesLog = [];
    const ph = wordToPhonemes(piece, "phonological", rulesLog, { rules, schema });
    const nv = wordToPhonemes(piece, "naive", null, { rules, schema });
    words.push({
      word: piece,
      naive: nv.phones,
      phonological: ph.phones,
      weights: ph.weights,
      changed: ph.phones.join(" ") !== nv.phones.join(" "),
      rules: rulesLog,
      unknown: ph.unknown,
    });
  }
  const full = phonemize(text, "phonological", { rules, schema, normalize });
  return { normalized: cleaned, symbols: full.symbols, weights: full.weights, words };
}
