/**
 * 1:1 JavaScript port of shobdo_voice/text.py: Standard Colloquial Bengali phonological front-end.
 * Runs identically in Node.js (for cross-language parity CI tests) and browsers (for ONNX Runtime Web).
 * License: Apache-2.0
 */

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
export const SYMBOLS = [...SPECIALS, ...PUNCTUATION, ...PHONES];
export const SYMBOL_TO_ID = Object.fromEntries(SYMBOLS.map((s, i) => [s, i]));
export const VOWEL_SET = new Set(VOWELS);
export const CONSONANT_SET = new Set(CONSONANTS);
export const PHONE_SET = new Set(PHONES);
export const NASAL_VOWEL_MAP = {
  O: "O~", o: "o~", a: "a~", i: "i~", u: "u~", e: "e~", E: "E~",
};

const HASANTA = "\u09cd";
const NUKTA = "\u09bc";
const CHANDRABINDU = "\u0981";
const ANUSVARA = "\u0982";
const VISARGA = "\u0983";
const KHANDA_TA = "\u09ce";
const ZWJ = "\u200d";
const ZWNJ = "\u200c";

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
  out = out.replace(new RegExp("র" + ZWJ + HASANTA + "য", "g"), "\uE000");
  out = out.replace(new RegExp(`[${ZWJ}${ZWNJ}]`, "g"), "");
  out = out.replace(/\uE000/g, "র" + ZWJ + HASANTA + "য");
  out = out.replace(/[০-৯0-9]+/g, (m) => {
    const ascii = m.replace(/[০-৯]/g, (d) => String(d.charCodeAt(0) - 0x09e6));
    if (ascii.length > 9) return [...ascii].map((d) => BN_NUMS_0_99[Number(d)]).join(" ");
    return numberToBangla(Number(ascii));
  });
  out = composeNukta(out);
  out = out.replace(/['"`´‘’‚‛“”„‟«»‹›()[\]{}]/g, "");
  return out.replace(/\s+/g, " ").trim();
}

function segmentAksharas(word) {
  const units = [];
  const unknown = [];
  let i = 0;
  const n = word.length;
  const rySeq = "র" + ZWJ + HASANTA + "য";

  while (i < n) {
    const ch = word[i];
    if (word.startsWith(rySeq, i)) {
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
    unknown.push(ch);
    units.push({ kind: "U", consonants: [], vowelSign: null, hasantaEnd: false, nasal: false, rySpecial: false, raw: ch });
    i++;
  }
  return { units, unknown };
}

function emitCons(letter, nextLetter = null, sContext = true) {
  let [base, asp] = CONSONANT_MAP[letter];
  if (sContext && nextLetter) {
    if (((letter === "স" || letter === "শ") && S_DENTAL_FOLLOW.has(nextLetter)) || (letter === "স" && S_STOP_FOLLOW.has(nextLetter))) base = "s";
    else if (asp && nextLetter !== "র" && nextLetter !== "ল") asp = false;
  }
  return asp ? [base, "h"] : [base];
}

function nasalizeLastVowel(arr) {
  for (let i = arr.length - 1; i >= 0; i--) {
    if (NASAL_VOWEL_MAP[arr[i]]) {
      arr[i] = NASAL_VOWEL_MAP[arr[i]];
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

export function wordToPhonemes(rawWord, mode = "phonological", trace = null) {
  const word = composeNukta(rawWord);
  const { units, unknown } = segmentAksharas(word);
  if (!units.length) return { phones: [], weights: [], unknown };

  const phones = [];
  const vowelPositions = [];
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
      if (mode === "phonological" && nextU && nextU.kind === "C" && nextU.consonants.length) {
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
      if (mode === "phonological") {
        if (u.letter === "অ" && ((nextU && (unitHasHighVowel(nextU) || unitHasKshaOrGya(nextU))) || isMonoRaise)) {
          vSeq = ["o"];
          if (trace) trace.push({ unit: u.raw, rule: "vowel_harmony", detail: "অ -> /o/ before high vowel or ক্ষ/জ্ঞ" });
        } else if (u.letter === "এ" && isFirst && isLowerAeWord && !unitHasHighVowel(nextU)) {
          vSeq = ["E"];
          if (trace) trace.push({ unit: u.raw, rule: "ae_lowering", detail: "এ -> /æ/ (open front lowering)" });
        }
      }
      if (u.nasal) nasalizeLastVowel(vSeq);
      for (const p of vSeq) {
        phones.push(p);
        if (VOWEL_SET.has(p)) {
          const closed = Boolean((nextU && (nextU.kind === "K" || nextU.kind === "M")) || (nextU && nextU.kind === "C" && nextU.consonants.length >= 2));
          vowelPositions.push([phones.length - 1, closed]);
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

    if (mode === "naive") {
      for (let ci = 0; ci < cons.length; ci++) {
        emittedCons.push(...emitCons(cons[ci], cons[ci + 1] || null, false));
      }
    } else if (
      cons.length === 1 && cons[0] === "\u09df" && vsign !== null && phones.length > 0 && VOWEL_SET.has(phones[phones.length - 1])
    ) {
      if (trace) trace.push({ unit: u.raw, rule: "intervocalic_y_hiatus", detail: "silent intervocalic orthographic য় glide" });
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
        emittedCons = emitCons(c0);
        if (vsign === null || vsign === "\u09be") {
          if (unitHasHighVowel(nextU)) {
            vsign = "\u09c7";
            if (trace) trace.push({ unit: u.raw, rule: "jophola_initial_raised", detail: `initial ${c0}্য before high vowel -> /e/` });
          } else {
            forceAe = true;
            if (trace) trace.push({ unit: u.raw, rule: "jophola_initial_ae", detail: `initial ${c0}্য -> /æ/` });
          }
        }
      } else if (prevU && prevU.hasantaEnd) {
        emittedCons = emitCons(c0);
        if (trace) trace.push({ unit: u.raw, rule: "jophola_post_coda", detail: `post-coda ${c0}্য -> non-geminate` });
      } else {
        const [base, asp] = CONSONANT_MAP[c0];
        emittedCons = asp ? [base, base, "h"] : [base, base];
        if (trace) trace.push({ unit: u.raw, rule: "jophola_geminate", detail: `medial ${c0}্য -> geminate /${base}${base}/` });
      }
    } else if (cons.length === 2 && cons[1] === "ব" && cons[0] !== "র") {
      const c0 = cons[0];
      if (isFirst) {
        emittedCons = emitCons(c0);
        if (trace) trace.push({ unit: u.raw, rule: "bophola_initial", detail: `initial ${c0}্ব -> silent ব` });
      } else if (B_PHALA_KEEP_B.has(c0) || (c0 === "দ" && word.startsWith("উদ"))) {
        emittedCons = [...emitCons(c0), "b"];
      } else if (prevU && prevU.hasantaEnd) {
        emittedCons = emitCons(c0);
        if (trace) trace.push({ unit: u.raw, rule: "bophola_post_coda", detail: `post-coda ${c0}্ব -> non-geminate` });
      } else {
        const [base, asp] = CONSONANT_MAP[c0];
        emittedCons = asp ? [base, base, "h"] : [base, base];
        if (trace) trace.push({ unit: u.raw, rule: "bophola_geminate", detail: `medial ${c0}্ব -> geminate /${base}${base}/` });
      }
    } else if (cons.length === 2 && cons[1] === "ম" && cons[0] !== "র") {
      const c0 = cons[0];
      if (isFirst) {
        emittedCons = emitCons(c0);
        nasal = true;
        if (trace) trace.push({ unit: u.raw, rule: "mophola_initial", detail: `initial ${c0}্ম -> silent ম + nasalization` });
      } else if (M_PHALA_KEEP_M.has(c0)) {
        emittedCons = [...emitCons(c0), "m"];
      } else if (prevU && prevU.hasantaEnd) {
        emittedCons = emitCons(c0);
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
        emittedCons.push(...emitCons(emitC[ci], emitC[ci + 1] || null, true));
      }
    }

    phones.push(...emittedCons);

    let vSeq = [];
    if (u.hasantaEnd) {
      vSeq = [];
    } else if (forceAe) {
      vSeq = ["E"];
    } else if (vsign !== null) {
      vSeq = [...VOWEL_SIGNS[vsign]];
      if (mode === "phonological" && vsign === "\u09c7" && isFirst && isLowerAeWord && !unitHasHighVowel(nextU)) {
        vSeq = ["E"];
        if (trace) trace.push({ unit: u.raw, rule: "ae_lowering", detail: "ে -> /æ/ (front-low stem)" });
      }
    } else if (mode === "naive") {
      vSeq = ["O"];
    } else {
      let dropSchwa = false;
      let raiseO = false;
      if (isLast && !isFirst) {
        if (cons.length >= 2 || (prevU && prevU.kind === "H")) {
          dropSchwa = false; raiseO = true;
          if (trace) trace.push({ unit: u.raw, rule: "final_schwa_kept_conjunct", detail: "kept final /o/ after consonant cluster or visarga" });
        } else if (cons.length === 1 && cons[0] === "হ") {
          dropSchwa = false; raiseO = true;
        } else if (isFinalOExc) {
          dropSchwa = false; raiseO = true;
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
          nextU.vowelSign !== null &&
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
        } else if (!isFirst && isLast) {
          raiseO = true;
        }
        vSeq = raiseO ? ["o"] : ["O"];
      }
    }
    if (mode === "phonological" && !vSeq.length && cons.length === 1 && CONSONANT_MAP[cons[0]][1]) {
      phones.pop();
      if (trace) trace.push({ unit: u.raw, rule: "coda_deaspiration", detail: `coda deaspiration on ${u.raw}` });
    }
    prevDropped = !vSeq.length && !u.hasantaEnd;

    if (nasal && vSeq.length) nasalizeLastVowel(vSeq);
    else if ((nasal || geminatedPrevNasal) && !vSeq.length) nasalizeLastVowel(phones);

    for (const p of vSeq) {
      phones.push(p);
      if (VOWEL_SET.has(p)) {
        const closed = Boolean((nextU && (nextU.kind === "K" || nextU.kind === "M")) || (nextU && nextU.kind === "C" && nextU.consonants.length >= 2));
        vowelPositions.push([phones.length - 1, closed]);
      }
    }
  }

  const weights = new Array(phones.length).fill(0);
  for (let si = 0; si < vowelPositions.length; si++) {
    const [vIdx, isClosed] = vowelPositions[si];
    const nextV = si + 1 < vowelPositions.length ? vowelPositions[si + 1][0] : phones.length;
    let coda = 0;
    for (let k = vIdx + 1; k < nextV; k++) {
      if (CONSONANT_SET.has(phones[k]) && phones[k] !== "h") coda++;
    }
    const heavy = isClosed || si === 0 || coda >= 2 || (si === vowelPositions.length - 1 && coda >= 1);
    weights[vIdx] = heavy ? 2 : 1;
  }
  return { phones, weights, unknown };
}

const PIECE_RE = /(\s+|[।|.॥,;:…\u2013\u2014\-?!])/;

export function phonemize(text, mode = "phonological") {
  const cleaned = normalizeBangla(text);
  if (!cleaned) throw new Error("nothing to pronounce");
  const symbols = [BOS];
  const weights = [0];
  const unknown = [];

  for (const piece of cleaned.split(PIECE_RE)) {
    if (!piece) continue;
    if (/^\s+$/.test(piece)) {
      const last = symbols[symbols.length - 1];
      if (last !== BOS && last !== SP && !PUNCTUATION.includes(last)) {
        symbols.push(SP);
        weights.push(0);
      }
    } else if (MARKS_TO_TOKEN[piece]) {
      const tok = MARKS_TO_TOKEN[piece];
      if (symbols[symbols.length - 1] === SP) { symbols.pop(); weights.pop(); }
      const last = symbols[symbols.length - 1];
      if (last !== tok && last !== BOS) { symbols.push(tok); weights.push(0); }
    } else {
      const r = wordToPhonemes(piece, mode);
      unknown.push(...r.unknown);
      if (r.phones.length) { symbols.push(...r.phones); weights.push(...r.weights); }
    }
  }
  if (symbols[symbols.length - 1] === SP) { symbols.pop(); weights.pop(); }
  symbols.push(EOS);
  weights.push(0);
  if (!symbols.some((s) => PHONE_SET.has(s))) throw new Error("nothing to pronounce");
  const ids = symbols.map((s) => SYMBOL_TO_ID[s] ?? SYMBOL_TO_ID[UNK]);
  return { symbols, ids, weights, unknown };
}

export const VOICE_FRONTEND_FINGERPRINT = "c9f5b3068331a4c31d5fbe977545d5c0885629a0034d45c4de68340e7417990d";

export function traceText(text) {
  const cleaned = normalizeBangla(text);
  const words = [];
  for (const piece of cleaned.split(PIECE_RE)) {
    if (!piece || /^\s+$/.test(piece) || MARKS_TO_TOKEN[piece]) continue;
    const rules = [];
    const ph = wordToPhonemes(piece, "phonological", rules);
    const nv = wordToPhonemes(piece, "naive");
    words.push({
      word: piece,
      naive: nv.phones,
      phonological: ph.phones,
      weights: ph.weights,
      changed: ph.phones.join(" ") !== nv.phones.join(" "),
      rules,
      unknown: ph.unknown,
    });
  }
  const full = phonemize(cleaned, "phonological");
  return { normalized: cleaned, symbols: full.symbols, weights: full.weights, words };
}
