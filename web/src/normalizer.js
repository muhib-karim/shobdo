/**
 * 1:1 zero-dependency ESM mirror of shobdo_norm/ (10-stage deterministic Bangla normalizer).
 * Worker-safe (no window/document). License: Apache-2.0
 */

import { EN_BN_LEXICON } from "./en_bn_lexicon.js";

export const BN_NUMS_0_99 = (
  "শূন্য এক দুই তিন চার পাঁচ ছয় সাত আট নয় দশ এগারো বারো তেরো চৌদ্দ পনেরো ষোলো সতেরো আঠারো উনিশ " +
  "বিশ একুশ বাইশ তেইশ চব্বিশ পঁচিশ ছাব্বিশ সাতাশ আটাশ উনত্রিশ ত্রিশ একত্রিশ বত্রিশ তেত্রিশ চৌত্রিশ পঁয়ত্রিশ ছত্রিশ সাঁইত্রিশ আটত্রিশ উনচল্লিশ " +
  "চল্লিশ একচল্লিশ বিয়াল্লিশ তেতাল্লিশ চুয়াল্লিশ পঁয়তাল্লিশ ছেচল্লিশ সাতচল্লিশ আটচল্লিশ উনপঞ্চাশ পঞ্চাশ একান্ন বায়ান্ন তিপ্পান্ন চুয়ান্ন পঞ্চান্ন ছাপ্পান্ন সাতান্ন আটান্ন উনষাট " +
  "ষাট একষট্টি বাষট্টি তেষট্টি চৌষট্টি পঁয়ষট্টি ছেষট্টি সাতষট্টি আটষট্টি উনসত্তর সত্তর একাত্তর বাহাত্তর তিয়াত্তর চুয়াত্তর পঁচাত্তর ছিয়াত্তর সাতাত্তর আটাত্তর উনআশি " +
  "আশি একাশি বিরাশি তিরাশি চুরাশি পঁচাশি ছিয়াশি সাতাশি আটাশি উননব্বই নব্বই একানব্বই বিরানব্বই তিরানব্বই চুরানব্বই পঁচানব্বই ছিয়ানব্বই সাতানব্বই আটানব্বই নিরানব্বই"
).split(" ");

export const TATSAMA_ORDINALS = {
  1: "প্রথম", 2: "দ্বিতীয়", 3: "তৃতীয়", 4: "চতুর্থ", 5: "পঞ্চম",
  6: "ষষ্ঠ", 7: "সপ্তম", 8: "অষ্টম", 9: "নবম", 10: "দশম",
  11: "একাদশ", 12: "দ্বাদশ", 13: "ত্রয়োদশ", 14: "চতুর্দশ", 15: "পঞ্চদশ",
  16: "ষোড়শ", 17: "সপ্তদশ", 18: "অষ্টাদশ", 19: "ঊনবিংশ", 20: "বিংশ",
};

export const DATE_ORDINALS = {
  1: "পহেলা", 2: "দোসরা", 3: "তেসরা", 4: "চৌঠা",
  5: "পাঁচই", 6: "ছয়ই", 7: "সাতই", 8: "আটই", 9: "নয়ই", 10: "দশই",
  11: "এগারোই", 12: "বারোই", 13: "তেরোই", 14: "চৌদ্দই", 15: "পনেরোই",
  16: "ষোলোই", 17: "সতেরোই", 18: "আঠারোই",
  19: "উনিশে", 20: "বিশে", 21: "একুশে", 22: "বাইশে", 23: "তেইশে",
  24: "চব্বিশে", 25: "পঁচিশে", 26: "ছাব্বিশে", 27: "সাতাশে", 28: "আটাশে",
  29: "উনত্রিশে", 30: "ত্রিশে", 31: "একত্রিশে",
};

export const MONTH_NAMES = {
  1: "জানুয়ারি", 2: "ফেব্রুয়ারি", 3: "মার্চ", 4: "এপ্রিল", 5: "মে", 6: "জুন",
  7: "জুলাই", 8: "আগস্ট", 9: "সেপ্টেম্বর", 10: "অক্টোবর", 11: "নভেম্বর", 12: "ডিসেম্বর",
};

const ALL_MONTHS = [
  ...Object.values(MONTH_NAMES),
  "বৈশাখ", "জ্যৈষ্ঠ", "আষাঢ়", "শ্রাবণ", "ভাদ্র", "আশ্বিন",
  "কার্তিক", "অগ্রহায়ণ", "পৌষ", "মাঘ", "ফাল্গুন", "চৈত্র",
].sort((a, b) => b.length - a.length);

const ZWJ = "\u200d";
const ZWNJ = "\u200c";
const HASANTA = "\u09cd";
const RY_SEQ = "র" + ZWJ + HASANTA + "য";
const INVISIBLE_CONTROL_RE = /[\ufeff\u200b\u200e\u200f\u202a-\u202e\u2066-\u2069]/g;

export function toAsciiDigits(s) {
  return s.replace(/[০-৯]/g, (d) => String(d.charCodeAt(0) - 0x09e6));
}

export function digitsToBangla(s) {
  return [...toAsciiDigits(s)]
    .filter((ch) => ch >= "0" && ch <= "9")
    .map((d) => BN_NUMS_0_99[Number(d)])
    .join(" ");
}

export function numberToBangla(n) {
  if (n < 0) return "মাইনাস " + numberToBangla(-n);
  if (n < 100) return BN_NUMS_0_99[n];
  const parts = [];
  for (const [unit, name] of [[10000000, "কোটি"], [100000, "লক্ষ"], [1000, "হাজার"], [100, "শো"]]) {
    if (n >= unit) {
      const q = Math.floor(n / unit);
      n = n % unit;
      if (unit === 100 && q < 10) parts.push(BN_NUMS_0_99[q] + "শো");
      else parts.push(numberToBangla(q) + " " + name);
    }
  }
  if (n > 0) parts.push(BN_NUMS_0_99[n]);
  return parts.join(" ");
}

export function ordinalToBangla(n, form = "tatsama") {
  if (form === "date") return DATE_ORDINALS[n] || (numberToBangla(n) + "শে");
  if (form === "tatsama" && TATSAMA_ORDINALS[n]) return TATSAMA_ORDINALS[n];
  return numberToBangla(n) + "তম";
}

export function yearToBangla(year, centuryStyle = true) {
  if (centuryStyle && year >= 1100 && year <= 1999) {
    const c = Math.floor(year / 100);
    const rem = year % 100;
    const head = BN_NUMS_0_99[c] + "শো";
    return rem === 0 ? head : `${head} ${BN_NUMS_0_99[rem]}`;
  }
  return numberToBangla(year);
}

export function decimalToBangla(intStr, fracStr) {
  const iClean = toAsciiDigits(intStr).replace(/,/g, "");
  const fClean = toAsciiDigits(fracStr);
  const iWord = iClean ? numberToBangla(Number(iClean)) : "শূন্য";
  return `${iWord} দশমিক ${digitsToBangla(fClean)}`;
}

const CURRENCIES = {
  "৳": ["টাকা", "পয়সা"], "Tk.": ["টাকা", "পয়সা"], "Tk": ["টাকা", "পয়সা"], "BDT": ["টাকা", "পয়সা"],
  "₹": ["রুপি", "পয়সা"], "Rs.": ["রুপি", "পয়সা"], "Rs": ["রুপি", "পয়সা"],
  "$": ["ডলার", "সেন্ট"], "USD": ["ডলার", "সেন্ট"], "€": ["ইউরো", "সেন্ট"], "£": ["পাউন্ড", "পেন্স"],
};

const UNITS = [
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
const UNIT_MAP = Object.fromEntries(UNITS);

const ABBREVS = [
  ["খ্রি.পূ.", "খ্রিষ্টপূর্ব"], ["বি.দ্র.", "বিশেষ দ্রষ্টব্য"], ["অধ্যা.", "অধ্যাপক"],
  ["ক্যাপ্ট.", "ক্যাপ্টেন"], ["অ্যাড.", "অ্যাডভোকেট"], ["ইঞ্জি.", "ইঞ্জিনিয়ার"],
  ["ব্রি.", "ব্রিগেডিয়ার"], ["খ্রি.", "খ্রিষ্টাব্দ"], ["প্রো.", "প্রফেসর"],
  ["ডা.", "ডাক্তার"], ["মোঃ", "মোহাম্মদ"], ["মো.", "মোহাম্মদ"],
  ["লি.", "লিমিটেড"], ["পৃ.", "পৃষ্ঠা"], ["মে.", "মেজর"],
  ["নং.", "নম্বর"], ["নং", "নম্বর"], ["ড.", "ডক্টর"],
];
const ABBREV_MAP = Object.fromEntries(ABBREVS);

const LTS_DIGRAPHS = [
  ["tion", "শন"], ["sion", "শন"], ["sh", "শ"], ["ch", "চ"], ["th", "থ"],
  ["ph", "ফ"], ["kh", "খ"], ["gh", "ঘ"], ["bh", "ভ"], ["dh", "ধ"],
  ["ng", "ং"], ["ck", "ক"], ["qu", "কু"], ["ee", "ই"], ["oo", "উ"],
  ["ai", "আই"], ["au", "অ"], ["ea", "ই"], ["ou", "আউ"], ["ow", "আউ"],
  ["oy", "অয়"], ["oi", "অয়"],
];
const LTS_CONS = {
  b: "ব", c: "ক", d: "ড", f: "ফ", g: "গ", h: "হ", j: "জ",
  k: "ক", l: "ল", m: "ম", n: "ন", p: "প", q: "ক", r: "র",
  s: "স", t: "ট", v: "ভ", w: "ও", x: "ক্স", y: "ই", z: "জ",
};
const LTS_VOWEL_IND = { a: "অ্যা", e: "এ", i: "ই", o: "ও", u: "উ" };
const LTS_VOWEL_SIGN = { a: "\u09be", e: "\u09c7", i: "\u09bf", o: "\u09cb", u: "\u09c1" };

function escRe(s) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

export function spellAcronym(token) {
  return [...token]
    .filter((ch) => /[A-Za-z]/.test(ch))
    .map((ch) => EN_BN_LEXICON.letters[ch.toUpperCase()] || ch)
    .join(" ");
}

export function latinToBanglaLts(word) {
  const w = word.toLowerCase();
  if (!w) return "";
  const out = [];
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
        i++;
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
    i++;
  }
  return out.join("") || spellAcronym(word);
}

export function expandLatinToken(tok) {
  if (EN_BN_LEXICON.acronyms_word[tok]) return EN_BN_LEXICON.acronyms_word[tok];
  if (/^[A-Z]{2,6}$/.test(tok)) return spellAcronym(tok);
  const low = tok.toLowerCase();
  if (EN_BN_LEXICON.words[low]) return EN_BN_LEXICON.words[low];
  if (low.endsWith("s") && low.length > 3 && EN_BN_LEXICON.words[low.slice(0, -1)]) {
    return EN_BN_LEXICON.words[low.slice(0, -1)] + "স";
  }
  if (tok.length === 1) return EN_BN_LEXICON.letters[tok.toUpperCase()] || tok;
  return latinToBanglaLts(tok);
}

function composeNukta(s) {
  return s
    .replace(/\u09a1\u09bc/g, "\u09dc")
    .replace(/\u09a2\u09bc/g, "\u09dd")
    .replace(/\u09af\u09bc/g, "\u09df");
}

function expandCurrency(sym, intPart, fracPart, scale) {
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

export function normalizeText(text, { expandLatin = true, yearCenturyStyle = true } = {}, trace = null) {
  // Stage 1: Unicode, bidi/zero-width control sanitization & nukta normalization (preserving র‍্য)
  let out = composeNukta(String(text ?? "").replace(INVISIBLE_CONTROL_RE, "").normalize("NFC"));
  out = out.replace(/।।/g, "॥").replace(/\|\|/g, "॥");
  if (out.includes(ZWJ) || out.includes(ZWNJ)) {
    out = out.replaceAll(RY_SEQ, "\uE000").replaceAll(ZWJ, "").replaceAll(ZWNJ, "").replaceAll("\uE000", RY_SEQ);
  }

  // Stage 2: Phone numbers
  const phoneSub = (m) => {
    const rep = (m.startsWith("+") ? "প্লাস " : "") + digitsToBangla(m);
    if (trace) trace.push({ stage: "phone", src: m, dst: rep });
    return rep;
  };
  out = out.replace(PHONE_BD_RE, phoneSub);
  out = out.replace(PHONE_INTL_RE, phoneSub);
  out = out.replace(PHONE_ZERO_LONG_RE, phoneSub);

  // Stage 3: Currency
  out = out.replace(CURR_PREFIX_RE, (m, neg, sym, intPart, fracPart, scale) => {
    const rep = (neg ? "মাইনাস " : "") + expandCurrency(sym, intPart, fracPart || null, scale || null);
    if (trace) trace.push({ stage: "currency", src: m, dst: rep });
    return rep;
  });
  out = out.replace(CURR_POSTFIX_RE, (m, neg, intPart, fracPart, sym) => {
    const rep = (neg ? "মাইনাস " : "") + expandCurrency(sym, intPart, fracPart || null, null);
    if (trace) trace.push({ stage: "currency", src: m, dst: rep });
    return rep;
  });

  // Stage 4: Times, Dates, Years
  out = out.replace(TIME_RE, (m, h, min, sec, ampm) => {
    const hh = Number(toAsciiDigits(h));
    const mm = Number(toAsciiDigits(min));
    const parts = [`${numberToBangla(hh)}টা`];
    if (mm > 0) parts.push(numberToBangla(mm));
    if (sec) {
      const ss = Number(toAsciiDigits(sec));
      if (ss > 0) parts.push(`${numberToBangla(ss)} সেকেন্ড`);
    }
    if (ampm) parts.push(ampm.toUpperCase() === "AM" ? "এ এম" : "পি এম");
    const rep = parts.join(" ");
    if (trace) trace.push({ stage: "time", src: m, dst: rep });
    return rep;
  });
  out = out.replace(DATE_ISO_RE, (m, y, _sep, mo, d) => {
    const yyyy = Number(toAsciiDigits(y));
    const mm = Number(toAsciiDigits(mo));
    const dd = Number(toAsciiDigits(d));
    if (yyyy < 1000 || yyyy > 2999 || mm < 1 || mm > 12 || dd < 1 || dd > 31) return m;
    const rep = `${ordinalToBangla(dd, "date")} ${MONTH_NAMES[mm]} ${yearToBangla(yyyy, yearCenturyStyle)}`;
    if (trace) trace.push({ stage: "date", src: m, dst: rep });
    return rep;
  });
  out = out.replace(DATE_NUM_RE, (m, d, mo, y) => {
    const dd = Number(toAsciiDigits(d));
    const mm = Number(toAsciiDigits(mo));
    const yyyy = Number(toAsciiDigits(y));
    if (dd < 1 || dd > 31 || mm < 1 || mm > 12) return m;
    const rep = `${ordinalToBangla(dd, "date")} ${MONTH_NAMES[mm]} ${yearToBangla(yyyy, yearCenturyStyle)}`;
    if (trace) trace.push({ stage: "date", src: m, dst: rep });
    return rep;
  });
  out = out.replace(DATE_ORD_RE, (m, d) => {
    const dd = Number(toAsciiDigits(d));
    if (dd < 1 || dd > 31) return m;
    const rep = ordinalToBangla(dd, "date");
    if (trace) trace.push({ stage: "date_ordinal", src: m, dst: rep });
    return rep;
  });
  out = out.replace(YEAR_AFTER_MONTH_RE, (m, mon, y) => {
    const yyyy = Number(toAsciiDigits(y));
    if (yyyy < 1000 || yyyy > 2199) return m;
    const rep = `${mon} ${yearToBangla(yyyy, yearCenturyStyle)}`;
    if (trace) trace.push({ stage: "year", src: m, dst: rep });
    return rep;
  });
  out = out.replace(YEAR_BEFORE_SAL_RE, (m, y, suf) => {
    const yyyy = Number(toAsciiDigits(y));
    if (yyyy < 1000 || yyyy > 2199) return m;
    const rep = `${yearToBangla(yyyy, yearCenturyStyle)} ${suf}`;
    if (trace) trace.push({ stage: "year", src: m, dst: rep });
    return rep;
  });

  // Stage 5: Percentages & ranges
  out = out.replace(PCT_RE, (m, neg, raw) => {
    let num;
    if (raw.includes(".")) {
      const [a, b] = raw.split(".");
      num = decimalToBangla(a, b);
    } else {
      num = numberToBangla(Number(toAsciiDigits(raw).replace(/,/g, "")));
    }
    const rep = `${neg ? "মাইনাস " : ""}${num} শতাংশ`;
    if (trace) trace.push({ stage: "percent", src: m, dst: rep });
    return rep;
  });
  out = out.replace(RANGE_RE, (m, a, b) => {
    const rep = `${numberToBangla(Number(toAsciiDigits(a)))} থেকে ${numberToBangla(Number(toAsciiDigits(b)))}`;
    if (trace) trace.push({ stage: "range", src: m, dst: rep });
    return rep;
  });

  // Stage 6: Units
  out = out.replace(UNIT_RE, (m, num, u) => {
    const rep = `${num} ${UNIT_MAP[u]}`;
    if (trace) trace.push({ stage: "unit", src: m, dst: rep });
    return rep;
  });

  // Stage 7: Abbreviations
  out = out.replace(ABBREV_RE, (m, ab) => {
    const rep = ABBREV_MAP[ab];
    if (trace) trace.push({ stage: "abbrev", src: m, dst: rep });
    return rep;
  });

  // Stage 8: Decimals & fractions
  out = out.replace(DECIMAL_RE, (m, neg, a, b) => {
    const rep = (neg ? "মাইনাস " : "") + decimalToBangla(a, b);
    if (trace) trace.push({ stage: "decimal", src: m, dst: rep });
    return rep;
  });
  out = out.replace(FRACTION_RE, (m, neg, a, b) => {
    const rep = `${neg ? "মাইনাস " : ""}${numberToBangla(Number(toAsciiDigits(a)))} বাই ${numberToBangla(Number(toAsciiDigits(b)))}`;
    if (trace) trace.push({ stage: "fraction", src: m, dst: rep });
    return rep;
  });

  // Stage 9: Ordinals & unary negatives
  out = out.replace(TATSAMA_ORD_RE, (m, d) => {
    const n = Number(toAsciiDigits(d));
    if (n < 1 || n > 20) return m;
    const rep = ordinalToBangla(n, "tatsama");
    if (trace) trace.push({ stage: "ordinal", src: m, dst: rep });
    return rep;
  });
  out = out.replace(TOMO_ORD_RE, (m, d) => {
    const rep = `${numberToBangla(Number(toAsciiDigits(d)))}তম`;
    if (trace) trace.push({ stage: "ordinal", src: m, dst: rep });
    return rep;
  });
  out = out.replace(NEG_NUM_RE, (m, d) => {
    const rep = `মাইনাস ${numberToBangla(Number(toAsciiDigits(d).replace(/,/g, "")))}`;
    if (trace) trace.push({ stage: "negative", src: m, dst: rep });
    return rep;
  });

  // Stage 10: Bilingual Latin
  if (expandLatin) {
    out = out.replace(DOTTED_ACRONYM_RE, (m) => {
      const rep = spellAcronym(m.replace(/\./g, ""));
      if (trace) trace.push({ stage: "latin_acronym", src: m, dst: rep });
      return rep;
    });
    out = out.replace(LATIN_BN_HYPHEN_RE, (m, lat, bn) => {
      const rep = `${expandLatinToken(lat)} ${bn}`;
      if (trace) trace.push({ stage: "latin_bn_suffix", src: m, dst: rep });
      return rep;
    });
    out = out.replace(ALNUM_SPLIT_RE, (m, w1, n1, n2, w2) => {
      const rep = w1 !== undefined
        ? `${expandLatinToken(w1)} ${numberToBangla(Number(toAsciiDigits(n1)))}`
        : `${numberToBangla(Number(toAsciiDigits(n2)))} ${expandLatinToken(w2)}`;
      if (trace) trace.push({ stage: "alphanumeric", src: m, dst: rep });
      return rep;
    });
    out = out.replace(LATIN_TOKEN_RE, (m) => {
      const rep = expandLatinToken(m);
      if (trace) trace.push({ stage: "latin", src: m, dst: rep });
      return rep;
    });
  }

  // Remaining cardinals
  out = out.replace(CARDINAL_RE, (m, raw) => {
    const ascii = toAsciiDigits(raw);
    const hasComma = ascii.includes(",");
    const clean = ascii.replace(/,/g, "");
    const rep = !hasComma && clean.length > 12 ? digitsToBangla(clean) : numberToBangla(Number(clean));
    if (trace) trace.push({ stage: "cardinal", src: m, dst: rep });
    return rep;
  });

  return composeNukta(out).replace(/\s+/g, " ").trim();
}
