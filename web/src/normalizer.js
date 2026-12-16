/**
 * 1:1 zero-dependency ESM mirror of shobdo_norm/ (10-stage deterministic Bangla normalizer).
 * Worker-safe (no window/document). License: Apache-2.0
 */
import { EN_BN_LEXICON } from "./en_bn_lexicon.js";

export const BN_NUMS_0_99 = ("শূন্য এক দুই তিন চার পাঁচ ছয় সাত আট নয় দশ এগারো বারো তেরো চৌদ্দ পনেরো ষোলো সতেরো আঠারো উনিশ বিশ একুশ বাইশ তেইশ চব্বিশ পঁচিশ ছাব্বিশ সাতাশ আটাশ উনত্রিশ ত্রিশ একত্রিশ বত্রিশ তেত্রিশ চৌত্রিশ পঁয়ত্রিশ ছত্রিশ সাঁইত্রিশ আটত্রিশ উনচল্লিশ চল্লিশ একচল্লিশ বিয়াল্লিশ তেতাল্লিশ চুয়াল্লিশ পঁয়তাল্লিশ ছেচল্লিশ সাতচল্লিশ আটচল্লিশ উনপঞ্চাশ পঞ্চাশ একান্ন বায়ান্ন তিপ্পান্ন চুয়ান্ন পঞ্চান্ন ছাপ্পান্ন সাতান্ন আটান্ন উনষাট ষাট একষট্টি বাষট্টি তেষট্টি চৌষট্টি পঁয়ষট্টি ছেষট্টি সাতষট্টি আটষট্টি উনসত্তর সত্তর একাত্তর বাহাত্তর তিয়াত্তর চুয়াত্তর পঁচাত্তর ছিয়াত্তর সাতাত্তর আটাত্তর উনআশি আশি একাশি বিরাশি তিরাশি চুরাশি পঁচাশি ছিয়াশি সাতাশি আটাশি উননব্বই নব্বই একানব্বই বিরানব্বই তিরানব্বই চুরানব্বই পঁচানব্বই ছিয়ানব্বই সাতানব্বই আটানব্বই নিরানব্বই").split(" ");
export const TATSAMA_ORDINALS = { 1: "প্রথম", 2: "দ্বিতীয়", 3: "তৃতীয়", 4: "চতুর্থ", 5: "পঞ্চম", 6: "ষষ্ঠ", 7: "সপ্তম", 8: "অষ্টম", 9: "নবম", 10: "দশম", 11: "একাদশ", 12: "দ্বাদশ", 13: "ত্রয়োদশ", 14: "চতুর্দশ", 15: "পঞ্চদশ", 16: "ষোড়শ", 17: "সপ্তদশ", 18: "অষ্টাদশ", 19: "ঊনবিংশ", 20: "বিংশ" };
export const DATE_ORDINALS = { 1: "পহেলা", 2: "দোসরা", 3: "তেসরা", 4: "চৌঠা", 5: "পাঁচই", 6: "ছয়ই", 7: "সাতই", 8: "আটই", 9: "নয়ই", 10: "দশই", 11: "এগারোই", 12: "বারোই", 13: "তেরোই", 14: "চৌদ্দই", 15: "পনেরোই", 16: "ষোলোই", 17: "সতেরোই", 18: "আঠারোই", 19: "উনিশে", 20: "বিশে", 21: "একুশে", 22: "বাইশে", 23: "তেইশে", 24: "চব্বিশে", 25: "পঁচিশে", 26: "ছাব্বিশে", 27: "সাতাশে", 28: "আটাশে", 29: "উনত্রিশে", 30: "ত্রিশে", 31: "একত্রিশে" };
export const MONTH_NAMES = { 1: "জানুয়ারি", 2: "ফেব্রুয়ারি", 3: "মার্চ", 4: "এপ্রিল", 5: "মে", 6: "জুন", 7: "জুলাই", 8: "আগস্ট", 9: "সেপ্টেম্বর", 10: "অক্টোবর", 11: "নভেম্বর", 12: "ডিসেম্বর" };

const ALL_MONTHS = [...Object.values(MONTH_NAMES), "বৈশাখ", "জ্যৈষ্ঠ", "আষাঢ়", "শ্রাবণ", "ভাদ্র", "আশ্বিন", "কার্তিক", "অগ্রহায়ণ", "পৌষ", "মাঘ", "ফাল্গুন", "চৈত্র"].sort((a, b) => b.length - a.length);
const ZWJ = "\u200d", ZWNJ = "\u200c", RY_SEQ = "র" + ZWJ + "\u09cdয", INVISIBLE_CONTROL_RE = /[\ufeff\u200b\u200e\u200f\u202a-\u202e\u2066-\u2069]/g;

export const toAsciiDigits = (s) => s.replace(/[০-৯]/g, (d) => String(d.charCodeAt(0) - 0x09e6));
export const digitsToBangla = (s) => [...toAsciiDigits(s)].filter((ch) => ch >= "0" && ch <= "9").map((d) => BN_NUMS_0_99[Number(d)]).join(" ");
export function numberToBangla(n) {
  if (n < 0) return "মাইনাস " + numberToBangla(-n);
  if (n < 100) return BN_NUMS_0_99[n];
  const parts = [];
  for (const [unit, name] of [[10000000, "কোটি"], [100000, "লক্ষ"], [1000, "হাজার"], [100, "শো"]]) {
    if (n >= unit) { const q = Math.floor(n / unit); n %= unit; parts.push(unit === 100 && q < 10 ? BN_NUMS_0_99[q] + "শো" : numberToBangla(q) + " " + name); }
  }
  if (n > 0) parts.push(BN_NUMS_0_99[n]);
  return parts.join(" ");
}
export const ordinalToBangla = (n, form = "tatsama") => form === "date" ? (DATE_ORDINALS[n] || numberToBangla(n) + "শে") : (form === "tatsama" && TATSAMA_ORDINALS[n]) ? TATSAMA_ORDINALS[n] : numberToBangla(n) + "তম";
export function yearToBangla(year, centuryStyle = true) {
  if (centuryStyle && year >= 1100 && year <= 1999) { const head = BN_NUMS_0_99[Math.floor(year / 100)] + "শো", rem = year % 100; return rem === 0 ? head : `${head} ${BN_NUMS_0_99[rem]}`; }
  return numberToBangla(year);
}
export function decimalToBangla(intStr, fracStr) {
  const iClean = toAsciiDigits(intStr).replace(/,/g, "");
  return `${iClean ? numberToBangla(Number(iClean)) : "শূন্য"} দশমিক ${digitsToBangla(toAsciiDigits(fracStr))}`;
}

const CURRENCIES = { "৳": ["টাকা", "পয়সা"], "Tk.": ["টাকা", "পয়সা"], "Tk": ["টাকা", "পয়সা"], "BDT": ["টাকা", "পয়সা"], "₹": ["রুপি", "পয়সা"], "Rs.": ["রুপি", "পয়সা"], "Rs": ["রুপি", "পয়সা"], "$": ["ডলার", "সেন্ট"], "USD": ["ডলার", "সেন্ট"], "€": ["ইউরো", "সেন্ট"], "£": ["পাউন্ড", "পেন্স"] };
const UNITS = [["°সে", "ডিগ্রি সেলসিয়াস"], ["°C", "ডিগ্রি সেলসিয়াস"], ["°F", "ডিগ্রি ফারেনহাইট"], ["°ফা", "ডিগ্রি ফারেনহাইট"], ["°", "ডিগ্রি"], ["কি.মি.", "কিলোমিটার"], ["কিমি", "কিলোমিটার"], ["km", "কিলোমিটার"], ["কে.জি.", "কিলোগ্রাম"], ["কেজি", "কিলোগ্রাম"], ["kg", "কিলোগ্রাম"], ["মি.লি.", "মিলিলিটার"], ["মিলি", "মিলিলিটার"], ["ml", "মিলিলিটার"], ["সে.মি.", "সেন্টিমিটার"], ["সেমি", "সেন্টিমিটার"], ["cm", "সেন্টিমিটার"], ["মি.মি.", "মিলিমিটার"], ["mm", "মিলিমিটার"], ["টিবি", "টেরাবাইট"], ["TB", "টেরাবাইট"], ["জিবি", "গিগাবাইট"], ["GB", "গিগাবাইট"], ["এমবি", "মেগাবাইট"], ["MB", "মেগাবাইট"], ["কেবি", "কিলোবাইট"], ["KB", "কিলোবাইট"], ["মি.", "মিটার"]];
const ABBREVS = [["খ্রি.পূ.", "খ্রিষ্টপূর্ব"], ["বি.দ্র.", "বিশেষ দ্রষ্টব্য"], ["অধ্যা.", "অধ্যাপক"], ["ক্যাপ্ট.", "ক্যাপ্টেন"], ["অ্যাড.", "অ্যাডভোকেট"], ["ইঞ্জি.", "ইঞ্জিনিয়ার"], ["ব্রি.", "ব্রিগেডিয়ার"], ["খ্রি.", "খ্রিষ্টাব্দ"], ["প্রো.", "প্রফেসর"], ["ডা.", "ডাক্তার"], ["মোঃ", "মোহাম্মদ"], ["মো.", "মোহাম্মদ"], ["লি.", "লিমিটেড"], ["পৃ.", "পৃষ্ঠা"], ["মে.", "মেজর"], ["নং.", "নম্বর"], ["নং", "নম্বর"], ["ড.", "ডক্টর"]];
const UNIT_MAP = Object.fromEntries(UNITS), ABBREV_MAP = Object.fromEntries(ABBREVS);
const LTS_DIGRAPHS = [["tion", "শন"], ["sion", "শন"], ["sh", "শ"], ["ch", "চ"], ["th", "থ"], ["ph", "ফ"], ["kh", "খ"], ["gh", "ঘ"], ["bh", "ভ"], ["dh", "ধ"], ["ng", "ং"], ["ck", "ক"], ["qu", "কু"], ["ee", "ই"], ["oo", "উ"], ["ai", "আই"], ["au", "অ"], ["ea", "ই"], ["ou", "আউ"], ["ow", "আউ"], ["oy", "অয়"], ["oi", "অয়"]];
const LTS_CONS = { b: "ব", c: "ক", d: "ড", f: "ফ", g: "গ", h: "হ", j: "জ", k: "ক", l: "ল", m: "ম", n: "ন", p: "প", q: "ক", r: "র", s: "স", t: "ট", v: "ভ", w: "ও", x: "ক্স", y: "ই", z: "জ" };
const LTS_VOWEL_IND = { a: "অ্যা", e: "এ", i: "ই", o: "ও", u: "উ" }, LTS_VOWEL_SIGN = { a: "\u09be", e: "\u09c7", i: "\u09bf", o: "\u09cb", u: "\u09c1" };
const escRe = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
export const spellAcronym = (token) => [...token].filter((c) => /[A-Za-z]/.test(c)).map((c) => EN_BN_LEXICON.letters[c.toUpperCase()] || c).join(" ");

export function latinToBanglaLts(word) {
  const w = word.toLowerCase(); if (!w) return "";
  const out = []; let i = 0, lastIsCons = false;
  while (i < w.length) {
    let matched = false;
    for (const [dg, bn] of LTS_DIGRAPHS) {
      if (w.startsWith(dg, i)) {
        if ((dg === "ee" || dg === "oo" || dg === "ea") && lastIsCons) { out.push(dg !== "oo" ? "\u09bf" : "\u09c1"); lastIsCons = false; }
        else { out.push(bn); lastIsCons = ["sh", "ch", "th", "ph", "kh", "gh", "bh", "dh", "ck"].includes(dg); }
        i += dg.length; matched = true; break;
      }
    }
    if (matched) continue;
    const ch = w[i];
    if (LTS_VOWEL_IND[ch]) {
      if (ch === "e" && i === w.length - 1 && w.length > 2) { i++; lastIsCons = false; continue; }
      out.push(lastIsCons ? LTS_VOWEL_SIGN[ch] : LTS_VOWEL_IND[ch]); lastIsCons = false;
    } else if (LTS_CONS[ch]) { out.push(ch === "c" && i + 1 < w.length && "eiy".includes(w[i + 1]) ? "স" : LTS_CONS[ch]); lastIsCons = !["w", "y", "x"].includes(ch); }
    i++;
  }
  return out.join("") || spellAcronym(word);
}

export function expandLatinToken(tok) {
  if (EN_BN_LEXICON.acronyms_word[tok]) return EN_BN_LEXICON.acronyms_word[tok];
  if (/^[A-Z]{2,6}$/.test(tok)) return spellAcronym(tok);
  const low = tok.toLowerCase();
  if (EN_BN_LEXICON.words[low]) return EN_BN_LEXICON.words[low];
  if (low.endsWith("s") && low.length > 3 && EN_BN_LEXICON.words[low.slice(0, -1)]) return EN_BN_LEXICON.words[low.slice(0, -1)] + "স";
  if (tok.length === 1) return EN_BN_LEXICON.letters[tok.toUpperCase()] || tok;
  return latinToBanglaLts(tok);
}

const composeNukta = (s) => s.replace(/\u09a1\u09bc/g, "\u09dc").replace(/\u09a2\u09bc/g, "\u09dd").replace(/\u09af\u09bc/g, "\u09df");
function expandCurrency(sym, intPart, fracPart, scale) {
  const [major, minor] = CURRENCIES[sym], iVal = Number(toAsciiDigits(intPart).replace(/,/g, ""));
  if (scale) return `${fracPart ? decimalToBangla(intPart, fracPart) : numberToBangla(iVal)} ${scale} ${major}`;
  if (!fracPart) return `${numberToBangla(iVal)} ${major}`;
  const fAscii = toAsciiDigits(fracPart);
  if (fAscii.length <= 2) { const fVal = Number(fAscii.padEnd(2, "0")); return fVal === 0 ? `${numberToBangla(iVal)} ${major}` : `${numberToBangla(iVal)} ${major} ${numberToBangla(fVal)} ${minor}`; }
  return `${decimalToBangla(intPart, fracPart)} ${major}`;
}

const D = "[০-৯0-9]", DG = "[০-৯0-9]+(?:,[০-৯0-9]+)*", NB = "(?<![^\\s(\\[{])";
const PHONE_BD_RE = new RegExp(`(?<![০-৯0-9])(\\+?(?:৮৮|88))?(?:০১|01)[৩-৯3-9]${D}{2}[-\\s]?${D}{6}(?![০-৯0-9])`, "g");
const PHONE_INTL_RE = new RegExp(`(?<!\\S)\\+(${D}{1,3})[-\\s]?(${D}{3,5})[-\\s]?(${D}{4,8})(?![০-৯0-9])`, "g");
const PHONE_ZERO_LONG_RE = new RegExp(`(?<![০-৯0-9])(?:০|0)${D}{9,14}(?![০-৯0-9])`, "g");
const CURR_PREFIX_RE = new RegExp(`(${NB}-)?(৳|₹|\\$|€|£|Tk\\.|Tk|BDT|Rs\\.|Rs|USD)\\s*(${DG})(?:\\.(${D}+))?(?:\\s*(কোটি|লক্ষ|লাখ|হাজার|মিলিয়ন|বিলিয়ন))?`, "g");
const CURR_POSTFIX_RE = new RegExp(`(${NB}-)?(${DG})(?:\\.(${D}+))?\\s*(৳|BDT|USD)(?!\\w)`, "g");
const TIME_RE = new RegExp(`(?<![০-৯0-9])(${D}{1,2}):(${D}{2})(?::(${D}{2}))?(?:\\s*(AM|PM|am|pm))?(?![০-৯0-9A-Za-z])`, "g");
const DATE_ISO_RE = new RegExp(`(?<![০-৯0-9])(?<![০-৯0-9][/-])(${D}{4})([/-])(${D}{1,2})\\2(${D}{1,2})(?![০-৯0-9]|[/-][০-৯0-9])`, "g");
const DATE_NUM_RE = new RegExp(`(?<![০-৯0-9])(${D}{1,2})[/-](${D}{1,2})[/-](${D}{4})(?![০-৯0-9])`, "g");
const DATE_ORD_RE = new RegExp(`(?<![০-৯0-9])(${D}{1,2})(লা|রা|ঠা|ই|শে)(?=\\s|$|[।|,?!])`, "g");
const YEAR_AFTER_MONTH_RE = new RegExp(`(${ALL_MONTHS.map(escRe).join("|")})\\s+(${D}{4})(?![০-৯0-9])`, "g");
const YEAR_BEFORE_SAL_RE = new RegExp(`(?<![০-৯0-9])(${D}{4})\\s+(সাল|সালে|সালের|খ্রি\\.|খ্রিষ্টাব্দ)`, "g");
const PCT_RE = new RegExp(`(${NB}-)?(${DG}(?:\\.${D}+)?)\\s*%`, "g");
const RANGE_RE = new RegExp(`(?<![০-৯0-9+A-Za-z])(${D}+)[-\u2013](${D}+)(?![০-৯0-9A-Za-z])`, "g");
const UNIT_RE = new RegExp(`(${DG}(?:\\.${D}+)?)\\s*(${UNITS.map(([k]) => escRe(k)).join("|")})(?![A-Za-z\\u0980-\\u09FF])`, "g");
const ABBREV_RE = new RegExp(`(?<![\\u0980-\\u09FF])(${ABBREVS.map(([k]) => escRe(k)).join("|")})(?=\\s|$|[।|,?!])`, "g");
const DECIMAL_RE = new RegExp(`(${NB}-)?(?<![০-৯0-9])(${DG})\\.(${D}+)(?![০-৯0-9])`, "g");
const FRACTION_RE = new RegExp(`(${NB}-)?(?<![০-৯0-9])(${D}+)\\/(${D}+)(?![০-৯0-9])`, "g");
const TATSAMA_ORD_RE = new RegExp(`(?<![০-৯0-9])(${D}{1,2})(ম|য়|র্থ|ষ্ঠ|শ)(?=\\s|$|[।|,?!])`, "g");
const TOMO_ORD_RE = new RegExp(`(?<![০-৯0-9])(${D}+)তম(?=\\s|$|[।|,?!])`, "g");
const NEG_NUM_RE = new RegExp(`${NB}-(${DG})(?=\\s|$|[।|,?!)\\]}])`, "g");
const CARDINAL_RE = new RegExp(`(?<![০-৯0-9])(${DG})(?![০-৯0-9])`, "g");
const DOTTED_ACRONYM_RE = /\b(?:[A-Za-z]\.){2,6}/g, LATIN_BN_HYPHEN_RE = /\b([A-Za-z]{2,})-([\u0980-\u09FF]+)/g;
const ALNUM_SPLIT_RE = /(?<![A-Za-z০-৯0-9])([A-Za-z]+)-?([0-9০-৯]+)(?![A-Za-z০-৯0-9])|(?<![A-Za-z০-৯0-9])([0-9০-৯]+)-?([A-Za-z]+)(?![A-Za-z০-৯0-9])/g, LATIN_TOKEN_RE = /\b[A-Za-z]+\b/g;

export function normalizeText(text, { expandLatin = true, yearCenturyStyle = true } = {}, trace = null) {
  const sub = (str, re, stage, fn) => str.replace(re, (...a) => { const m = a[0], rep = fn(...a); if (rep !== m) trace?.push({ stage, src: m, dst: rep }); return rep; });
  let out = composeNukta(String(text ?? "").replace(INVISIBLE_CONTROL_RE, "").normalize("NFC")).replace(/।।/g, "॥").replace(/\|\|/g, "॥");
  if (out.includes(ZWJ) || out.includes(ZWNJ)) out = out.replaceAll(RY_SEQ, "\uE000").replaceAll(ZWJ, "").replaceAll(ZWNJ, "").replaceAll("\uE000", RY_SEQ);

  const phFn = (m) => (m.startsWith("+") ? "প্লাস " : "") + digitsToBangla(m);
  for (const re of [PHONE_BD_RE, PHONE_INTL_RE, PHONE_ZERO_LONG_RE]) out = sub(out, re, "phone", phFn);
  out = sub(out, CURR_PREFIX_RE, "currency", (_m, neg, sym, iP, fP, sc) => (neg ? "মাইনাস " : "") + expandCurrency(sym, iP, fP || null, sc || null));
  out = sub(out, CURR_POSTFIX_RE, "currency", (_m, neg, iP, fP, sym) => (neg ? "মাইনাস " : "") + expandCurrency(sym, iP, fP || null, null));
  out = sub(out, TIME_RE, "time", (_m, h, min, sec, ap) => {
    const p = [`${numberToBangla(Number(toAsciiDigits(h)))}টা`], mm = Number(toAsciiDigits(min)), ss = sec ? Number(toAsciiDigits(sec)) : 0;
    if (mm > 0) p.push(numberToBangla(mm)); if (ss > 0) p.push(`${numberToBangla(ss)} সেকেন্ড`); if (ap) p.push(ap.toUpperCase() === "AM" ? "এ এম" : "পি এম");
    return p.join(" ");
  });
  out = sub(out, DATE_ISO_RE, "date", (m, y, _s, mo, d) => { const yy = Number(toAsciiDigits(y)), mm = Number(toAsciiDigits(mo)), dd = Number(toAsciiDigits(d)); return (yy < 1000 || yy > 2999 || mm < 1 || mm > 12 || dd < 1 || dd > 31) ? m : `${ordinalToBangla(dd, "date")} ${MONTH_NAMES[mm]} ${yearToBangla(yy, yearCenturyStyle)}`; });
  out = sub(out, DATE_NUM_RE, "date", (m, d, mo, y) => { const dd = Number(toAsciiDigits(d)), mm = Number(toAsciiDigits(mo)), yy = Number(toAsciiDigits(y)); return (dd < 1 || dd > 31 || mm < 1 || mm > 12) ? m : `${ordinalToBangla(dd, "date")} ${MONTH_NAMES[mm]} ${yearToBangla(yy, yearCenturyStyle)}`; });
  out = sub(out, DATE_ORD_RE, "date_ordinal", (m, d) => { const dd = Number(toAsciiDigits(d)); return (dd < 1 || dd > 31) ? m : ordinalToBangla(dd, "date"); });
  out = sub(out, YEAR_AFTER_MONTH_RE, "year", (m, mon, y) => { const yy = Number(toAsciiDigits(y)); return (yy < 1000 || yy > 2199) ? m : `${mon} ${yearToBangla(yy, yearCenturyStyle)}`; });
  out = sub(out, YEAR_BEFORE_SAL_RE, "year", (m, y, suf) => { const yy = Number(toAsciiDigits(y)); return (yy < 1000 || yy > 2199) ? m : `${yearToBangla(yy, yearCenturyStyle)} ${suf}`; });
  out = sub(out, PCT_RE, "percent", (_m, neg, raw) => `${neg ? "মাইনাস " : ""}${raw.includes(".") ? decimalToBangla(...raw.split(".")) : numberToBangla(Number(toAsciiDigits(raw).replace(/,/g, "")))} শতাংশ`);
  out = sub(out, RANGE_RE, "range", (_m, a, b) => `${numberToBangla(Number(toAsciiDigits(a)))} থেকে ${numberToBangla(Number(toAsciiDigits(b)))}`);
  out = sub(out, UNIT_RE, "unit", (_m, num, u) => `${num} ${UNIT_MAP[u]}`);
  out = sub(out, ABBREV_RE, "abbrev", (_m, ab) => ABBREV_MAP[ab]);
  out = sub(out, DECIMAL_RE, "decimal", (_m, neg, a, b) => (neg ? "মাইনাস " : "") + decimalToBangla(a, b));
  out = sub(out, FRACTION_RE, "fraction", (_m, neg, a, b) => `${neg ? "মাইনাস " : ""}${numberToBangla(Number(toAsciiDigits(a)))} বাই ${numberToBangla(Number(toAsciiDigits(b)))}`);
  out = sub(out, TATSAMA_ORD_RE, "ordinal", (m, d) => { const n = Number(toAsciiDigits(d)); return (n < 1 || n > 20) ? m : ordinalToBangla(n, "tatsama"); });
  out = sub(out, TOMO_ORD_RE, "ordinal", (_m, d) => `${numberToBangla(Number(toAsciiDigits(d)))}তম`);
  out = sub(out, NEG_NUM_RE, "negative", (_m, d) => `মাইনাস ${numberToBangla(Number(toAsciiDigits(d).replace(/,/g, "")))}`);
  if (expandLatin) {
    out = sub(out, DOTTED_ACRONYM_RE, "latin_acronym", (m) => spellAcronym(m.replace(/\./g, "")));
    out = sub(out, LATIN_BN_HYPHEN_RE, "latin_bn_suffix", (_m, lat, bn) => `${expandLatinToken(lat)} ${bn}`);
    out = sub(out, ALNUM_SPLIT_RE, "alphanumeric", (_m, w1, n1, n2, w2) => w1 !== undefined ? `${expandLatinToken(w1)} ${numberToBangla(Number(toAsciiDigits(n1)))}` : `${numberToBangla(Number(toAsciiDigits(n2)))} ${expandLatinToken(w2)}`);
    out = sub(out, LATIN_TOKEN_RE, "latin", (m) => expandLatinToken(m));
  }
  out = sub(out, CARDINAL_RE, "cardinal", (_m, raw) => { const a = toAsciiDigits(raw), c = a.replace(/,/g, ""); return !a.includes(",") && c.length > 12 ? digitsToBangla(c) : numberToBangla(Number(c)); });
  return composeNukta(out).replace(/\s+/g, " ").trim();
}
