/**
 * 1:1 JavaScript port of shobdo_voice/text.py: Standard Colloquial Bengali phonological front-end (v1 + v2.0).
 * Worker-safe (no window/document). License: Apache-2.0
 */
import { normalizeText } from "./normalizer.js";
import { PHONOLOGY_V2_DATA } from "./phonology_v2_data.js";
import { pyJsonDumpsSorted, sha256HexSync } from "./shared.js";

export const PAD = "<pad>", BOS = "<bos>", EOS = "<eos>", SP = "<sp>", UNK = "<unk>", DANDA = "|", DOUBLE_DANDA = "||";
export const SPECIALS = [PAD, BOS, EOS, SP, UNK], PUNCTUATION = [",", "?", "!", DANDA, DOUBLE_DANDA];
export const ORAL_VOWELS = ["O", "o", "a", "i", "u", "e", "E", "oi", "ou"], NASAL_VOWELS = ["O~", "o~", "a~", "i~", "u~", "e~", "E~"], VOWELS = [...ORAL_VOWELS, ...NASAL_VOWELS];
export const CONSONANTS = ["k", "g", "N", "c", "j", "w", "q", "R", "t", "d", "n", "p", "b", "m", "y", "r", "l", "S", "s", "h"], PHONES = [...VOWELS, ...CONSONANTS];
export const SYMBOLS_V1 = [...SPECIALS, ...PUNCTUATION, ...PHONES], SYMBOLS = SYMBOLS_V1, SYMBOL_TO_ID = Object.fromEntries(SYMBOLS_V1.map((s, i) => [s, i]));
export const EN_VOWELS_V2 = ["I", "U", "@", "3", "V", "A", "ai", "au", "ei"], EN_CONSONANTS_V2 = ["f", "v", "T", "D", "z", "Z", "r\\", "W", "L"], EXTRA_V2 = ["oi~", "ou~", "<br>"];
export const SYMBOLS_V2 = [...SYMBOLS_V1, ...EN_VOWELS_V2, ...EN_CONSONANTS_V2, ...EXTRA_V2], SYMBOL_TO_ID_V2 = Object.fromEntries(SYMBOLS_V2.map((s, i) => [s, i]));
export const VOWELS_V2 = [...VOWELS, ...EN_VOWELS_V2, "oi~", "ou~"], CONSONANTS_V2 = [...CONSONANTS, ...EN_CONSONANTS_V2], PHONES_V2 = [...VOWELS_V2, ...CONSONANTS_V2];
export const VOWEL_SET = new Set(VOWELS), VOWEL_SET_V2 = new Set(VOWELS_V2), CONSONANT_SET = new Set(CONSONANTS_V2), PHONE_SET = new Set(PHONES), PHONE_SET_V2 = new Set(PHONES_V2);
export const NASAL_VOWEL_MAP = { O: "O~", o: "o~", a: "a~", i: "i~", u: "u~", e: "e~", E: "E~" }, NASAL_VOWEL_MAP_V2 = { ...NASAL_VOWEL_MAP, oi: "oi~", ou: "ou~" };

const HASANTA = "\u09cd", NUKTA = "\u09bc", CHANDRABINDU = "\u0981", ANUSVARA = "\u0982", VISARGA = "\u0983", KHANDA_TA = "\u09ce", ZWJ = "\u200d", ZWNJ = "\u200c", RY_SEQ = "র" + ZWJ + HASANTA + "য";
const IND_V = { "অ": ["O"], "আ": ["a"], "ই": ["i"], "ঈ": ["i"], "উ": ["u"], "ঊ": ["u"], "ঋ": ["r", "i"], "এ": ["e"], "ঐ": ["oi"], "ও": ["o"], "ঔ": ["ou"] };
const V_SIGNS = { "\u09be": ["a"], "\u09bf": ["i"], "\u09c0": ["i"], "\u09c1": ["u"], "\u09c2": ["u"], "\u09c3": ["r", "i"], "\u09c7": ["e"], "\u09c8": ["oi"], "\u09cb": ["o"], "\u09cc": ["ou"], "\u09d7": ["ou"] };
const C_MAP = { "ক": ["k", false], "খ": ["k", true], "গ": ["g", false], "ঘ": ["g", true], "ঙ": ["N", false], "চ": ["c", false], "ছ": ["c", true], "জ": ["j", false], "ঝ": ["j", true], "ঞ": ["n", false], "ট": ["w", false], "ঠ": ["w", true], "ড": ["q", false], "ঢ": ["q", true], "ণ": ["n", false], "ত": ["t", false], "থ": ["t", true], "দ": ["d", false], "ধ": ["d", true], "ন": ["n", false], "প": ["p", false], "ফ": ["p", true], "ব": ["b", false], "ভ": ["b", true], "ম": ["m", false], "য": ["j", false], "র": ["r", false], "ল": ["l", false], "শ": ["S", false], "ষ": ["S", false], "স": ["S", false], "হ": ["h", false], "\u09dc": ["R", false], "\u09dd": ["R", true], "\u09df": ["y", false] };
const compN = (s) => s.replace(/\u09a1\u09bc/g, "\u09dc").replace(/\u09a2\u09bc/g, "\u09dd").replace(/\u09af\u09bc/g, "\u09df");
const TAT_1 = new Set(PHONOLOGY_V2_DATA.tatsama_prefixes_1.map(compN)), TAT_2 = new Set(PHONOLOGY_V2_DATA.tatsama_prefixes_2.map(compN)), MED_O = new Set(PHONOLOGY_V2_DATA.medial_o_words.map(compN));
const CMP_1 = [...new Set(PHONOLOGY_V2_DATA.compound_first_stems.map(compN))].sort((a, b) => b.length - a.length), CMP_2 = new Set(PHONOLOGY_V2_DATA.compound_second_stems.map(compN)), HOMO = new Set(PHONOLOGY_V2_DATA.homographs.map(compN));
const LOAN_CL = new Set(PHONOLOGY_V2_DATA.loanword_final_clusters.map((c) => c.join("+"))), V2_TO_V1 = Object.fromEntries(Object.entries(PHONOLOGY_V2_DATA.v2_to_v1_map).map(([k, v]) => [SYMBOL_TO_ID_V2[k], v.map((s) => SYMBOL_TO_ID[s])]));
const FIN_O = new Set(["ছোট", "বড়", "ভাল", "কাল", "কোন", "মত", "কত", "যত", "তত", "শত", "গত", "নত", "হত", "মৃত", "হৃত", "কৃত", "ধৃত", "সত", "দৃঢ়", "গূঢ়", "প্রিয়", "শ্রেয়", "নব", "যুব", "শুভ", "তব", "মম", "পর", "দর", "হল", "গেল", "এল", "কর", "বল", "চল", "ধর", "পড়", "শোন", "দেখ", "জান", "মান", "আন", "রাখ", "থাক", "ভালো", "কালো", "কোনো", "মতো", "বার", "তের", "চৌদ্দ", "পনের", "ষোল", "সতের", "আঠার", "উনিশ", "দুটো", "তিনটে", "এত", "ওত", "যেন", "কেন", "হেন", "মেন", "নিজ"].map(compN));
const MONO_O = new Set(["মন", "বন", "জন", "ধন", "ক্ষণ", "গুণ", "পুণ্য", "চোখ", "লোক", "রোগ", "শোক", "ভোগ", "যোগ", "বোধ", "ক্রোধ", "লোভ", "ক্ষোভ", "দোষ", "রোষ", "ঘোষ", "পোষ", "ভোর", "চোর", "জোর", "ডোর", "মোর", "তোর", "ঘোর", "ছোট", "বড়", "কোন", "হল", "মতো", "মত", "কত", "যত", "তত", "এত"].map(compN));
const AE_PRE = ["এক", "এখন", "এমন", "এত", "এলাকা", "একা", "একে", "একটা", "একটি", "একজন", "কেন", "যেন", "হেন", "দেখা", "দেখে", "খেলা", "খেলে", "লেখা", "লেখে", "বেলা", "মেলা", "ফেলা", "চেনা", "চেনে", "গেল", "গেলা", "ভেলা", "ঠেলা", "কেমন", "যেমন", "তেমন", "সেমন", "বেশি", "বেশ", "নেতা", "নেওয়া", "দেওয়া", "হেলা", "সেকেলে", "এবার", "এভাবে", "এখানে", "এখনো", "এখনই", "একদম"].map(compN);
const M_KEEP = new Set(["ক", "গ", "ঙ", "ট", "ণ", "ন", "ম", "ল"]), B_KEEP = new Set(["গ", "ম", "ব"]), S_DENT = new Set(["ত", "থ", "ন", "র", "ল"]), S_STOP = new Set(["ট", "ঠ", "প", "ফ", "ক", "খ"]);
const MARKS = { "।": DANDA, "|": DANDA, ".": DANDA, "॥": DOUBLE_DANDA, ",": ",", ";": ",", ":": ",", "…": ",", "\u2013": ",", "\u2014": ",", "-": ",", "?": "?", "!": "!" };
const BN_NUMS = ("শূন্য এক দুই তিন চার পাঁচ ছয় সাত আট নয় দশ এগারো বারো তেরো চৌদ্দ পনেরো ষোলো সতেরো আঠারো উনিশ বিশ একুশ বাইশ তেইশ চব্বিশ পঁচিশ ছাব্বিশ সাতাশ আটাশ উনত্রিশ ত্রিশ একত্রিশ বত্রিশ তেত্রিশ চৌত্রিশ পঁয়ত্রিশ ছত্রিশ সাঁইত্রিশ আটত্রিশ উনচল্লিশ চল্লিশ একচল্লিশ বিয়াল্লিশ তেতাল্লিশ চুয়াল্লিশ পঁয়তাল্লিশ ছেচল্লিশ সাতচল্লিশ আটচল্লিশ উনপঞ্চাশ পঞ্চাশ একান্ন বায়ান্ন তিপ্পান্ন চুয়ান্ন পঞ্চান্ন ছাপ্পান্ন সাতান্ন আটান্ন উনষাট ষাট একষট্টি বাষট্টি তেষট্টি চৌষট্টি পঁয়ষট্টি ছেষট্টি সাতষট্টি আটষট্টি উনসত্তর সত্তর একাত্তর বাহাত্তর তিয়াত্তর চুয়াত্তর পঁচাত্তর ছিয়াত্তর সাতাত্তর আটাত্তর উনআশি আশি একাশি বিরাশি তিরাশি চুরাশি পঁচাশি ছিয়াশি সাতাশি আটাশি উননব্বই নব্বই একানব্বই বিরানব্বই তিরানব্বই চুরানব্বই পঁচানব্বই ছিয়ানব্বই সাতানব্বই আটানব্বই নিরানব্বই").split(" ");

export function numberToBangla(n) {
  if (n < 0) return "মাইনাস " + numberToBangla(-n); if (n < 100) return BN_NUMS[n]; const ps = [];
  for (const [u, nm] of [[10000000, "কোটি"], [100000, "লক্ষ"], [1000, "হাজার"], [100, "শো"]]) if (n >= u) { const q = Math.floor(n / u); n %= u; ps.push(u === 100 && q < 10 ? BN_NUMS[q] + "শো" : numberToBangla(q) + " " + nm); }
  if (n > 0) ps.push(BN_NUMS[n]); return ps.join(" ");
}
export function normalizeBangla(text) {
  let out = compN(text.normalize("NFC")).replace(/।।/g, "॥").replace(/\|\|/g, "॥").replaceAll(RY_SEQ, "\uE000").replace(new RegExp(`[${ZWJ}${ZWNJ}]`, "g"), "").replace(/\uE000/g, RY_SEQ);
  out = out.replace(/[০-৯0-9]+/g, (m) => { const a = m.replace(/[০-৯]/g, (d) => String(d.charCodeAt(0) - 0x09e6)); return a.length > 9 ? [...a].map((d) => BN_NUMS[Number(d)]).join(" ") : numberToBangla(Number(a)); });
  return compN(out).replace(/['"`´‘’‚‛“”„‟«»‹›()[\]{}]/g, "").replace(/\s+/g, " ").trim();
}
export function validateSchemaIds(ids, expS = 1) { const lim = expS === 1 ? SYMBOLS_V1.length : SYMBOLS_V2.length; for (const tid of ids) if (tid < 0 || tid >= lim) throw new Error(expS === 1 && tid < SYMBOLS_V2.length ? "Checkpoint expects schema=1 (46 symbols); pass schema=1 or projectV2ToV1()" : `Token ID ${tid} out of range for schema=${expS} (vocab=${lim})`); }
export function projectV2ToV1(ids) { const o = []; for (const tid of ids) { if (tid >= 0 && tid < SYMBOLS_V1.length) o.push(tid); else if (V2_TO_V1[tid]) o.push(...V2_TO_V1[tid]); else throw new Error(`Unknown schema=2 token ID: ${tid}`); } return o; }

function segmentAksharas(word) {
  const units = [], unknown = [], n = word.length;
  for (let i = 0; i < n; ) {
    const ch = word[i];
    if (word.startsWith(RY_SEQ, i)) { const s = i; i += 4; let vs = null, ns = false; if (i < n && V_SIGNS[word[i]]) { vs = word[i]; i++; } if (i < n && word[i] === CHANDRABINDU) { ns = true; i++; } units.push({ kind: "C", consonants: ["র", "য"], vowelSign: vs, hasantaEnd: false, nasal: ns, rySpecial: true, raw: word.slice(s, i) }); }
    else if (IND_V[ch]) { const s = i; i++; let ns = false; if (i < n && word[i] === CHANDRABINDU) { ns = true; i++; } units.push({ kind: "V", letter: ch, consonants: [], vowelSign: null, hasantaEnd: false, nasal: ns, rySpecial: false, raw: word.slice(s, i) }); }
    else if (C_MAP[ch]) { const s = i, cs = [ch]; i++; let he = false, vs = null, ns = false; while (i < n && word[i] === HASANTA) { if (i + 1 < n && C_MAP[word[i + 1]]) { cs.push(word[i + 1]); i += 2; } else { he = true; i++; break; } } if (!he && i < n && V_SIGNS[word[i]]) { vs = word[i]; i++; } if (i < n && word[i] === CHANDRABINDU) { ns = true; i++; } if (i < n && word[i] === NUKTA) i++; units.push({ kind: "C", consonants: cs, vowelSign: vs, hasantaEnd: he, nasal: ns, rySpecial: false, raw: word.slice(s, i) }); }
    else if (ch === KHANDA_TA || ch === ANUSVARA || ch === VISARGA) { units.push({ kind: ch === KHANDA_TA ? "K" : ch === ANUSVARA ? "M" : "H", consonants: [], vowelSign: null, hasantaEnd: true, nasal: false, rySpecial: false, raw: ch }); i++; }
    else if (ch === CHANDRABINDU) { if (units.length) units[units.length - 1].nasal = true; i++; }
    else if (ch === ZWJ || ch === ZWNJ || ch === NUKTA || ch === "\u09f7" || ch === "\u09fa") i++;
    else { const cp = String.fromCodePoint(word.codePointAt(i)); unknown.push(cp); units.push({ kind: "U", consonants: [], vowelSign: null, hasantaEnd: false, nasal: false, rySpecial: false, raw: cp }); i += cp.length; }
  }
  return { units, unknown };
}
const emit1 = (l, sc, lS) => (sc === 2 && l === "ফ") ? ["f"] : (lS && l === "স") ? ["s"] : (() => { const [b, a] = C_MAP[l]; return a ? [b, "h"] : [b]; })();
const emitC = (l, nx = null, ctx = true, sc = 1, lS = false) => (!nx && !ctx) ? (() => { const [b, a] = C_MAP[l]; return a ? [b, "h"] : [b]; })() : (ctx && nx && (((l === "স" || l === "শ") && S_DENT.has(nx)) || (l === "স" && S_STOP.has(nx)))) ? ["s"] : (ctx && nx && C_MAP[l][1] && nx !== "র" && nx !== "ল") ? [sc === 2 && l === "ফ" ? "f" : C_MAP[l][0]] : emit1(l, sc, lS);
const nasV = (a, sc = 1) => { const m = sc === 2 ? NASAL_VOWEL_MAP_V2 : NASAL_VOWEL_MAP; for (let i = a.length - 1; i >= 0; i--) if (m[a[i]]) { a[i] = m[a[i]]; return true; } return false; };
const hasHiV = (u) => Boolean(u && ((u.kind === "V" && ["ই", "ঈ", "উ", "ঊ", "ঋ"].includes(u.letter)) || (u.kind === "C" && ["\u09bf", "\u09c0", "\u09c1", "\u09c2", "\u09c3"].includes(u.vowelSign))));
const hasKshaGya = (u) => Boolean(u && u.kind === "C" && u.consonants.length >= 2 && ((u.consonants[0] === "ক" && u.consonants[1] === "ষ") || (u.consonants[0] === "জ" && u.consonants[1] === "ঞ")));
const splitCmp = (w) => { if (w.length < 4) return null; for (const f of CMP_1) if (w.length > f.length + 1 && w.startsWith(f) && CMP_2.has(w.slice(f.length))) return [f, w.slice(f.length)]; return null; };
const isLoanW = (w, us) => w.includes("\u09cdয\u09be") || w.includes(RY_SEQ) || (us.some((u) => u.kind === "C" && u.consonants.includes("ফ")) && us.some((u) => u.kind === "C" && u.consonants.length === 1 && u.consonants[0] === "স")) || (() => { const lu = us[us.length - 1]; return Boolean(lu?.kind === "C" && lu.consonants.length >= 2 && (["ট", "ঠ", "ড", "ঢ"].includes(lu.consonants[lu.consonants.length - 1]) || LOAN_CL.has(lu.consonants.join("+")))); })();
const isLoanFin = (cs, w) => cs.length >= 2 && (["ট", "ঠ", "ড", "ঢ"].includes(cs[cs.length - 1]) || LOAN_CL.has(cs.join("+")) || (cs.length === 2 && cs[0] === "ঙ" && cs[1] === "ক" && w.includes("\u09cdয\u09be")));
const tatBlk = (us, i) => us.length >= 4 && ((i === 1 && (TAT_2.has(us[0].raw + us[1].raw) || TAT_1.has(us[0].raw))) || (i === 2 && TAT_2.has(us[0].raw + us[1].raw)));
function weightsForPhones(ps, sc = 1) {
  const vs = sc === 2 ? VOWEL_SET_V2 : VOWEL_SET, vP = []; for (let i = 0; i < ps.length; i++) if (vs.has(ps[i])) vP.push(i);
  const w = new Array(ps.length).fill(0); for (let s = 0; s < vP.length; s++) { const vI = vP[s], nv = s + 1 < vP.length ? vP[s + 1] : ps.length; let cd = 0; for (let k = vI + 1; k < nv; k++) if (CONSONANT_SET.has(ps[k]) && ps[k] !== "h") cd++; w[vI] = (s === 0 || cd >= 2 || (s === vP.length - 1 && cd >= 1)) ? 2 : 1; }
  return w;
}
function analyzeStem(word, mode = "phonological", trace = null, { rules = "v2", schema = 1 } = {}) {
  const { units, unknown } = segmentAksharas(word); if (!units.length) return { phones: [], weights: [], unknown };
  const isP = mode === "phonological", isV2 = rules === "v2" && isP, loan = isV2 ? isLoanW(word, units) : false, vset = schema === 2 ? VOWEL_SET_V2 : VOWEL_SET;
  const phones = [], vRecs = [], nU = units.length, isFinO = FIN_O.has(word), isMono = MONO_O.has(word), isAe = AE_PRE.some((p) => word === p || (p.length >= 3 && word.startsWith(p)));
  let prevDrop = false;
  for (let i = 0; i < nU; i++) {
    const u = units[i], iF = i === 0, iL = i === nU - 1, nx = i + 1 < nU ? units[i + 1] : null, pv = i > 0 ? units[i - 1] : null;
    if (u.kind === "U" || u.kind === "K" || u.kind === "M") { if (u.kind === "U") phones.push(UNK); else if (u.kind === "K") { phones.push("t"); trace?.push({ unit: u.raw, rule: "khanda_ta", detail: "ৎ -> coda /t/ (no schwa)" }); } else phones.push("N"); prevDrop = false; continue; }
    if (u.kind === "H") { prevDrop = false; if (isP && nx?.kind === "C" && nx.consonants.length) { const [b] = C_MAP[nx.consonants[0]]; phones.push(b); trace?.push({ unit: u.raw, rule: "visarga_gemination", detail: `ঃ geminates following /${b}/` }); } else phones.push("h"); continue; }
    if (u.kind === "V") {
      prevDrop = false; let vs = [...IND_V[u.letter]], vo = "ind_v"; const enc = iL && !iF && (u.letter === "ই" || u.letter === "ও");
      if (isP) { if (u.letter === "অ" && ((nx && (hasHiV(nx) || hasKshaGya(nx))) || isMono)) { vs = ["o"]; trace?.push({ unit: u.raw, rule: "vowel_harmony", detail: "অ -> /o/ before high vowel or ক্ষ/জ্ঞ" }); } else if (u.letter === "এ" && iF && isAe && !hasHiV(nx)) { vs = ["E"]; vo = "ae_lower"; trace?.push({ unit: u.raw, rule: "ae_lowering", detail: "এ -> /æ/ (open front lowering)" }); } }
      if (u.nasal) nasV(vs, schema); for (const p of vs) { phones.push(p); if (vset.has(p)) vRecs.push([phones.length - 1, Boolean((nx && (nx.kind === "K" || nx.kind === "M")) || (nx?.kind === "C" && nx.consonants.length >= 2)), vo, i, enc]); }
      continue;
    }
    const cs = u.consonants; let vsign = u.vowelSign, nasal = u.nasal, gemPrevN = false, fAe = false, em = [];
    const iyaFin = isV2 && iL && !iF && cs.length === 1 && cs[0] === "\u09df" && vsign === null && !u.hasantaEnd && pv?.kind === "C" && pv.vowelSign === "\u09c0";
    if (mode === "naive") for (let ci = 0; ci < cs.length; ci++) em.push(...emitC(cs[ci], cs[ci + 1] || null, false, 1, false));
    else if (cs.length === 1 && cs[0] === "\u09df" && (vsign !== null || iyaFin) && phones.length && vset.has(phones[phones.length - 1])) trace?.push({ unit: u.raw, rule: "intervocalic_y_hiatus", detail: "silent intervocalic orthographic য় glide" });
    else if (cs.length === 1) em = emit1(cs[0], schema, isV2 && cs[0] === "স" && loan && (iL || iF || !nx));
    else if (u.rySpecial) { em = ["r", "y"]; if (vsign === null || vsign === "\u09be") fAe = true; trace?.push({ unit: u.raw, rule: "ry_cluster", detail: "র‍্য -> /r y æ/" }); }
    else if (cs.length === 2 && cs[0] === "ক" && cs[1] === "ষ") { em = iF ? ["k", "h"] : ["k", "k", "h"]; trace?.push({ unit: u.raw, rule: iF ? "ksha_initial" : "ksha_medial", detail: iF ? "initial ক্ষ -> /kʰ/" : "medial ক্ষ -> geminate /kkʰ/" }); }
    else if (cs.length === 3 && cs[0] === "ক" && cs[1] === "ষ" && (cs[2] === "ম" || cs[2] === "য")) { em = ["k", "k", "h"]; if (cs[2] === "ম") nasal = true; trace?.push({ unit: u.raw, rule: cs[2] === "ম" ? "kshma" : "kshya", detail: cs[2] === "ম" ? "ক্ষ্ম -> /kkʰ/ + nasalization" : "ক্ষ্য -> /kkʰ/" }); }
    else if (cs.length === 2 && cs[0] === "জ" && cs[1] === "ঞ") { em = iF ? ["g"] : ["g", "g"]; if (iF && vsign === "\u09be") fAe = true; nasal = true; trace?.push({ unit: u.raw, rule: iF ? "gya_initial" : "gya_medial", detail: iF ? "initial জ্ঞ -> /gæ̃/" : "medial জ্ঞ -> geminate /gg/ + nasalization" }); }
    else if (cs.length === 2 && cs[0] === "হ" && cs[1] === "ম") { em = ["m", "m", "h"]; trace?.push({ unit: u.raw, rule: "hma", detail: "হ্ম -> /mmʰ/" }); }
    else if (cs.length === 2 && cs[0] === "হ" && cs[1] === "য") { if (iF) { em = ["h"]; if (vsign === null || vsign === "\u09be") fAe = true; trace?.push({ unit: u.raw, rule: "hya_initial", detail: "initial হ্য -> /hæ/" }); } else { em = ["j", "j", "h"]; trace?.push({ unit: u.raw, rule: "hya", detail: "হ্য -> /dʒdʒʰ/" }); } }
    else if (cs.length === 2 && cs[0] === "হ" && (cs[1] === "ন" || cs[1] === "ণ" || cs[1] === "ল")) { const k = cs[1] === "ল" ? "l" : "n"; em = [k, k, "h"]; trace?.push({ unit: u.raw, rule: k === "l" ? "hla" : "hna", detail: k === "l" ? "হ্ল -> /llʰ/" : `হ\u09cd${cs[1]} -> /nnʰ/` }); }
    else if (cs.length === 2 && cs[0] === "ষ" && cs[1] === "ণ") em = ["S", "n"];
    else if (cs.length === 2 && cs[1] === "য" && cs[0] !== "র") { const c0 = cs[0]; if (iF) { em = emit1(c0, schema, false); if (vsign === null || vsign === "\u09be") { if ((isV2 ? vsign === null : true) && hasHiV(nx)) { vsign = "\u09c7"; trace?.push({ unit: u.raw, rule: "jophola_initial_raised", detail: `initial ${c0}্য before high vowel -> /e/` }); } else { fAe = true; trace?.push({ unit: u.raw, rule: "jophola_initial_ae", detail: `initial ${c0}্য -> /æ/` }); } } } else if (pv?.hasantaEnd) { em = emit1(c0, schema, false); trace?.push({ unit: u.raw, rule: "jophola_post_coda", detail: `post-coda ${c0}্য -> non-geminate` }); } else { const [b, a] = C_MAP[c0]; em = a ? [b, b, "h"] : [b, b]; trace?.push({ unit: u.raw, rule: "jophola_geminate", detail: `medial ${c0}্য -> geminate /${b}${b}/` }); } }
    else if (cs.length === 2 && (cs[1] === "ব" || cs[1] === "ম") && cs[0] !== "র") { const c0 = cs[0], isM = cs[1] === "ম", phN = isM ? "mophola" : "bophola"; if (iF) { em = emit1(c0, schema, false); if (isM) nasal = true; trace?.push({ unit: u.raw, rule: `${phN}_initial`, detail: isM ? `initial ${c0}্ম -> silent ম + nasalization` : `initial ${c0}্ব -> silent ব` }); } else if (isM ? M_KEEP.has(c0) : (B_KEEP.has(c0) || (c0 === "দ" && word.startsWith("উদ")))) em = [...emit1(c0, schema, false), isM ? "m" : "b"]; else if (pv?.hasantaEnd) { em = emit1(c0, schema, false); if (isM) nasal = true; trace?.push({ unit: u.raw, rule: `${phN}_post_coda`, detail: `post-coda ${u.raw} -> non-geminate` }); } else { const [b, a] = C_MAP[c0]; em = a ? [b, b, "h"] : [b, b]; if (isM) { nasal = true; gemPrevN = true; } trace?.push({ unit: u.raw, rule: `${phN}_geminate`, detail: isM ? `medial ${c0}্ম -> geminate /${b}${b}/ + nasalization` : `medial ${c0}্ব -> geminate /${b}${b}/` }); } }
    else { let ec = cs; if (cs.length >= 3 && (cs[cs.length - 1] === "য" || (cs[cs.length - 1] === "ব" && !B_KEEP.has(cs[cs.length - 2])))) { if (cs[cs.length - 1] === "য" && iF && (vsign === null || vsign === "\u09be")) fAe = true; ec = cs.slice(0, -1); } for (let ci = 0; ci < ec.length; ci++) em.push(...emitC(ec[ci], ec[ci + 1] || null, true, schema, isV2 && loan && ec[ci] === "স")); }
    phones.push(...em);
    let vs = [], vo = "vsign";
    if (u.hasantaEnd) vs = []; else if (fAe) { vs = ["E"]; vo = "force_ae"; } else if (vsign !== null) { vs = [...V_SIGNS[vsign]]; if (isP && vsign === "\u09c7" && iF && isAe && !hasHiV(nx)) { vs = ["E"]; vo = "ae_lower"; trace?.push({ unit: u.raw, rule: "ae_lowering", detail: "ে -> /æ/ (front-low stem)" }); } } else if (!isP) { vs = ["O"]; vo = "inherent"; }
    else {
      vo = "inherent"; let drop = false, raise = false;
      if (iL && !iF) {
        if (iyaFin) { raise = true; trace?.push({ unit: u.raw, rule: "tatsama_final_iya", detail: "kept final /o/ in -ঈয় suffix" }); }
        else if (cs.length >= 2) { if (isV2 && isLoanFin(cs, word)) { drop = true; trace?.push({ unit: u.raw, rule: "loanword_cluster_final_drop", detail: `dropped final schwa on loanword cluster ${u.raw}` }); } else { raise = true; trace?.push({ unit: u.raw, rule: "final_schwa_kept_conjunct", detail: "kept final /o/ after consonant cluster or visarga" }); } }
        else if (pv?.kind === "H") { raise = true; trace?.push({ unit: u.raw, rule: "final_schwa_kept_conjunct", detail: "kept final /o/ after consonant cluster or visarga" }); }
        else if (cs.length === 1 && cs[0] === "হ") raise = true;
        else if (isV2 && nU >= 3 && ((cs.length === 1 && cs[0] === "ত" && pv?.kind === "C" && (pv.vowelSign === "\u09bf" || (pv.consonants.length === 1 && pv.consonants[0] === "হ" && pv.vowelSign === null))) || (cs.length === 1 && (cs[0] === "ম" || cs[0] === "র") && pv?.kind === "C" && pv.consonants.length === 1 && pv.consonants[0] === "ত" && pv.vowelSign === null) || (nU >= 4 && cs.length === 1 && cs[0] === "\u09df" && pv?.kind === "C" && pv.consonants.length === 1 && pv.consonants[0] === "ম" && pv.vowelSign === null))) { raise = true; trace?.push({ unit: u.raw, rule: "tatsama_final_o_suffix", detail: `kept final /o/ on tatsama suffix ${u.raw}` }); }
        else if (isFinO) { raise = true; trace?.push({ unit: u.raw, rule: "final_schwa_lexical", detail: `kept final /o/ in lexicalized '${word}'` }); }
        else { drop = true; trace?.push({ unit: u.raw, rule: "schwa_deletion_final", detail: cs.length === 1 && cs[0] === "\u09df" && pv?.kind === "C" && pv.vowelSign === null ? "dropped word-final schwa after য়" : `অ-লোপ: dropped word-final schwa on ${u.raw}` }); }
      } else if (i === nU - 2 && !iF && cs.length === 1 && cs[0] !== "হ" && (!pv || pv.kind !== "H") && nx?.kind === "V" && (nx.letter === "ও" || nx.letter === "ই")) { drop = true; trace?.push({ unit: u.raw, rule: "schwa_deletion_enclitic", detail: `অ-লোপ: dropped schwa before enclitic ${nx.letter}` }); }
      else if (!iF && !iL) { const pHV = pv !== null && !pv.hasantaEnd && (pv.kind === "V" || pv.kind === "C") && !prevDrop, lu = units[nU - 1], gLE = nx && nx.vowelSign === "\u09c7" && !["দ", "ক", "ছ", "ব", "ল"].includes(nx.consonants[0]) && (i === nU - 2 || (i === nU - 3 && lu.kind === "C" && lu.consonants.length === 1 && lu.consonants[0] === "র" && lu.vowelSign === null)); if (cs.length === 1 && pHV && nx?.kind === "C" && nx.consonants.length === 1 && nx.vowelSign !== null && !(isV2 && tatBlk(units, i)) && nU >= 3 && ((i === 1 && (pv.kind === "V" || pv.vowelSign !== null || nU >= 4 || (["\u09c7", "\u09bf", "\u09cb"].includes(nx.vowelSign) && (nx.consonants[0] === "ছ" || (["র", "ল", "\u09dc"].includes(cs[0]) && ["ত", "ব", "ল"].includes(nx.consonants[0])))))) || (i >= 2 && !gLE))) { drop = true; trace?.push({ unit: u.raw, rule: "schwa_deletion_medial", detail: `অ-লোপ: dropped medial schwa in ${u.raw}` }); } }
      if (!drop) {
        if (nx && (hasHiV(nx) || hasKshaGya(nx))) { raise = true; trace?.push({ unit: u.raw, rule: "vowel_harmony", detail: `স্বরসঙ্গতি: ${u.raw} অ -> /o/ before high vowel/ক্ষ/জ্ঞ` }); }
        else if (iF && cs.length >= 2 && cs[1] === "র") { raise = true; trace?.push({ unit: u.raw, rule: "rphola_raise_o", detail: `initial র-ফলা raises ${u.raw} অ -> /o/` }); }
        else if (iF && isMono) { raise = true; trace?.push({ unit: u.raw, rule: "lexical_raise_o", detail: `raised অ -> /o/ in '${word}'` }); }
        else if (isV2 && !iF && !iL && ((nx && (nx.kind === "V" || (nx.kind === "C" && nx.vowelSign !== null))) || MED_O.has(word))) { raise = true; trace?.push({ unit: u.raw, rule: "tatsama_medial_raise_o", detail: `retained non-initial open অ -> /o/ in ${u.raw}` }); }
        else if (!iF && iL) raise = true;
        vs = raise ? ["o"] : ["O"];
      }
    }
    if (isP && !vs.length && cs.length === 1 && C_MAP[cs[0]][1] && !(isV2 && cs[0] === "ফ")) { phones.pop(); trace?.push({ unit: u.raw, rule: "coda_deaspiration", detail: `coda deaspiration on ${u.raw}` }); }
    prevDrop = !vs.length && !u.hasantaEnd;
    if (nasal && vs.length) nasV(vs, schema); else if ((nasal || gemPrevN) && !vs.length) nasV(phones, schema);
    for (const p of vs) { phones.push(p); if (vset.has(p)) vRecs.push([phones.length - 1, Boolean((nx && (nx.kind === "K" || nx.kind === "M")) || (nx?.kind === "C" && nx.consonants.length >= 2)), vo, i, false]); }
  }
  if (isV2 && vRecs.length >= 2) {
    const hi = new Array(vRecs.length).fill(false); let seen = false;
    for (let si = vRecs.length - 1; si >= 0; si--) { const [vI, , , , enc] = vRecs[si]; hi[si] = seen; if (!enc && ["i", "u", "i~", "u~"].includes(phones[vI])) seen = true; else if (phones[vI] !== "e" && phones[vI] !== "e~") seen = false; }
    for (let si = vRecs.length - 2; si >= 0; si--) { const [vI, , org] = vRecs[si], [nI, , , , nE] = vRecs[si + 1], cur = phones[vI], nxt = phones[nI]; if (si === 0 && org === "inherent" && (cur === "O" || cur === "O~") && ((!nE && ["i", "u", "i~", "u~"].includes(nxt)) || ((nxt === "e" || nxt === "e~") && hi[si]))) { phones[vI] = cur.endsWith("~") ? "o~" : "o"; trace?.push({ unit: word, rule: "regressive_verb_harmony", detail: "post-deletion syllable harmony O -> /o/" }); } else if (si === 0 && org === "ae_lower" && (cur === "E" || cur === "E~") && hi[si]) { phones[vI] = cur.endsWith("~") ? "e~" : "e"; trace?.push({ unit: word, rule: "ae_harmony_cancel", detail: "high vowel cancels front lowering E -> /e/" }); } }
  }
  const weights = new Array(phones.length).fill(0);
  for (let si = 0; si < vRecs.length; si++) { const [vI, cl] = vRecs[si], nv = si + 1 < vRecs.length ? vRecs[si + 1][0] : phones.length; let cd = 0; for (let k = vI + 1; k < nv; k++) if (CONSONANT_SET.has(phones[k]) && phones[k] !== "h") cd++; weights[vI] = (cl || si === 0 || cd >= 2 || (si === vRecs.length - 1 && cd >= 1)) ? 2 : 1; }
  return { phones, weights, unknown };
}
export function wordToPhonemes(rawWord, mode = "phonological", trace = null, { rules = "v2", schema = 1 } = {}) {
  const word = compN(rawWord);
  if (rules === "v2" && mode === "phonological") { const sp = splitCmp(word); if (sp) { trace?.push({ unit: word, rule: "compound_split", detail: `compound split: ${sp[0]} + ${sp[1]}` }); const l = analyzeStem(sp[0], mode, trace, { rules, schema }), r = analyzeStem(sp[1], mode, trace, { rules, schema }); return { phones: [...l.phones, ...r.phones], weights: [...l.weights, ...r.weights], unknown: [...l.unknown, ...r.unknown] }; } }
  return analyzeStem(word, mode, trace, { rules, schema });
}
const PIECE_RE = /(\s+|[।|.॥,;:…\u2013\u2014\-?!])/, HYPH_RE = /(?<=[^\s-])-(?=[^\s-])/g;
export function phonemize(text, mode = "phonological", { rules = "v2", schema = 1, normalize = false, g2pFallback = null } = {}) {
  if (schema !== 1 && schema !== 2) throw new Error(`Unsupported schema=${schema}; expected 1 or 2`);
  let cl = normalize ? normalizeText(text).replace(/[()[\]{}]+/g, " ").replace(/['"`´‘’‚‛“”„‟«»‹›()[\]{}]/g, "").replace(/\s+/g, " ").trim() : normalizeBangla(text);
  if (!cl) throw new Error("nothing to pronounce"); if (rules === "v2") cl = cl.replace(HYPH_RE, " ");
  const s2i = schema === 2 ? SYMBOL_TO_ID_V2 : SYMBOL_TO_ID, pset = schema === 2 ? PHONE_SET_V2 : PHONE_SET, symbols = [BOS], weights = [0], unknown = [], pcs = cl.split(PIECE_RE).filter(Boolean);
  for (let i = 0; i < pcs.length; i++) {
    const pc = pcs[i];
    if (/^\s+$/.test(pc)) { const l = symbols[symbols.length - 1]; if (l !== BOS && l !== SP && l !== "<br>" && !PUNCTUATION.includes(l)) { symbols.push(SP); weights.push(0); } }
    else if (MARKS[pc]) { const t = MARKS[pc]; if (symbols[symbols.length - 1] === SP) { symbols.pop(); weights.pop(); } const l = symbols[symbols.length - 1]; if (l !== t && l !== BOS) { symbols.push(t); weights.push(0); } }
    else {
      let fb = false;
      if (g2pFallback && (HOMO.has(pc) || (!splitCmp(pc) && segmentAksharas(pc).units.length >= 5))) { const c = g2pFallback(pc, pcs.slice(Math.max(0, i - 4), i).join("").trim(), pcs.slice(i + 1, i + 5).join("").trim()); if (Array.isArray(c) && c.length && c.every((s) => s2i[s] !== undefined)) { symbols.push(...c); weights.push(...weightsForPhones(c, schema)); fb = true; } }
      if (!fb) { const r = wordToPhonemes(pc, mode, null, { rules, schema }); unknown.push(...r.unknown); if (r.phones.length) { symbols.push(...r.phones); weights.push(...r.weights); } }
    }
  }
  if (symbols[symbols.length - 1] === SP) { symbols.pop(); weights.pop(); } symbols.push(EOS); weights.push(0);
  if (!symbols.some((s) => pset.has(s))) throw new Error("nothing to pronounce");
  return { symbols, ids: symbols.map((s) => s2i[s] ?? s2i[UNK]), weights, unknown };
}
export function splitUtterances(text, maxTokens = 200, { rules = "v2", normalize = true } = {}) {
  const raw = text.trim(); if (!raw) return []; const chunks = [], tLen = (s) => { try { return phonemize(s, "phonological", { rules, normalize }).ids.length; } catch { return 0; } }; let cur = [];
  for (const s of raw.split(/(?<=[।|?!॥])\s+/).map((x) => x.trim()).filter(Boolean)) {
    if (tLen(s) > maxTokens) { if (cur.length) { chunks.push(cur.join(" ")); cur = []; } for (const cl of s.split(/(?<=[,;:])\s+/).map((c) => c.trim()).filter(Boolean)) { if (tLen(cl) <= maxTokens) { chunks.push(cl); continue; } let buf = []; for (const w of cl.split(/\s+/)) { if (buf.length && tLen([...buf, w].join(" ")) > maxTokens) { chunks.push(buf.join(" ")); buf = [w]; } else buf.push(w); } if (buf.length) chunks.push(buf.join(" ")); } continue; }
    if (cur.length && tLen([...cur, s].join(" ")) > maxTokens) { chunks.push(cur.join(" ")); cur = [s]; } else cur.push(s);
  }
  if (cur.length) chunks.push(cur.join(" ")); return chunks;
}
export const VOICE_FRONTEND_FINGERPRINT = sha256HexSync(pyJsonDumpsSorted({ frontend: "shobdo-bn", frontend_version: 1, symbols: SYMBOLS_V1 }));
export const VOICE_FRONTEND_FINGERPRINT_V2 = sha256HexSync(pyJsonDumpsSorted({ frontend: "shobdo-bn", frontend_version: 2, symbols: SYMBOLS_V2 }));
export function traceText(text, { rules = "v2", schema = 1, normalize = false } = {}) {
  const cl = normalize ? normalizeText(text).replace(/[()[\]{}]+/g, " ").replace(/['"`´‘’‚‛“”„‟«»‹›()[\]{}]/g, "").replace(/\s+/g, " ").trim() : normalizeBangla(text), words = [];
  for (const pc of (rules === "v2" ? cl.replace(HYPH_RE, " ") : cl).split(PIECE_RE)) { if (!pc || /^\s+$/.test(pc) || MARKS[pc]) continue; const rl = [], ph = wordToPhonemes(pc, "phonological", rl, { rules, schema }), nv = wordToPhonemes(pc, "naive", null, { rules, schema }); words.push({ word: pc, naive: nv.phones, phonological: ph.phones, weights: ph.weights, changed: ph.phones.join(" ") !== nv.phones.join(" "), rules: rl, unknown: ph.unknown }); }
  const full = phonemize(text, "phonological", { rules, schema, normalize }); return { normalized: cl, symbols: full.symbols, weights: full.weights, words };
}
