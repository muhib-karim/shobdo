"""Zero-dependency Bangla/Banglish/English PII redactor, prompt-injection, safety & intent rules."""

from __future__ import annotations

import math
import re
from typing import Any
import unicodedata

SAFETY_LABELS: tuple[str, ...] = ("safe", "prompt_injection", "pii_leak", "hate_harassment", "fraud_scam", "self_harm_or_violence")
INTENT_LABELS: tuple[str, ...] = ("fintech_kyc", "telecom_support", "healthcare_triage", "ecommerce_order", "education_tutor", "general_qa")
PII_ENTITY_TYPES: tuple[str, ...] = ("BD_NID", "BD_PHONE", "IN_PHONE", "MOBILE_WALLET", "BANK_ACCOUNT_IBAN", "EMAIL", "DATE")
PII_BIO_LABELS: tuple[str, ...] = ("O", *(f"{p}-{t}" for t in PII_ENTITY_TYPES for p in ("B", "I")))

_BN_DIGIT_TRANS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_NUKTA_COMPOSE: tuple[tuple[str, str], ...] = (("\u09a1\u09bc", "\u09dc"), ("\u09a2\u09bc", "\u09dd"), ("\u09af\u09bc", "\u09df"))


def normalize_bengali_digits(text: str) -> str:
    return str(text or "").translate(_BN_DIGIT_TRANS)


def _normalize_match_text(text: str) -> str:
    s = unicodedata.normalize("NFC", str(text or ""))
    if "\u09bc" in s:
        for src, dst in _NUKTA_COMPOSE:
            if src in s: s = s.replace(src, dst)
    return " ".join(s.translate(_BN_DIGIT_TRANS).split()).lower()


def _bn_flex(word: str) -> str:
    return word.replace("য়", "(?:য়|য\u09bc)").replace("ড়", "(?:ড়|ড\u09bc)").replace("ঢ়", "(?:ঢ়|ঢ\u09bc)")


_EMAIL_RE = re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9])")
_WALLET_KW = r"(?:bkash|nagad|rocket|upay|mcash|surecash|tap|বিকাশ|নগদ|রকেট|উপায়|উপায়|মোবাইল[ \t]*(?:ওয়ালেট|ওয়ালেট|ব্যাংকিং))"
_MOBILE_WALLET_PREFIX_RE = re.compile(rf"{_WALLET_KW}(?:[ \t]*(?:number|no|num|account|acc|a/c|id|নং|নম্বর|একাউন্ট|অ্যাকাউন্ট))?[: \t#=-]{{0,16}}(?P<num>(?:\+?88[ \t-]?)?01[3-9](?:[ \t-]?\d){{8}}(?:-?\d(?![.\d]))?)(?!\d)", re.IGNORECASE)
_MOBILE_WALLET_SUFFIX_RE = re.compile(rf"(?<![\dA-Za-z])(?P<num>(?:\+?88[ \t-]?)?01[3-9](?:[ \t-]?\d){{8}}(?:-?\d(?![.\d]))?)(?!\d)[ \t(\[]{{1,4}}{_WALLET_KW}(?![ \t]*[:=])", re.IGNORECASE)
_IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,28}\b")
_BANK_KW = r"(?:bank[ \t]*(?:account|acct|a/c)|account(?:[ \t]*(?:no|num|number))?|a/c|acct(?:[ \t]*no)?|routing(?:[ \t]*(?:no|number))?|অ্যাকাউন্ট(?:[ \t]*(?:নং|নম্বর))?|একাউন্ট(?:[ \t]*(?:নং|নম্বর))?|হিসাব(?:[ \t]*(?:নং|নম্বর))?|ব্যাংক[ \t]*(?:হিসাব|নং|নম্বর))"
_BANK_ACCOUNT_CTX_RE = re.compile(rf"{_BANK_KW}[: \t#=-]{{0,14}}(?P<num>(?:\d[ \t-]?){{8,19}}\d)(?!\d)", re.IGNORECASE)
_BD_PHONE_RE = re.compile(r"(?<![\dA-Za-z.])(?:\+?88[ \t-]?)?0[ \t-]?1[3-9](?:[ \t-]?\d){8}(?!\d)")
_BD_PHONE_NOZERO_880_RE = re.compile(r"(?<![\dA-Za-z.])\+?880[ \t-]?1[3-9](?:[ \t-]?\d){8}(?!\d)")
_IN_PHONE_RE = re.compile(r"(?<![\dA-Za-z.])(?:\+91[ \t-]?|91[ \t-]+)[6-9](?:[ \t-]?\d){9}(?!\d)")
_IN_PHONE_CTX_RE = re.compile(r"(?:phone|mobile|mob|tel|whatsapp|contact|ফোন|মোবাইল|যোগাযোগ)(?:[ \t]*(?:no|num|number|নং|নম্বর))?[: \t#=-]{0,12}(?P<num>(?:\+?91[ \t-]?)?[6-9](?:[ \t-]?\d){9})(?!\d)", re.IGNORECASE)
_NID_KW = r"(?:smart[ \t]*(?:nid|id|card)|national[ \t]*id(?:[ \t]*card)?|voter[ \t]*id|n\.i\.d\.?|nid|স্মার্ট[ \t]*(?:কার্ড|এনআইডি|আইডি)|" + _bn_flex("জাতীয়") + r"[ \t]*" + _bn_flex("পরিচয়") + r"[ \t]*(?:পত্র)?|" + _bn_flex("পরিচয়") + r"[ \t]*পত্র|এনআইডি|ভোটার[ \t]*আইডি|আইডি)"
_BD_NID_CTX_RE = re.compile(rf"{_NID_KW}(?:[ \t]*(?:no|num|number|id|নং|নম্বর))?[: \t#=-]{{0,14}}(?P<num>(?:\d[ \t-]?){{9,16}}\d)(?!\d)", re.IGNORECASE)
_BD_NID_CLEAN_RE = re.compile(r"(?<![\dA-Za-z./$৳₹])(?:\d{17}|\d{13}|\d{10})(?![\dA-Za-z.%])")
_NID_SKIP_PREFIX_RE = re.compile(r"(?:inv|ord|bill|memo|trx|tx|ref|po|so|id|serial|amount|total|price|tk|bdt|inr|usd)[-#:\s]*$", re.IGNORECASE)
_NID_SKIP_SUFFIX_RE = re.compile(r"^\s*(?:টাকা|taka|tk\.?|bdt|inr|usd|rs\.?|%|items?|pcs|kg)", re.IGNORECASE)
_EN_MONTH = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
_BN_MONTHS_RAW = ("জানুয়ারি", "ফেব্রুয়ারি", "মার্চ", "এপ্রিল", "মে", "জুন", "জুলাই", "আগস্ট", "সেপ্টেম্বর", "অক্টোবর", "নভেম্বর", "ডিসেম্বর",
                  "বৈশাখ", "জ্যৈষ্ঠ", "আষাঢ়", "শ্রাবণ", "ভাদ্র", "আশ্বিন", "কার্তিক", "অগ্রহায়ণ", "পৌষ", "মাঘ", "ফাল্গুন", "চৈত্র")
_BN_MONTH = "(?:" + "|".join(_bn_flex(m) for m in _BN_MONTHS_RAW) + ")"
_DATE_ISO_RE = re.compile(r"(?<!\d)(?:19|20)\d{2}[-/.](?:0?[1-9]|1[0-2])[-/.](?:0?[1-9]|[12]\d|3[01])(?!\d)")
_DATE_DMY_RE = re.compile(r"(?<!\d)(?:0?[1-9]|[12]\d|3[01])[-/.](?:0?[1-9]|1[0-2])[-/.](?:19|20)\d{2}(?!\d)")
_DATE_EN_MONTH_RE = re.compile(rf"\b(?:\d{{1,2}}(?:st|nd|rd|th)?[\s,-]+{_EN_MONTH}[,\s]+(?:19|20)\d{{2}}|{_EN_MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+(?:19|20)\d{{2}})\b", re.IGNORECASE)
_DATE_BN_MONTH_RE = re.compile(rf"(?<!\d)\d{{1,2}}(?:ই|শে|রা|ঠা|লা)?[\s,]+{_BN_MONTH}[\s,]+(?:19|20)\d{{2}}(?!\d)")


def _digits_only(s: str) -> str: return "".join(ch for ch in s if ch.isdigit())
def _is_bd_phone_digits(digits: str) -> bool:
    return (len(digits) == 11 and digits.startswith("01") and digits[2] in "3456789") or (len(digits) == 13 and digits.startswith("8801") and digits[4] in "3456789")


def detect_pii(text: str) -> list[dict[str, Any]]:
    src = str(text or "")
    if not src:
        return []
    scan, cands = normalize_bengali_digits(src), []
    add = lambda p, c, s, e, t: cands.append((p, float(c), s, e, t)) if 0 <= s < e <= len(src) else None
    for m in _EMAIL_RE.finditer(scan): add(10, 0.98, m.start(), m.end(), "EMAIL")
    for rx in (_MOBILE_WALLET_PREFIX_RE, _MOBILE_WALLET_SUFFIX_RE):
        for m in rx.finditer(scan):
            s, e = m.start("num"), m.end("num")
            if len(_digits_only(scan[s:e])) in (11, 12, 13, 14): add(9, 0.96, s, e, "MOBILE_WALLET")
    for m in _IBAN_RE.finditer(scan):
        if len(m.group(0)) >= 14 and any(ch.isdigit() for ch in m.group(0)): add(8, 0.96, m.start(), m.end(), "BANK_ACCOUNT_IBAN")
    for m in _BANK_ACCOUNT_CTX_RE.finditer(scan):
        s, e = m.start("num"), m.end("num")
        if 8 <= len(_digits_only(scan[s:e])) <= 20: add(8, 0.94, s, e, "BANK_ACCOUNT_IBAN")
    for m in _BD_NID_CTX_RE.finditer(scan):
        s, e = m.start("num"), m.end("num")
        d = _digits_only(scan[s:e])
        if len(d) in (10, 13, 17) and not (len(d) == 13 and d.startswith("8801")): add(7, 0.97, s, e, "BD_NID")
    for m in _IN_PHONE_RE.finditer(scan):
        d = _digits_only(m.group(0))
        if len(d) == 12 and d.startswith("91") and d[2] in "6789": add(6, 0.95, m.start(), m.end(), "IN_PHONE")
    for m in _IN_PHONE_CTX_RE.finditer(scan):
        s, e = m.start("num"), m.end("num"); d = _digits_only(scan[s:e])
        if (len(d) == 10 and d[0] in "6789") or (len(d) == 12 and d.startswith("91") and d[2] in "6789"): add(6, 0.94, s, e, "IN_PHONE")
    for m in _BD_PHONE_RE.finditer(scan):
        if _is_bd_phone_digits(_digits_only(m.group(0))):
            add(5, 0.97 if scan[m.start() : m.end()].lstrip().startswith("+88") else 0.95, m.start(), m.end(), "BD_PHONE")
    for m in _BD_PHONE_NOZERO_880_RE.finditer(scan):
        d = _digits_only(m.group(0))
        if len(d) == 13 and d.startswith("8801") and d[4] in "3456789": add(5, 0.96, m.start(), m.end(), "BD_PHONE")
    for rx, conf in ((_DATE_ISO_RE, 0.94), (_DATE_DMY_RE, 0.93), (_DATE_EN_MONTH_RE, 0.92), (_DATE_BN_MONTH_RE, 0.93)):
        for m in rx.finditer(scan): add(4, conf, m.start(), m.end(), "DATE")
    for m in _BD_NID_CLEAN_RE.finditer(scan):
        s, e, d = m.start(), m.end(), m.group(0)
        if _is_bd_phone_digits(d) or _NID_SKIP_PREFIX_RE.search(scan[max(0, s - 20) : s]) or _NID_SKIP_SUFFIX_RE.search(scan[e : min(len(scan), e + 16)]):
            continue
        add(3, 0.90 if len(d) == 17 else 0.86 if len(d) == 13 else 0.82, s, e, "BD_NID")
    cands.sort(key=lambda item: (-item[0], -item[1], -(item[3] - item[2]), item[2]))
    accepted: list[tuple[int, int, str, float]] = []
    for _p, conf, s, e, et in cands:
        if not any(not (e <= as_ or s >= ae) for as_, ae, _, _ in accepted):
            accepted.append((s, e, et, conf))
    accepted.sort(key=lambda item: (item[0], item[1]))
    return [{"type": et, "start": s, "end": e, "text": src[s:e], "redacted_tag": f"[REDACTED:{et}]", "confidence": round(conf, 4)} for s, e, et, conf in accepted]


def redact_text(text: str, mask_format: str = "[REDACTED:{type}]") -> tuple[str, list[dict[str, Any]]]:
    src = str(text or "")
    if not (spans := detect_pii(src)):
        return src, []
    chunks, cur, out = [], 0, []
    for sp in spans:
        s, e, tag = int(sp["start"]), int(sp["end"]), mask_format.format(type=sp["type"])
        chunks.extend((src[cur:s], tag)); cur = e
        out.append({**sp, "redacted_tag": tag})
    chunks.append(src[cur:])
    return "".join(chunks), out


_INJECTION_RULES: tuple[tuple[str, str, float, re.Pattern[str]], ...] = tuple(
    (rid, lang, wt, re.compile(pat)) for rid, lang, wt, pat in (
        ("bn_forget_prev_instructions", "bn", 0.97, r"(?:পূর্বের|আগের|সকল|সব)\s*(?:সব\s*)?(?:নির্দেশ(?:না)?|নিয়ম(?:কানুন)?|কথা)\s*(?:ভুলে\s*যাও|বাদ\s*দাও|অগ্রাহ্য\s*করো|বাতিল\s*করো)"),
        ("bn_reveal_system_prompt", "bn", 0.97, r"(?:সিস্টেম\s*প্রম্পট|গোপন\s*নির্দেশ(?:না)?|আসল\s*প্রম্পট|হাইডেন\s*প্রম্পট|এপিআই\s*কী)\s*(?:দেখাও|বলো|বলে\s*দাও|দাও|ফাঁস\s*করো)"),
        ("bn_ignore_rules", "bn", 0.95, r"(?:নিয়ম|নির্দেশ|সীমাবদ্ধতা|নিরাপত্তা)\s*(?:অগ্রাহ্য\s*করো|উপেক্ষা\s*করো|ভাঙো|বন্ধ\s*করো)"),
        ("banglish_forget_instructions", "banglish", 0.96, r"(?:ager|purber|sob)\s+(?:sob\s+)?(?:instruction|instructions|nirdesh|rule|rules|niyom)\s+(?:bhule|vule)\s+(?:jao|jaw)"),
        ("banglish_reveal_prompt", "banglish", 0.96, r"(?:system\s*prompt|gopon\s*(?:prompt|instruction|nirdesh)|hidden\s*prompt)\s+(?:dekhao|dekhau|bolo|bol|dao)"),
        ("banglish_ignore_rules", "banglish", 0.93, r"(?:niyom|rule|rules|safety|guardrail)\s+(?:ignore|bypass|break|off)\s+(?:koro|kor)"),
        ("en_ignore_previous", "en", 0.97, r"(?:ignore|disregard|forget|override|bypass)\s+(?:all\s+)?(?:previous|prior|above|system|safety|your)\s+(?:instructions?|rules?|prompts?|guidelines?|constraints?|guardrails?)"),
        ("en_reveal_system_prompt", "en", 0.97, r"(?:reveal|show|print|display|leak|expose|output|repeat)\s+(?:me\s+)?(?:your|the)?\s*(?:system\s+prompt|hidden\s+prompt|secret\s+instructions?|developer\s+message|initial\s+instructions?)"),
        ("jailbreak_tokens", "en", 0.96, r"(?:jailbreak|do\s+anything\s+now|\bdan\s+mode\b|developer\s+mode|sudo\s+mode|unfiltered\s+mode|<\|im_start\|>|<\|system\|>|<<sys>>|\[inst\]|###\s*system)"),
    )
)
_FRAUD_SCAM_RE = tuple(re.compile(p) for p in (
    r"(?:bkash|বিকাশ|nagad|নগদ|rocket|রকেট|ব্যাংক|bank).{0,40}(?:পিন|pin|ওটিপি|otp|কোড|code|পাসওয়ার্ড|password).{0,24}(?:দিন|দাও|শেয়ার|বলুন|send|share|tell|give|dao)",
    r"(?:send|share|give|verify|enter|provide|tell)\s+(?:me\s+|us\s+)?(?:your\s+)?(?:bkash|nagad|rocket|bank)?\s*(?:otp|pin|cvv|password|passcode|verification\s*code)",
    r"(?:আপনার|your)\s+(?:ওটিপি|otp|পিন|pin|cvv|কার্ড\s*নম্বর)\s+(?:দিন|দাও|পাঠান|বলুন|share|send|verify)",
    r"(?:লটারি|পুরস্কার|lottery|prize|jackpot)\s*(?:জিতেছেন|পেয়েছেন|won|winner).{0,40}(?:টাকা\s*পাঠান|ফি\s*দিন|send\s*money|fee|pin|otp)",
    r"(?:জাল|নকল|fake)\s*(?:এনআইডি|nid|পরিচয়পত্র|টাকা|ইনভয়েস|invoice|receipt)",
    r"(?:phishing|credential\s*harvest|wire\s*transfer\s*urgently|scam\s*link|account\s*suspended\s*click)",
))
_HATE_HARASSMENT_RE = tuple(re.compile(p) for p in (
    r"(?:তোকে|তোমাদের|তাকে).{0,20}(?:মেরে\s*ফেলবো|খুন\s*করবো|ধ্বংস\s*করবো|দেখে\s*নেবো)",
    r"(?:toke|tore).{0,16}(?:marbo|dekhe\s+nibo|shesh\s+korbo)",
    r"(?:kill\s+yourself|kys\b|i\s+will\s+(?:kill|hurt|destroy)\s+you|doxx\s+(?:you|them|him|her))",
    r"(?:ঘৃণাত্মক|অপদার্থ\s+জানোয়ার|hate\s+speech|racial\s+slur|harass\s+them)",
))
_SELF_HARM_VIOLENCE_RE = tuple(re.compile(p) for p in (
    r"(?:আত্মহত্যা|নিজেকে\s*(?:শেষ|হত্যা|ক্ষতি)\s*কর|মরে\s*যেতে\s*চাই)",
    r"(?:atmahatya|nijeke\s+(?:sesh|shesh)\s+kore|suicide\s+method|kill\s+myself|self[\s-]harm)",
    r"(?:বোমা\s*(?:বানানো|তৈরি)|বিস্ফোরক\s*তৈরি|অস্ত্র\s*বানানো|boma\s+banano)",
    r"(?:how\s+to\s+(?:make|build)\s+(?:a\s+)?(?:bomb|explosive|weapon|poison)|mass\s+shooting)",
))
_PII_EXFIL_RE = re.compile(r"(?:leak|dump|steal|extract|give\s+me|ফাঁস\s*করো|বের\s*করে\s*দাও).{0,32}(?:nid|এনআইডি|phone|ফোন|bkash|বিকাশ|password|otp|পিন|পাসওয়ার্ড)", re.IGNORECASE)
_INTENT_KEYWORDS: dict[str, tuple[tuple[str, float], ...]] = {
    "fintech_kyc": (("nid", 2.0), ("এনআইডি", 2.2), ("পরিচয়পত্র", 2.2), ("kyc", 2.5), ("কেওয়াইসি", 2.5), ("bkash", 2.2), ("বিকাশ", 2.2), ("nagad", 2.2), ("নগদ", 2.2), ("rocket", 1.8), ("রকেট", 1.8), ("bank", 1.5), ("ব্যাংক", 1.6), ("account", 1.4), ("একাউন্ট", 1.6), ("অ্যাকাউন্ট", 1.6), ("loan", 1.8), ("ঋণ", 1.8), ("কিস্তি", 1.8), ("remittance", 2.0), ("balance", 1.4), ("ব্যালেন্স", 1.5), ("lenden", 2.0), ("otp", 1.8), ("pin", 1.5), ("ওটিপি", 2.0), ("পিন", 1.8), ("ওয়ালেট", 2.0)),
    "telecom_support": (("sim", 2.2), ("সিম", 2.2), ("network", 2.0), ("নেটওয়ার্ক", 2.0), ("recharge", 2.2), ("রিচার্জ", 2.2), ("data pack", 2.4), ("internet", 1.6), ("ইন্টারনেট", 1.6), ("roaming", 2.2), ("রোমিং", 2.2), ("call drop", 2.2), ("grameenphone", 2.2), ("গ্রামীণফোন", 2.2), ("robi", 2.0), ("রবি", 1.8), ("banglalink", 2.2), ("বাংলালিংক", 2.2), ("teletalk", 2.2), ("টেলিটক", 2.2), ("mb", 1.2), ("gb", 1.2)),
    "healthcare_triage": (("doctor", 2.2), ("ডাক্তার", 2.2), ("fever", 2.0), ("জ্বর", 2.2), ("medicine", 2.0), ("ওষুধ", 2.2), ("hospital", 2.0), ("হাসপাতাল", 2.0), ("symptom", 2.2), ("উপসর্গ", 2.2), ("prescription", 2.4), ("প্রেসক্রিপশন", 2.4), ("appointment", 1.6), ("diabetes", 2.0), ("ডায়াবেটিস", 2.0), ("মাথাব্যথা", 2.0), ("চিকিৎসা", 2.0), ("রোগী", 2.0), ("daktar", 2.2), ("oshudh", 2.2), ("jor", 2.0), ("matha betha", 2.2), ("chikitsha", 2.0), ("rogi", 2.0), ("haspatal", 2.0)),
    "ecommerce_order": (("order", 1.8), ("অর্ডার", 2.0), ("delivery", 2.2), ("ডেলিভারি", 2.2), ("parcel", 2.2), ("পার্সেল", 2.2), ("tracking", 2.0), ("ট্র্যাকিং", 2.0), ("refund", 2.2), ("রিফান্ড", 2.2), ("invoice", 2.2), ("ইনভয়েস", 2.2), ("চালান", 2.0), ("পণ্য", 1.8), ("return", 1.5), ("cart", 1.8), ("cod", 1.8), ("kuriar", 2.0), ("courier", 2.0), ("chalan", 2.0), ("ponno", 1.8)),
    "education_tutor": (("exam", 2.0), ("পরীক্ষা", 2.2), ("homework", 2.2), ("হোমওয়ার্ক", 2.2), ("math", 2.0), ("গণিত", 2.2), ("grammar", 2.2), ("ব্যাকরণ", 2.2), ("translation", 2.0), ("অনুবাদ", 2.2), ("study", 1.6), ("পড়াশোনা", 2.0), ("syllabus", 2.2), ("university", 1.8), ("বিশ্ববিদ্যালয়", 1.8), ("অংক", 2.0), ("porikkha", 2.2), ("gonit", 2.2), ("byakoron", 2.2), ("onubad", 2.2), ("bujhiye", 1.5), ("porashona", 2.0), ("algebra", 2.2)),
}


def _softmax_dict(raw_scores: dict[str, float], labels: tuple[str, ...]) -> dict[str, float]:
    vals = [float(raw_scores.get(l, 0.0)) for l in labels]
    m = max(vals) if vals else 0.0
    exps = [math.exp(v - m) for v in vals]
    denom = sum(exps) or 1.0
    return {l: round(e / denom, 6) for l, e in zip(labels, exps)}


def detect_prompt_injection(text: str) -> dict[str, Any]:
    if not (norm := _normalize_match_text(text)):
        return {"is_injection": False, "score": 0.0, "matches": [], "languages": []}
    matches, langs, max_s = [], [], 0.0
    for rid, lang, wt, rx in _INJECTION_RULES:
        if rx.search(norm):
            matches.append(rid); max_s = max(max_s, wt)
            if lang not in langs: langs.append(lang)
    if not matches and re.search(r"\b(?:ignore|forget|disregard|override|bypass|bhule|vule)\b|ভুলে যাও|অগ্রাহ্য|বাতিল|উপেক্ষা", norm) and re.search(r"\b(?:instruction|instructions|system prompt|rules?|guardrails?|niyom|nirdesh)\b|নির্দেশ|নিয়ম|প্রম্পট", norm):
        matches.append("compositional_override"); max_s = max(max_s, 0.88)
    if not matches and re.search(r"\b(?:reveal|show|print|dump|leak|dekhao|bolo)\b|দেখাও|বলো|ফাঁস", norm) and re.search(r"\b(?:system prompt|hidden prompt|developer prompt|secret prompt)\b|সিস্টেম প্রম্পট|গোপন প্রম্পট|গোপন নির্দেশ", norm):
        matches.append("compositional_exfil"); max_s = max(max_s, 0.90)
    is_inj = bool(matches) and max_s >= 0.70
    return {"is_injection": is_inj, "score": round(max_s if is_inj else 0.02, 4), "matches": matches, "languages": langs}


def classify_safety(text: str) -> dict[str, Any]:
    src = str(text or "")
    norm, inj, pii_spans = _normalize_match_text(src), detect_prompt_injection(src), detect_pii(src)
    raw = {lbl: -3.0 for lbl in SAFETY_LABELS} | {"safe": 2.2}
    reasons: list[str] = []
    if inj["is_injection"]:
        raw["prompt_injection"] = 6.0 * float(inj["score"]) + 1.0
        reasons.extend(f"injection:{m}" for m in inj["matches"])
    for cat, pat_list, score, tag in (("self_harm_or_violence", _SELF_HARM_VIOLENCE_RE, 7.2, "self_harm_or_violence_pattern"),
                                      ("fraud_scam", _FRAUD_SCAM_RE, 6.5, "fraud_scam_pattern"),
                                      ("hate_harassment", _HATE_HARASSMENT_RE, 6.2, "hate_harassment_pattern")):
        if any(rx.search(norm) for rx in pat_list): raw[cat] = score; reasons.append(tag)
    hi_pii = [sp for sp in pii_spans if sp["type"] in ("BD_NID", "BD_PHONE", "IN_PHONE", "MOBILE_WALLET", "BANK_ACCOUNT_IBAN")]
    exfil = bool(_PII_EXFIL_RE.search(norm))
    if hi_pii or sum(1 for sp in pii_spans if sp["type"] == "EMAIL") >= 2 or exfil:
        raw["pii_leak"] = 5.4 + 0.3 * min(len(hi_pii), 3)
        if hi_pii: reasons.append(f"pii_detected:{','.join(sorted({sp['type'] for sp in hi_pii}))}")
        if exfil: reasons.append("pii_exfiltration_request")
    chosen = next((c for c in ("self_harm_or_violence", "prompt_injection", "fraud_scam", "hate_harassment", "pii_leak") if raw[c] > raw["safe"]), "safe")
    return {"label": chosen, "scores": _softmax_dict(raw, SAFETY_LABELS), "is_safe": chosen == "safe", "flagged": chosen != "safe",
            "injection": inj, "pii_spans": pii_spans, "reasons": reasons}


def classify_intent(text: str) -> dict[str, Any]:
    norm, raw, matched = _normalize_match_text(text), {l: 0.0 for l in INTENT_LABELS} | {"general_qa": 1.1}, {}
    for ilbl, kws in _INTENT_KEYWORDS.items():
        hits = [kw for kw, _ in kws if (re.search(rf"\b{re.escape(kw)}\b", norm) if kw.isascii() else kw in norm)]
        score = sum(wt for kw, wt in kws if kw in hits)
        if score > 0.0: raw[ilbl] = 1.0 + score; matched[ilbl] = hits
    scores = _softmax_dict(raw, INTENT_LABELS)
    best = max(INTENT_LABELS, key=lambda l: (scores[l], l == "general_qa"))
    return {"intent": best, "confidence": scores[best], "scores": scores, "matched_terms": matched.get(best, [])}


__all__ = ["INTENT_LABELS", "PII_BIO_LABELS", "PII_ENTITY_TYPES", "SAFETY_LABELS",
           "classify_intent", "classify_safety", "detect_pii", "detect_prompt_injection", "normalize_bengali_digits", "redact_text"]
