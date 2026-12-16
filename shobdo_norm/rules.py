"""Strict 10-stage deterministic Bangla text normalizer (pure stdlib, 1:1 JS mirror)."""

from __future__ import annotations

from dataclasses import dataclass
import re, unicodedata
from .latin import normalize_latin
from .numbers import ALL_MONTH_WORDS, MONTH_NAMES, decimal_to_bangla, digits_to_bangla, number_to_bangla, ordinal_to_bangla, to_ascii_digits, year_to_bangla

_NUKTA_COMPOSE = (("\u09a1\u09bc", "\u09dc"), ("\u09a2\u09bc", "\u09dd"), ("\u09af\u09bc", "\u09df"))
_ZWJ, _ZWNJ, _RY_SEQ = "\u200d", "\u200c", "র\u200d\u09cdয"
_INVISIBLE_CONTROL_RE = re.compile(r"[\ufeff\u200b\u200e\u200f\u202a-\u202e\u2066-\u2069]")
_D, _DGROUP, _NEG_BOUNDARY = r"[০-৯0-9]", r"[০-৯0-9]+(?:,[০-৯0-9]+)*", r"(?<![^\s(\[{])"

_CURRENCIES: dict[str, tuple[str, str]] = {
    **{k: ("টাকা", "পয়সা") for k in ("৳", "Tk.", "Tk", "BDT")},
    **{k: ("রুপি", "পয়সা") for k in ("₹", "Rs.", "Rs")},
    "USD": ("ডলার", "সেন্ট"), "$": ("ডলার", "সেন্ট"), "€": ("ইউরো", "সেন্ট"), "£": ("পাউন্ড", "পেন্স"),
}
_SCALE_WORDS = ("কোটি", "লক্ষ", "লাখ", "হাজার", "মিলিয়ন", "বিলিয়ন")
_PHONE_BD_RE = re.compile(r"(?<!\d)(\+?(?:৮৮|88))?(?:০১|01)[৩-৯3-9][০-৯0-9]{2}[-\s]?[০-৯0-9]{6}(?!\d)")
_PHONE_INTL_RE = re.compile(r"(?<!\S)\+([০-৯0-9]{1,3})[-\s]?([০-৯0-9]{3,5})[-\s]?([০-৯0-9]{4,8})(?!\d)")
_PHONE_ZERO_LONG_RE = re.compile(r"(?<!\d)(?:০|0)[০-৯0-9]{9,14}(?!\d)")
_CURR_PREFIX_RE = re.compile(r"(" + _NEG_BOUNDARY + r"-)?(৳|₹|\$|€|£|Tk\.|Tk|BDT|Rs\.|Rs|USD)\s*(" + _DGROUP + r")(?:\.(" + _D + r"+))?(?:\s*(কোটি|লক্ষ|লাখ|হাজার|মিলিয়ন|বিলিয়ন))?")
_CURR_POSTFIX_RE = re.compile(r"(" + _NEG_BOUNDARY + r"-)?(" + _DGROUP + r")(?:\.(" + _D + r"+))?\s*(৳|BDT|USD)(?!\w)")
_TIME_RE = re.compile(r"(?<!\d)(" + _D + r"{1,2}):(" + _D + r"{2})(?::(" + _D + r"{2}))?(?:\s*(AM|PM|am|pm))?(?![০-৯0-9A-Za-z])")
_DATE_ISO_RE = re.compile(r"(?<![০-৯0-9])(?<![০-৯0-9][/-])(" + _D + r"{4})([/-])(" + _D + r"{1,2})\2(" + _D + r"{1,2})(?![০-৯0-9]|[/-][০-৯0-9])")
_DATE_NUM_RE = re.compile(r"(?<!\d)(" + _D + r"{1,2})[/-](" + _D + r"{1,2})[/-](" + _D + r"{4})(?!\d)")
_DATE_ORD_RE = re.compile(r"(?<!\d)(" + _D + r"{1,2})(লা|রা|ঠা|ই|শে)(?=\s|$|[।|,?!])")
_MONTH_PATTERN = "|".join(sorted(ALL_MONTH_WORDS, key=len, reverse=True))
_YEAR_AFTER_MONTH_RE = re.compile(r"(" + _MONTH_PATTERN + r")\s+(" + _D + r"{4})(?!\d)")
_YEAR_BEFORE_SAL_RE = re.compile(r"(?<!\d)(" + _D + r"{4})\s+(সাল|সালে|সালের|খ্রি\.|খ্রিষ্টাব্দ)")
_PCT_RE = re.compile(r"(" + _NEG_BOUNDARY + r"-)?(" + _DGROUP + r"(?:\." + _D + r"+)?)\s*%")
_RANGE_RE = re.compile(r"(?<![\d+A-Za-z])(" + _D + r"+)[-–](" + _D + r"+)(?![\dA-Za-z])")
_UNITS: tuple[tuple[str, str], ...] = (
    ("°সে", "ডিগ্রি সেলসিয়াস"), ("°C", "ডিগ্রি সেলসিয়াস"), ("°F", "ডিগ্রি ফারেনহাইট"), ("°ফা", "ডিগ্রি ফারেনহাইট"), ("°", "ডিগ্রি"),
    ("কি.মি.", "কিলোমিটার"), ("কিমি", "কিলোমিটার"), ("km", "কিলোমিটার"), ("কে.জি.", "কিলোগ্রাম"), ("কেজি", "কিলোগ্রাম"), ("kg", "কিলোগ্রাম"),
    ("মি.লি.", "মিলিলিটার"), ("মিলি", "মিলিলিটার"), ("ml", "মিলিলিটার"), ("সে.মি.", "সেন্টিমিটার"), ("সেমি", "সেন্টিমিটার"), ("cm", "সেন্টিমিটার"),
    ("মি.মি.", "মিলিমিটার"), ("mm", "মিলিমিটার"), ("টিবি", "টেরাবাইট"), ("TB", "টেরাবাইট"), ("জিবি", "গিগাবাইট"), ("GB", "গিগাবাইট"),
    ("এমবি", "মেগাবাইট"), ("MB", "মেগাবাইট"), ("কেবি", "কিলোবাইট"), ("KB", "কিলোবাইট"), ("মি.", "মিটার"),
)
_UNIT_RE = re.compile(r"(" + _DGROUP + r"(?:\." + _D + r"+)?)\s*(" + "|".join(re.escape(k) for k, _ in _UNITS) + r")(?![A-Za-z\u0980-\u09FF])")
_UNIT_MAP = dict(_UNITS)
_ABBREVS: tuple[tuple[str, str], ...] = (
    ("খ্রি.পূ.", "খ্রিষ্টপূর্ব"), ("বি.দ্র.", "বিশেষ দ্রষ্টব্য"), ("অধ্যা.", "অধ্যাপক"), ("ক্যাপ্ট.", "ক্যাপ্টেন"),
    ("অ্যাড.", "অ্যাডভোকেট"), ("ইঞ্জি.", "ইঞ্জিনিয়ার"), ("ব্রি.", "ব্রিগেডিয়ার"), ("খ্রি.", "খ্রিষ্টাব্দ"),
    ("প্রো.", "প্রফেসর"), ("ডা.", "ডাক্তার"), ("মোঃ", "মোহাম্মদ"), ("মো.", "মোহাম্মদ"),
    ("লি.", "লিমিটেড"), ("পৃ.", "পৃষ্ঠা"), ("মে.", "মেজর"), ("নং.", "নম্বর"), ("নং", "নম্বর"), ("ড.", "ডক্টর"),
)
_ABBREV_RE = re.compile(r"(?<![\u0980-\u09FF])(" + "|".join(re.escape(k) for k, _ in _ABBREVS) + r")(?=\s|$|[।|,?!])")
_ABBREV_MAP = dict(_ABBREVS)
_DECIMAL_RE = re.compile(r"(" + _NEG_BOUNDARY + r"-)?(?<!\d)(" + _DGROUP + r")\.(" + _D + r"+)(?!\d)")
_FRACTION_RE = re.compile(r"(" + _NEG_BOUNDARY + r"-)?(?<!\d)(" + _D + r"+)/(" + _D + r"+)(?!\d)")
_TATSAMA_ORD_RE = re.compile(r"(?<!\d)(" + _D + r"{1,2})(ম|য়|র্থ|ষ্ঠ|শ)(?=\s|$|[।|,?!])")
_TOMO_ORD_RE = re.compile(r"(?<!\d)(" + _D + r"+)তম(?=\s|$|[।|,?!])")
_NEG_NUM_RE = re.compile(r"(?<![^\s(\[{])-(" + _DGROUP + r")(?=\s|$|[।|,?!)\]}])")
_GROUPED_OR_CARDINAL_RE = re.compile(r"(?<!\d)(" + _DGROUP + r")(?!\d)")

@dataclass(frozen=True)
class NormOptions:
    expand_latin: bool = True
    year_century_style: bool = True
    preserve_sentence_punct: bool = True

def _compose_nukta(text: str) -> str:
    if "\u09bc" in text:
        for src, dst in _NUKTA_COMPOSE:
            if src in text: text = text.replace(src, dst)
    return text

def _stage1_unicode(text: str) -> str:
    if not text.isascii(): text = _compose_nukta(unicodedata.normalize("NFC", _INVISIBLE_CONTROL_RE.sub("", text)))
    text = text.replace("।।", "॥").replace("||", "॥")
    if _ZWJ in text or _ZWNJ in text: text = text.replace(_RY_SEQ, "\uE000").replace(_ZWJ, "").replace(_ZWNJ, "").replace("\uE000", _RY_SEQ)
    return text

def _expand_currency(sym: str, int_part: str, frac_part: str | None, scale: str | None) -> str:
    major, minor = _CURRENCIES[sym]
    if scale: return f"{decimal_to_bangla(int_part, frac_part) if frac_part else number_to_bangla(int(to_ascii_digits(int_part).replace(',', '')))} {scale} {major}"
    i_val = int(to_ascii_digits(int_part).replace(",", ""))
    if frac_part is None: return f"{number_to_bangla(i_val)} {major}"
    if len(f_ascii := to_ascii_digits(frac_part)) <= 2:
        return f"{number_to_bangla(i_val)} {major}" if (f_val := int(f_ascii.ljust(2, "0"))) == 0 else f"{number_to_bangla(i_val)} {major} {number_to_bangla(f_val)} {minor}"
    return f"{decimal_to_bangla(int_part, frac_part)} {major}"

def normalize_text(text: str, opts: NormOptions = NormOptions(), trace: list[dict] | None = None) -> str:
    """Run the 10-stage deterministic Bangla text normalization pipeline."""
    def _tr(stage: str, m: re.Match, rep: str) -> str:
        if trace is not None: trace.append({"stage": stage, "src": m.group(0), "dst": rep})
        return rep

    out = _stage1_unicode(text)
    _phone_sub = lambda m: _tr("phone", m, ("প্লাস " if m.group(0).startswith("+") else "") + digits_to_bangla(m.group(0)))
    for pat in (_PHONE_BD_RE, _PHONE_INTL_RE, _PHONE_ZERO_LONG_RE): out = pat.sub(_phone_sub, out)
    out = _CURR_PREFIX_RE.sub(lambda m: _tr("currency", m, ("মাইনাস " if m.group(1) else "") + _expand_currency(m.group(2), m.group(3), m.group(4), m.group(5))), out)
    out = _CURR_POSTFIX_RE.sub(lambda m: _tr("currency", m, ("মাইনাস " if m.group(1) else "") + _expand_currency(m.group(4), m.group(2), m.group(3), None)), out)

    def _time_sub(m: re.Match) -> str:
        hh, mm = int(to_ascii_digits(m.group(1))), int(to_ascii_digits(m.group(2)))
        parts = [f"{number_to_bangla(hh)}টা"] + ([number_to_bangla(mm)] if mm > 0 else [])
        if m.group(3) and (ss := int(to_ascii_digits(m.group(3)))) > 0: parts.append(f"{number_to_bangla(ss)} সেকেন্ড")
        if m.group(4): parts.append("এ এম" if m.group(4).upper() == "AM" else "পি এম")
        return _tr("time", m, " ".join(parts))

    out = _TIME_RE.sub(_time_sub, out)
    out = _DATE_ISO_RE.sub(lambda m: (lambda yyyy, mm, dd: _tr("date", m, f"{ordinal_to_bangla(dd, 'date')} {MONTH_NAMES[mm]} {year_to_bangla(yyyy, opts.year_century_style)}") if (1000 <= yyyy <= 2999 and 1 <= mm <= 12 and 1 <= dd <= 31) else m.group(0))(*(int(to_ascii_digits(m.group(i))) for i in (1, 3, 4))), out)
    out = _DATE_NUM_RE.sub(lambda m: (lambda dd, mm, yyyy: _tr("date", m, f"{ordinal_to_bangla(dd, 'date')} {MONTH_NAMES[mm]} {year_to_bangla(yyyy, opts.year_century_style)}") if (1 <= dd <= 31 and 1 <= mm <= 12) else m.group(0))(*(int(to_ascii_digits(m.group(i))) for i in (1, 2, 3))), out)
    out = _DATE_ORD_RE.sub(lambda m: _tr("date_ordinal", m, ordinal_to_bangla(dd, "date")) if 1 <= (dd := int(to_ascii_digits(m.group(1)))) <= 31 else m.group(0), out)
    out = _YEAR_AFTER_MONTH_RE.sub(lambda m: _tr("year", m, f"{m.group(1)} {year_to_bangla(yyyy, opts.year_century_style)}") if 1000 <= (yyyy := int(to_ascii_digits(m.group(2)))) <= 2199 else m.group(0), out)
    out = _YEAR_BEFORE_SAL_RE.sub(lambda m: _tr("year", m, f"{year_to_bangla(yyyy, opts.year_century_style)} {m.group(2)}") if 1000 <= (yyyy := int(to_ascii_digits(m.group(1)))) <= 2199 else m.group(0), out)
    out = _PCT_RE.sub(lambda m: _tr("percent", m, f"{'মাইনাস ' if m.group(1) else ''}{decimal_to_bangla(*m.group(2).split('.', 1)) if '.' in m.group(2) else number_to_bangla(int(to_ascii_digits(m.group(2)).replace(',', '')))} শতাংশ"), out)
    out = _RANGE_RE.sub(lambda m: _tr("range", m, f"{number_to_bangla(int(to_ascii_digits(m.group(1))))} থেকে {number_to_bangla(int(to_ascii_digits(m.group(2))))}"), out)
    out = _UNIT_RE.sub(lambda m: _tr("unit", m, f"{m.group(1)} {_UNIT_MAP[m.group(2)]}"), out)
    out = _ABBREV_RE.sub(lambda m: _tr("abbrev", m, _ABBREV_MAP[m.group(1)]), out)
    out = _DECIMAL_RE.sub(lambda m: _tr("decimal", m, ("মাইনাস " if m.group(1) else "") + decimal_to_bangla(m.group(2), m.group(3))), out)
    out = _FRACTION_RE.sub(lambda m: _tr("fraction", m, f"{'মাইনাস ' if m.group(1) else ''}{number_to_bangla(int(to_ascii_digits(m.group(2))))} বাই {number_to_bangla(int(to_ascii_digits(m.group(3))))}"), out)
    out = _TATSAMA_ORD_RE.sub(lambda m: _tr("ordinal", m, ordinal_to_bangla(n, "tatsama")) if 1 <= (n := int(to_ascii_digits(m.group(1)))) <= 20 else m.group(0), out)
    out = _TOMO_ORD_RE.sub(lambda m: _tr("ordinal", m, f"{number_to_bangla(int(to_ascii_digits(m.group(1))))}তম"), out)
    out = _NEG_NUM_RE.sub(lambda m: _tr("negative", m, f"মাইনাস {number_to_bangla(int(to_ascii_digits(m.group(1)).replace(',', '')))}"), out)
    if opts.expand_latin: out = normalize_latin(out, trace=trace)
    out = _GROUPED_OR_CARDINAL_RE.sub(lambda m: _tr("cardinal", m, digits_to_bangla(raw) if ("," not in (raw := to_ascii_digits(m.group(1))) and len(raw) > 12) else number_to_bangla(int(raw.replace(",", "")))), out)
    return " ".join(_compose_nukta(out).split())
