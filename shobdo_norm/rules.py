"""Strict 10-stage deterministic Bangla text normalizer (pure stdlib, 1:1 JS mirror)."""

from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata

from .latin import normalize_latin
from .numbers import (
    ALL_MONTH_WORDS,
    MONTH_NAMES,
    decimal_to_bangla,
    digits_to_bangla,
    number_to_bangla,
    ordinal_to_bangla,
    to_ascii_digits,
    year_to_bangla,
)

_NUKTA_COMPOSE = (("\u09a1\u09bc", "\u09dc"), ("\u09a2\u09bc", "\u09dd"), ("\u09af\u09bc", "\u09df"))
_ZWJ, _ZWNJ, _RY_SEQ = "\u200d", "\u200c", "র\u200d\u09cdয"
_INVISIBLE_CONTROL_RE = re.compile(r"[\ufeff\u200b\u200e\u200f\u202a-\u202e\u2066-\u2069]")
_D = r"[০-৯0-9]"
_DGROUP = r"[০-৯0-9]+(?:,[০-৯0-9]+)*"

_CURRENCIES: dict[str, tuple[str, str]] = {
    "৳": ("টাকা", "পয়সা"),
    "Tk.": ("টাকা", "পয়সা"),
    "Tk": ("টাকা", "পয়সা"),
    "BDT": ("টাকা", "পয়সা"),
    "₹": ("রুপি", "পয়সা"),
    "Rs.": ("রুপি", "পয়সা"),
    "Rs": ("রুপি", "পয়সা"),
    "$": ("ডলার", "সেন্ট"),
    "USD": ("ডলার", "সেন্ট"),
    "€": ("ইউরো", "সেন্ট"),
    "£": ("পাউন্ড", "পেন্স"),
}
_SCALE_WORDS = ("কোটি", "লক্ষ", "লাখ", "হাজার", "মিলিয়ন", "বিলিয়ন")
_NEG_BOUNDARY = r"(?<![^\s(\[{])"

_PHONE_BD_RE = re.compile(r"(?<!\d)(\+?(?:৮৮|88))?(?:০১|01)[৩-৯3-9][০-৯0-9]{2}[-\s]?[০-৯0-9]{6}(?!\d)")
_PHONE_INTL_RE = re.compile(r"(?<!\S)\+([০-৯0-9]{1,3})[-\s]?([০-৯0-9]{3,5})[-\s]?([০-৯0-9]{4,8})(?!\d)")
_PHONE_ZERO_LONG_RE = re.compile(r"(?<!\d)(?:০|0)[০-৯0-9]{9,14}(?!\d)")

_CURR_PREFIX_RE = re.compile(
    r"(" + _NEG_BOUNDARY + r"-)?(৳|₹|\$|€|£|Tk\.|Tk|BDT|Rs\.|Rs|USD)\s*(" + _DGROUP + r")(?:\.(" + _D + r"+))?(?:\s*(কোটি|লক্ষ|লাখ|হাজার|মিলিয়ন|বিলিয়ন))?"
)
_CURR_POSTFIX_RE = re.compile(
    r"(" + _NEG_BOUNDARY + r"-)?(" + _DGROUP + r")(?:\.(" + _D + r"+))?\s*(৳|BDT|USD)(?!\w)"
)

_TIME_RE = re.compile(r"(?<!\d)(" + _D + r"{1,2}):(" + _D + r"{2})(?::(" + _D + r"{2}))?(?:\s*(AM|PM|am|pm))?(?![০-৯0-9A-Za-z])")
_DATE_ISO_RE = re.compile(
    r"(?<![০-৯0-9])(?<![০-৯0-9][/-])(" + _D + r"{4})([/-])(" + _D + r"{1,2})\2(" + _D + r"{1,2})(?![০-৯0-9]|[/-][০-৯0-9])"
)
_DATE_NUM_RE = re.compile(r"(?<!\d)(" + _D + r"{1,2})[/-](" + _D + r"{1,2})[/-](" + _D + r"{4})(?!\d)")
_DATE_ORD_RE = re.compile(r"(?<!\d)(" + _D + r"{1,2})(লা|রা|ঠা|ই|শে)(?=\s|$|[।|,?!])")
_MONTH_PATTERN = "|".join(sorted(ALL_MONTH_WORDS, key=len, reverse=True))
_YEAR_AFTER_MONTH_RE = re.compile(r"(" + _MONTH_PATTERN + r")\s+(" + _D + r"{4})(?!\d)")
_YEAR_BEFORE_SAL_RE = re.compile(r"(?<!\d)(" + _D + r"{4})\s+(সাল|সালে|সালের|খ্রি\.|খ্রিষ্টাব্দ)")

_PCT_RE = re.compile(r"(" + _NEG_BOUNDARY + r"-)?(" + _DGROUP + r"(?:\." + _D + r"+)?)\s*%")
_RANGE_RE = re.compile(r"(?<![\d+A-Za-z])(" + _D + r"+)[-–](" + _D + r"+)(?![\dA-Za-z])")

_UNITS: tuple[tuple[str, str], ...] = (
    ("°সে", "ডিগ্রি সেলসিয়াস"), ("°C", "ডিগ্রি সেলসিয়াস"), ("°F", "ডিগ্রি ফারেনহাইট"),
    ("°ফা", "ডিগ্রি ফারেনহাইট"), ("°", "ডিগ্রি"),
    ("কি.মি.", "কিলোমিটার"), ("কিমি", "কিলোমিটার"), ("km", "কিলোমিটার"),
    ("কে.জি.", "কিলোগ্রাম"), ("কেজি", "কিলোগ্রাম"), ("kg", "কিলোগ্রাম"),
    ("মি.লি.", "মিলিলিটার"), ("মিলি", "মিলিলিটার"), ("ml", "মিলিলিটার"),
    ("সে.মি.", "সেন্টিমিটার"), ("সেমি", "সেন্টিমিটার"), ("cm", "সেন্টিমিটার"),
    ("মি.মি.", "মিলিমিটার"), ("mm", "মিলিমিটার"),
    ("টিবি", "টেরাবাইট"), ("TB", "টেরাবাইট"),
    ("জিবি", "গিগাবাইট"), ("GB", "গিগাবাইট"),
    ("এমবি", "মেগাবাইট"), ("MB", "মেগাবাইট"),
    ("কেবি", "কিলোবাইট"), ("KB", "কিলোবাইট"),
    ("মি.", "মিটার"),
)
_UNIT_RE = re.compile(
    r"(" + _DGROUP + r"(?:\." + _D + r"+)?)\s*(" + "|".join(re.escape(k) for k, _ in _UNITS) + r")(?![A-Za-z\u0980-\u09FF])"
)
_UNIT_MAP = dict(_UNITS)

_ABBREVS: tuple[tuple[str, str], ...] = (
    ("খ্রি.পূ.", "খ্রিষ্টপূর্ব"),
    ("বি.দ্র.", "বিশেষ দ্রষ্টব্য"),
    ("অধ্যা.", "অধ্যাপক"),
    ("ক্যাপ্ট.", "ক্যাপ্টেন"),
    ("অ্যাড.", "অ্যাডভোকেট"),
    ("ইঞ্জি.", "ইঞ্জিনিয়ার"),
    ("ব্রি.", "ব্রিগেডিয়ার"),
    ("খ্রি.", "খ্রিষ্টাব্দ"),
    ("প্রো.", "প্রফেসর"),
    ("ডা.", "ডাক্তার"),
    ("মোঃ", "মোহাম্মদ"),
    ("মো.", "মোহাম্মদ"),
    ("লি.", "লিমিটেড"),
    ("পৃ.", "পৃষ্ঠা"),
    ("মে.", "মেজর"),
    ("নং.", "নম্বর"),
    ("নং", "নম্বর"),
    ("ড.", "ডক্টর"),
)
_ABBREV_RE = re.compile(
    r"(?<![\u0980-\u09FF])(" + "|".join(re.escape(k) for k, _ in _ABBREVS) + r")(?=\s|$|[।|,?!])"
)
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
            if src in text:
                text = text.replace(src, dst)
    return text


def _stage1_unicode(text: str) -> str:
    if not text.isascii():
        text = _INVISIBLE_CONTROL_RE.sub("", text)
        text = _compose_nukta(unicodedata.normalize("NFC", text))
    text = text.replace("।।", "॥").replace("||", "॥")
    if _ZWJ in text or _ZWNJ in text:
        text = text.replace(_RY_SEQ, "\uE000").replace(_ZWJ, "").replace(_ZWNJ, "").replace("\uE000", _RY_SEQ)
    return text


def _expand_currency(sym: str, int_part: str, frac_part: str | None, scale: str | None) -> str:
    major, minor = _CURRENCIES[sym]
    if scale:
        num = decimal_to_bangla(int_part, frac_part) if frac_part else number_to_bangla(int(to_ascii_digits(int_part).replace(",", "")))
        return f"{num} {scale} {major}"
    i_val = int(to_ascii_digits(int_part).replace(",", ""))
    if frac_part is None:
        return f"{number_to_bangla(i_val)} {major}"
    f_ascii = to_ascii_digits(frac_part)
    if len(f_ascii) <= 2:
        f_val = int(f_ascii.ljust(2, "0"))
        if f_val == 0:
            return f"{number_to_bangla(i_val)} {major}"
        return f"{number_to_bangla(i_val)} {major} {number_to_bangla(f_val)} {minor}"
    return f"{decimal_to_bangla(int_part, frac_part)} {major}"


def normalize_text(text: str, opts: NormOptions = NormOptions(), trace: list[dict] | None = None) -> str:
    """Run the 10-stage deterministic Bangla text normalization pipeline."""
    # Stage 1: Unicode & nukta normalization
    out = _stage1_unicode(text)

    # Stage 2: Phone numbers (before dashes, currency, cardinals)
    def _phone_sub(m: re.Match) -> str:
        raw = m.group(0)
        prefix = "প্লাস " if raw.startswith("+") else ""
        rep = prefix + digits_to_bangla(raw)
        if trace is not None:
            trace.append({"stage": "phone", "src": raw, "dst": rep})
        return rep

    out = _PHONE_BD_RE.sub(_phone_sub, out)
    out = _PHONE_INTL_RE.sub(_phone_sub, out)
    out = _PHONE_ZERO_LONG_RE.sub(_phone_sub, out)

    # Stage 3: Currency
    def _curr_pre(m: re.Match) -> str:
        prefix = "মাইনাস " if m.group(1) else ""
        rep = prefix + _expand_currency(m.group(2), m.group(3), m.group(4), m.group(5))
        if trace is not None:
            trace.append({"stage": "currency", "src": m.group(0), "dst": rep})
        return rep

    def _curr_post(m: re.Match) -> str:
        prefix = "মাইনাস " if m.group(1) else ""
        rep = prefix + _expand_currency(m.group(4), m.group(2), m.group(3), None)
        if trace is not None:
            trace.append({"stage": "currency", "src": m.group(0), "dst": rep})
        return rep

    out = _CURR_PREFIX_RE.sub(_curr_pre, out)
    out = _CURR_POSTFIX_RE.sub(_curr_post, out)

    # Stage 4: Times, Dates, and Years
    def _time_sub(m: re.Match) -> str:
        hh, mm = int(to_ascii_digits(m.group(1))), int(to_ascii_digits(m.group(2)))
        parts = [f"{number_to_bangla(hh)}টা"]
        if mm > 0:
            parts.append(number_to_bangla(mm))
        if m.group(3):
            ss = int(to_ascii_digits(m.group(3)))
            if ss > 0:
                parts.append(f"{number_to_bangla(ss)} সেকেন্ড")
        if m.group(4):
            parts.append("এ এম" if m.group(4).upper() == "AM" else "পি এম")
        rep = " ".join(parts)
        if trace is not None:
            trace.append({"stage": "time", "src": m.group(0), "dst": rep})
        return rep

    out = _TIME_RE.sub(_time_sub, out)

    def _date_iso_sub(m: re.Match) -> str:
        yyyy, mm, dd = (int(to_ascii_digits(m.group(i))) for i in (1, 3, 4))
        if not (1000 <= yyyy <= 2999 and 1 <= mm <= 12 and 1 <= dd <= 31):
            return m.group(0)
        rep = f"{ordinal_to_bangla(dd, 'date')} {MONTH_NAMES[mm]} {year_to_bangla(yyyy, opts.year_century_style)}"
        if trace is not None:
            trace.append({"stage": "date", "src": m.group(0), "dst": rep})
        return rep

    out = _DATE_ISO_RE.sub(_date_iso_sub, out)

    def _date_num_sub(m: re.Match) -> str:
        dd, mm, yyyy = (int(to_ascii_digits(m.group(i))) for i in (1, 2, 3))
        if not (1 <= dd <= 31 and 1 <= mm <= 12):
            return m.group(0)
        rep = f"{ordinal_to_bangla(dd, 'date')} {MONTH_NAMES[mm]} {year_to_bangla(yyyy, opts.year_century_style)}"
        if trace is not None:
            trace.append({"stage": "date", "src": m.group(0), "dst": rep})
        return rep

    out = _DATE_NUM_RE.sub(_date_num_sub, out)

    def _date_ord_sub(m: re.Match) -> str:
        dd = int(to_ascii_digits(m.group(1)))
        if 1 <= dd <= 31:
            rep = ordinal_to_bangla(dd, "date")
            if trace is not None:
                trace.append({"stage": "date_ordinal", "src": m.group(0), "dst": rep})
            return rep
        return m.group(0)

    out = _DATE_ORD_RE.sub(_date_ord_sub, out)

    def _yr_month(m: re.Match) -> str:
        yyyy = int(to_ascii_digits(m.group(2)))
        if 1000 <= yyyy <= 2199:
            rep = f"{m.group(1)} {year_to_bangla(yyyy, opts.year_century_style)}"
            if trace is not None:
                trace.append({"stage": "year", "src": m.group(0), "dst": rep})
            return rep
        return m.group(0)

    def _yr_sal(m: re.Match) -> str:
        yyyy = int(to_ascii_digits(m.group(1)))
        if 1000 <= yyyy <= 2199:
            rep = f"{year_to_bangla(yyyy, opts.year_century_style)} {m.group(2)}"
            if trace is not None:
                trace.append({"stage": "year", "src": m.group(0), "dst": rep})
            return rep
        return m.group(0)

    out = _YEAR_AFTER_MONTH_RE.sub(_yr_month, out)
    out = _YEAR_BEFORE_SAL_RE.sub(_yr_sal, out)

    # Stage 5: Percentages & Numeric Ranges
    def _pct_sub(m: re.Match) -> str:
        prefix = "মাইনাস " if m.group(1) else ""
        raw = m.group(2)
        if "." in raw:
            a, b = raw.split(".", 1)
            num = decimal_to_bangla(a, b)
        else:
            num = number_to_bangla(int(to_ascii_digits(raw).replace(",", "")))
        rep = f"{prefix}{num} শতাংশ"
        if trace is not None:
            trace.append({"stage": "percent", "src": m.group(0), "dst": rep})
        return rep

    def _range_sub(m: re.Match) -> str:
        a, b = int(to_ascii_digits(m.group(1))), int(to_ascii_digits(m.group(2)))
        rep = f"{number_to_bangla(a)} থেকে {number_to_bangla(b)}"
        if trace is not None:
            trace.append({"stage": "range", "src": m.group(0), "dst": rep})
        return rep

    out = _PCT_RE.sub(_pct_sub, out)
    out = _RANGE_RE.sub(_range_sub, out)

    # Stage 6: Units (before abbreviations & decimals so '98.6°F' separates cleanly)
    def _unit_sub(m: re.Match) -> str:
        rep = f"{m.group(1)} {_UNIT_MAP[m.group(2)]}"
        if trace is not None:
            trace.append({"stage": "unit", "src": m.group(0), "dst": rep})
        return rep

    out = _UNIT_RE.sub(_unit_sub, out)

    # Stage 7: Abbreviations (consumes trailing '.' and colloquial visarga)
    def _abbrev_sub(m: re.Match) -> str:
        rep = _ABBREV_MAP[m.group(1)]
        if trace is not None:
            trace.append({"stage": "abbrev", "src": m.group(0), "dst": rep})
        return rep

    out = _ABBREV_RE.sub(_abbrev_sub, out)

    # Stage 8: Decimals & Fractions
    def _dec_sub(m: re.Match) -> str:
        prefix = "মাইনাস " if m.group(1) else ""
        rep = prefix + decimal_to_bangla(m.group(2), m.group(3))
        if trace is not None:
            trace.append({"stage": "decimal", "src": m.group(0), "dst": rep})
        return rep

    def _frac_sub(m: re.Match) -> str:
        prefix = "মাইনাস " if m.group(1) else ""
        a, b = int(to_ascii_digits(m.group(2))), int(to_ascii_digits(m.group(3)))
        rep = f"{prefix}{number_to_bangla(a)} বাই {number_to_bangla(b)}"
        if trace is not None:
            trace.append({"stage": "fraction", "src": m.group(0), "dst": rep})
        return rep

    out = _DECIMAL_RE.sub(_dec_sub, out)
    out = _FRACTION_RE.sub(_frac_sub, out)

    # Stage 9: Ordinals, Unary Negatives, and Cardinals (up to recursive koti)
    def _tatsama_ord(m: re.Match) -> str:
        n = int(to_ascii_digits(m.group(1)))
        if 1 <= n <= 20:
            rep = ordinal_to_bangla(n, "tatsama")
            if trace is not None:
                trace.append({"stage": "ordinal", "src": m.group(0), "dst": rep})
            return rep
        return m.group(0)

    def _tomo_ord(m: re.Match) -> str:
        n = int(to_ascii_digits(m.group(1)))
        rep = f"{number_to_bangla(n)}তম"
        if trace is not None:
            trace.append({"stage": "ordinal", "src": m.group(0), "dst": rep})
        return rep

    def _neg_sub(m: re.Match) -> str:
        n = int(to_ascii_digits(m.group(1)).replace(",", ""))
        rep = f"মাইনাস {number_to_bangla(n)}"
        if trace is not None:
            trace.append({"stage": "negative", "src": m.group(0), "dst": rep})
        return rep

    out = _TATSAMA_ORD_RE.sub(_tatsama_ord, out)
    out = _TOMO_ORD_RE.sub(_tomo_ord, out)
    out = _NEG_NUM_RE.sub(_neg_sub, out)

    # Stage 10 (before plain cardinals for alphanumerics like COVID-19!)
    if opts.expand_latin:
        out = normalize_latin(out, trace=trace)

    # Remaining cardinals (including comma-grouped numbers up to 10^15)
    def _card_sub(m: re.Match) -> str:
        raw = to_ascii_digits(m.group(1))
        has_comma = "," in raw
        clean = raw.replace(",", "")
        if not has_comma and len(clean) > 12:
            rep = digits_to_bangla(clean)
        else:
            rep = number_to_bangla(int(clean))
        if trace is not None:
            trace.append({"stage": "cardinal", "src": m.group(0), "dst": rep})
        return rep

    out = _GROUPED_OR_CARDINAL_RE.sub(_card_sub, out)
    return " ".join(_compose_nukta(out).split())
