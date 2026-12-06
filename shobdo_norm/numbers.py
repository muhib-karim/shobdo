"""Spoken Bangla number, ordinal, date-ordinal, year, and decimal conversion."""

from __future__ import annotations

BN_DIGIT_TRANS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")

BN_NUMS_0_99: tuple[str, ...] = tuple(
    (
        "শূন্য এক দুই তিন চার পাঁচ ছয় সাত আট নয় দশ এগারো বারো তেরো চৌদ্দ পনেরো ষোলো সতেরো আঠারো উনিশ "
        "বিশ একুশ বাইশ তেইশ চব্বিশ পঁচিশ ছাব্বিশ সাতাশ আটাশ উনত্রিশ ত্রিশ একত্রিশ বত্রিশ তেত্রিশ চৌত্রিশ পঁয়ত্রিশ ছত্রিশ সাঁইত্রিশ আটত্রিশ উনচল্লিশ "
        "চল্লিশ একচল্লিশ বিয়াল্লিশ তেতাল্লিশ চুয়াল্লিশ পঁয়তাল্লিশ ছেচল্লিশ সাতচল্লিশ আটচল্লিশ উনপঞ্চাশ পঞ্চাশ একান্ন বায়ান্ন তিপ্পান্ন চুয়ান্ন পঞ্চান্ন ছাপ্পান্ন সাতান্ন আটান্ন উনষাট "
        "ষাট একষট্টি বাষট্টি তেষট্টি চৌষট্টি পঁয়ষট্টি ছেষট্টি সাতষট্টি আটষট্টি উনসত্তর সত্তর একাত্তর বাহাত্তর তিয়াত্তর চুয়াত্তর পঁচাত্তর ছিয়াত্তর সাতাত্তর আটাত্তর উনআশি "
        "আশি একাশি বিরাশি তিরাশি চুরাশি পঁচাশি ছিয়াশি সাতাশি আটাশি উননব্বই নব্বই একানব্বই বিরানব্বই তিরানব্বই চুরানব্বই পঁচানব্বই ছিয়ানব্বই সাতানব্বই আটানব্বই নিরানব্বই"
    ).split()
)

TATSAMA_ORDINALS: dict[int, str] = {
    1: "প্রথম", 2: "দ্বিতীয়", 3: "তৃতীয়", 4: "চতুর্থ", 5: "পঞ্চম",
    6: "ষষ্ঠ", 7: "সপ্তম", 8: "অষ্টম", 9: "নবম", 10: "দশম",
    11: "একাদশ", 12: "দ্বাদশ", 13: "ত্রয়োদশ", 14: "চতুর্দশ", 15: "পঞ্চদশ",
    16: "ষোড়শ", 17: "সপ্তদশ", 18: "অষ্টাদশ", 19: "ঊনবিংশ", 20: "বিংশ",
}

DATE_ORDINALS: dict[int, str] = {
    1: "পহেলা", 2: "দোসরা", 3: "তেসরা", 4: "চৌঠা",
    5: "পাঁচই", 6: "ছয়ই", 7: "সাতই", 8: "আটই", 9: "নয়ই", 10: "দশই",
    11: "এগারোই", 12: "বারোই", 13: "তেরোই", 14: "চৌদ্দই", 15: "পনেরোই",
    16: "ষোলোই", 17: "সতেরোই", 18: "আঠারোই",
    19: "উনিশে", 20: "বিশে", 21: "একুশে", 22: "বাইশে", 23: "তেইশে",
    24: "চব্বিশে", 25: "পঁচিশে", 26: "ছাব্বিশে", 27: "সাতাশে", 28: "আটাশে",
    29: "উনত্রিশে", 30: "ত্রিশে", 31: "একত্রিশে",
}

MONTH_NAMES: dict[int, str] = {
    1: "জানুয়ারি", 2: "ফেব্রুয়ারি", 3: "মার্চ", 4: "এপ্রিল", 5: "মে", 6: "জুন",
    7: "জুলাই", 8: "আগস্ট", 9: "সেপ্টেম্বর", 10: "অক্টোবর", 11: "নভেম্বর", 12: "ডিসেম্বর",
}

ALL_MONTH_WORDS: frozenset[str] = frozenset(
    list(MONTH_NAMES.values())
    + [
        "বৈশাখ", "জ্যৈষ্ঠ", "আষাঢ়", "শ্রাবণ", "ভাদ্র", "আশ্বিন",
        "কার্তিক", "অগ্রহায়ণ", "পৌষ", "মাঘ", "ফাল্গুন", "চৈত্র",
    ]
)


def to_ascii_digits(s: str) -> str:
    return s.translate(BN_DIGIT_TRANS)


def digits_to_bangla(s: str) -> str:
    return " ".join(BN_NUMS_0_99[int(d)] for d in to_ascii_digits(s) if d.isdigit())


def number_to_bangla(n: int) -> str:
    """Convert any integer to natural spoken Bengali words (recursive up to koti)."""
    if n < 0:
        return "মাইনাস " + number_to_bangla(-n)
    if n < 100:
        return BN_NUMS_0_99[n]
    parts: list[str] = []
    for unit, name in ((10_000_000, "কোটি"), (100_000, "লক্ষ"), (1_000, "হাজার"), (100, "শো")):
        if n >= unit:
            q, n = divmod(n, unit)
            if unit == 100 and q < 10:
                parts.append(BN_NUMS_0_99[q] + "শো")
            else:
                parts.append(f"{number_to_bangla(q)} {name}")
    if n:
        parts.append(BN_NUMS_0_99[n])
    return " ".join(parts)


def ordinal_to_bangla(n: int, form: str = "tatsama") -> str:
    """Convert positive integer ordinal into spoken Bangla."""
    if form == "date":
        if n in DATE_ORDINALS:
            return DATE_ORDINALS[n]
        return number_to_bangla(n) + "শে"
    if form == "tatsama" and n in TATSAMA_ORDINALS:
        return TATSAMA_ORDINALS[n]
    return number_to_bangla(n) + "তম"


def year_to_bangla(year: int, century_style: bool = True) -> str:
    """Spoken Bangla year: 1100-1999 century form (e.g. 1971 -> উনিশশো একাত্তর); 2000-2099 cardinal."""
    if century_style and 1100 <= year <= 1999:
        c, rem = divmod(year, 100)
        head = BN_NUMS_0_99[c] + "শো"
        return head if rem == 0 else f"{head} {BN_NUMS_0_99[rem]}"
    return number_to_bangla(year)


def decimal_to_bangla(int_str: str, frac_str: str) -> str:
    """Speak integer part as cardinal and fractional digits one by one."""
    i_clean = to_ascii_digits(int_str).replace(",", "")
    f_clean = to_ascii_digits(frac_str)
    i_word = number_to_bangla(int(i_clean)) if i_clean else "শূন্য"
    return f"{i_word} দশমিক {digits_to_bangla(f_clean)}"
