"""Spoken Bangla number, ordinal, date-ordinal, year, and decimal conversion."""

from __future__ import annotations

BN_DIGIT_TRANS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
BN_NUMS_0_99: tuple[str, ...] = tuple((
    "শূন্য এক দুই তিন চার পাঁচ ছয় সাত আট নয় দশ এগারো বারো তেরো চৌদ্দ পনেরো ষোলো সতেরো আঠারো উনিশ "
    "বিশ একুশ বাইশ তেইশ চব্বিশ পঁচিশ ছাব্বিশ সাতাশ আটাশ উনত্রিশ ত্রিশ একত্রিশ বত্রিশ তেত্রিশ চৌত্রিশ পঁয়ত্রিশ ছত্রিশ সাঁইত্রিশ আটত্রিশ উনচল্লিশ "
    "চল্লিশ একচল্লিশ বিয়াল্লিশ তেতাল্লিশ চুয়াল্লিশ পঁয়তাল্লিশ ছেচল্লিশ সাতচল্লিশ আটচল্লিশ উনপঞ্চাশ পঞ্চাশ একান্ন বায়ান্ন তিপ্পান্ন চুয়ান্ন পঞ্চান্ন ছাপ্পান্ন সাতান্ন আটান্ন উনষাট "
    "ষাট একষট্টি বাষট্টি তেষট্টি চৌষট্টি পঁয়ষট্টি ছেষট্টি সাতষট্টি আটষট্টি উনসত্তর সত্তর একাত্তর বাহাত্তর তিয়াত্তর চুয়াত্তর পঁচাত্তর ছিয়াত্তর সাতাত্তর আটাত্তর উনআশি "
    "আশি একাশি বিরাশি তিরাশি চুরাশি পঁচাশি ছিয়াশি সাতাশি আটাশি উননব্বই নব্বই একানব্বই বিরানব্বই তিরানব্বই চুরানব্বই পঁচানব্বই ছিয়ানব্বই সাতানব্বই আটানব্বই নিরানব্বই"
).split())
TATSAMA_ORDINALS: dict[int, str] = {i + 1: w for i, w in enumerate("প্রথম দ্বিতীয় তৃতীয় চতুর্থ পঞ্চম ষষ্ঠ সপ্তম অষ্টম নবম দশম একাদশ দ্বাদশ ত্রয়োদশ চতুর্দশ পঞ্চদশ ষোড়শ সপ্তদশ অষ্টাদশ ঊনবিংশ বিংশ".split())}
DATE_ORDINALS: dict[int, str] = {i + 1: w for i, w in enumerate((
    "পহেলা দোসরা তেসরা চৌঠা পাঁচই ছয়ই সাতই আটই নয়ই দশই এগারোই বারোই তেরোই চৌদ্দই পনেরোই ষোলোই সতেরোই আঠারোই "
    "উনিশে বিশে একুশে বাইশে তেইশে চব্বিশে পঁচিশে ছাব্বিশে সাতাশে আটাশে উনত্রিশে ত্রিশে একত্রিশে"
).split())}
MONTH_NAMES: dict[int, str] = {i + 1: w for i, w in enumerate("জানুয়ারি ফেব্রুয়ারি মার্চ এপ্রিল মে জুন জুলাই আগস্ট সেপ্টেম্বর অক্টোবর নভেম্বর ডিসেম্বর".split())}
ALL_MONTH_WORDS: frozenset[str] = frozenset([*MONTH_NAMES.values(), *"বৈশাখ জ্যৈষ্ঠ আষাঢ় শ্রাবণ ভাদ্র আশ্বিন কার্তিক অগ্রহায়ণ পৌষ মাঘ ফাল্গুন চৈত্র".split()])

def to_ascii_digits(s: str) -> str: return s.translate(BN_DIGIT_TRANS)
def digits_to_bangla(s: str) -> str: return " ".join(BN_NUMS_0_99[int(d)] for d in to_ascii_digits(s) if d.isdigit())

def number_to_bangla(n: int) -> str:
    """Convert any integer to natural spoken Bengali words (recursive up to koti)."""
    if n < 0: return "মাইনাস " + number_to_bangla(-n)
    if n < 100: return BN_NUMS_0_99[n]
    parts: list[str] = []
    for unit, name in ((10_000_000, "কোটি"), (100_000, "লক্ষ"), (1_000, "হাজার"), (100, "শো")):
        if n >= unit:
            q, n = divmod(n, unit)
            parts.append((BN_NUMS_0_99[q] + "শো") if (unit == 100 and q < 10) else f"{number_to_bangla(q)} {name}")
    if n: parts.append(BN_NUMS_0_99[n])
    return " ".join(parts)

def ordinal_to_bangla(n: int, form: str = "tatsama") -> str:
    """Convert positive integer ordinal into spoken Bangla."""
    if form == "date": return DATE_ORDINALS.get(n, number_to_bangla(n) + "শে")
    return TATSAMA_ORDINALS[n] if (form == "tatsama" and n in TATSAMA_ORDINALS) else number_to_bangla(n) + "তম"

def year_to_bangla(year: int, century_style: bool = True) -> str:
    """Spoken Bangla year: 1100-1999 century form (e.g. 1971 -> উনিশশো একাত্তর); 2000-2099 cardinal."""
    if century_style and 1100 <= year <= 1999:
        c, rem = divmod(year, 100); head = BN_NUMS_0_99[c] + "শো"
        return head if rem == 0 else f"{head} {BN_NUMS_0_99[rem]}"
    return number_to_bangla(year)

def decimal_to_bangla(int_str: str, frac_str: str) -> str:
    """Speak integer part as cardinal and fractional digits one by one."""
    i_clean = to_ascii_digits(int_str).replace(",", "")
    return f"{number_to_bangla(int(i_clean)) if i_clean else 'শূন্য'} দশমিক {digits_to_bangla(to_ascii_digits(frac_str))}"
