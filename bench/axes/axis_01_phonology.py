"""Axis 1: Bangla Phonology v2.0 & 10-Stage Text Normalization Accuracy."""

from __future__ import annotations

from shobdo_norm import normalize_text
from shobdo_voice.text import word_to_phonemes

_PROBES = (
    ("বিপরীত", "b i p o r i t"),
    ("অপরাধী", "O p o r a d h i"),
    ("আশাহত", "a S a h O t o"),
    ("প্রসারিত", "p r o S a r i t o"),
    ("সংসদীয়", "S O N S o d i o"),
    ("করছি", "k o r c h i"),
    ("বলছি", "b o l c h i"),
    ("দেখেছি", "d e k h e c h i"),
    ("কালভার্ট", "k a l b h a r w"),
    ("ব্যাঙ্কিং", "b E N k i N"),
    ("আফশোস", "a p h S o s"),
    ("ভারতসচিব", "b h a r o t S o c i b"),
)

_NORM_PROBES = (
    ("৳১,২৫,০০০.৫০", "এক লক্ষ পঁচিশ হাজার টাকা পঞ্চাশ পয়সা"),
    ("ড. মো. করিমের জ্বর ৯৮.৬°F।", "ডক্টর মোহাম্মদ করিমের জ্বর আটানব্বই দশমিক ছয় ডিগ্রি ফারেনহাইট।"),
    ("১৬ই ডিসেম্বর ১৯৭১ ও ২৬/০৩/২০২৬", "ষোলোই ডিসেম্বর উনিশশো একাত্তর ও ছাব্বিশে মার্চ দুই হাজার ছাব্বিশ"),
)


def run() -> dict:
    ph_ok = sum(1 for w, exp in _PROBES if " ".join(word_to_phonemes(w, rules="v2", schema=1)[0]) == exp)
    nm_ok = sum(1 for s, exp in _NORM_PROBES if normalize_text(s) == exp)
    return {
        "axis": 1,
        "name": "phonology_and_normalization",
        "status": "ok" if ph_ok == len(_PROBES) and nm_ok == len(_NORM_PROBES) else "degraded",
        "metrics": {
            "phonology_v2_passed": ph_ok,
            "phonology_v2_total": len(_PROBES),
            "norm_passed": nm_ok,
            "norm_total": len(_NORM_PROBES),
        },
    }
