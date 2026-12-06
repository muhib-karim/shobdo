"""Shobdo Norm: 10-stage deterministic Bangla text normalizer (pure stdlib, 1:1 JS parity)."""

from __future__ import annotations

from .latin import expand_latin_token, latin_to_bangla_lts, spell_acronym
from .numbers import (
    BN_NUMS_0_99,
    DATE_ORDINALS,
    MONTH_NAMES,
    TATSAMA_ORDINALS,
    decimal_to_bangla,
    digits_to_bangla,
    number_to_bangla,
    ordinal_to_bangla,
    to_ascii_digits,
    year_to_bangla,
)
from .rules import NormOptions, normalize_text

__all__ = [
    "BN_NUMS_0_99",
    "DATE_ORDINALS",
    "MONTH_NAMES",
    "NormOptions",
    "TATSAMA_ORDINALS",
    "decimal_to_bangla",
    "digits_to_bangla",
    "expand_latin_token",
    "latin_to_bangla_lts",
    "normalize_text",
    "number_to_bangla",
    "ordinal_to_bangla",
    "spell_acronym",
    "to_ascii_digits",
    "year_to_bangla",
]
