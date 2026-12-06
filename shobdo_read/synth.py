"""HarfBuzz/RAQM synthetic Bangla OCR renderer (12 SIL OFL 1.1 fonts) + OCR corruption generator."""

from __future__ import annotations

import random

from .vocab import normalize_ocr_nfc

OFL_BENGALI_FONTS: tuple[str, ...] = (
    "NotoSansBengali-Regular.ttf",
    "NotoSerifBengali-Regular.ttf",
    "TiroBangla-Regular.ttf",
    "HindSiliguri-Regular.ttf",
    "AnekBangla-Regular.ttf",
    "BalooDa2-Regular.ttf",
    "Mina-Regular.ttf",
    "Galada-Regular.ttf",
    "Atma-Regular.ttf",
    "Alkatra-Regular.ttf",
    "NotoSansBengali-Bold.ttf",
    "HindSiliguri-SemiBold.ttf",
)

_OCR_VISUAL_CONFUSIONS: tuple[tuple[str, str], ...] = (
    ("ব", "র"), ("র", "ব"), ("ক", "ফ"), ("য", "ষ"), ("ষ", "য"),
    ("খ", "ঘ"), ("ত", "ভ"), ("ম", "স"), ("ন", "ণ"), ("ড", "ড়"),
    ("ড়", "ড"), ("ী", "ি"), ("ূ", "ু"), ("ো", "ে"), ("ৈ", "ে"),
)


def canonicalize_ocr_label(text: str) -> str:
    return normalize_ocr_nfc(text)


def assert_raqm_available() -> None:
    """Hard gate ensuring HarfBuzz/libraqm complex Indic shaping is active before rendering synth data."""
    from PIL import features

    if not features.check("raqm"):
        raise RuntimeError(
            "Pillow libraqm/HarfBuzz shaping is unavailable; Bengali conjuncts & kars will render broken. "
            "Install libraqm0/libharfbuzz0 or use PangoCairo before generating synthetic OCR images."
        )


def corrupt_bangla_ocr(text: str, rng: random.Random) -> str | None:
    """Synthesize realistic Bangla OCR visual glyph/kar confusions for Sense <fix> training."""
    cands = [pair for pair in _OCR_VISUAL_CONFUSIONS if pair[0] in text]
    if not cands:
        return None
    out = text
    rng.shuffle(cands)
    for a, b in cands[: rng.randint(1, min(2, len(cands)))]:
        out = out.replace(a, b, 1)
    return out if out != text else None
