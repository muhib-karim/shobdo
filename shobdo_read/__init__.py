"""Shobdo Read: Ultra-compact (~9.7 MB INT8) offline Bangla OCR (DBNet-Lite + SVTR-LCNet CTC)."""

from .config import MAX_IMAGE_BYTES, MAX_IMAGE_PIXELS, ReadConfig
from .vocab import READ_SYMBOLS, READ_VOCAB_SIZE

__all__ = ["MAX_IMAGE_BYTES", "MAX_IMAGE_PIXELS", "READ_SYMBOLS", "READ_VOCAB_SIZE", "ReadConfig"]
