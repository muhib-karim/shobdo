"""Anisotropic DBNet unclipping, reading-order sort, H=48 Canvas parity resize, and Sense confidence gate."""

from __future__ import annotations

from collections.abc import Sequence

from .config import MAX_IMAGE_BYTES, MAX_IMAGE_PIXELS
from .vocab import is_valid_bengali_nfc


def validate_image_limits(width: int, height: int, byte_size: int) -> None:
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: {width}x{height}")
    if width * height > MAX_IMAGE_PIXELS:
        raise ValueError(f"Image exceeds 16 MP safety cap: {width}x{height} ({width * height:,} px)")
    if byte_size > MAX_IMAGE_BYTES:
        raise ValueError(f"Image exceeds 10 MB safety cap: {byte_size:,} bytes")


def unclip_box_anisotropic(
    box: tuple[float, float, float, float],
    *,
    unclip_x: float = 1.4,
    unclip_y: float = 1.9,
) -> tuple[float, float, float, float]:
    """Expand bounding box asymmetrically (height > width) to protect Bengali upper/lower matra & kar glyphs."""
    x0, y0, x1, y1 = (float(v) for v in box)
    w, h = max(1.0, x1 - x0), max(1.0, y1 - y0)
    dx = 0.5 * h * max(0.0, unclip_x - 1.0)
    dy = 0.5 * h * max(0.0, unclip_y - 1.0)
    return (x0 - dx, y0 - dy, x1 + dx, y1 + dy)


def sort_reading_order(lines: Sequence[dict]) -> list[dict]:
    """Top-to-bottom, left-to-right reading-order sort clustering lines within 50% of line height."""
    items = list(lines)
    if not items:
        return []
    avg_h = sum(max(1.0, b["box"][3] - b["box"][1]) for b in items) / len(items)
    row_band = max(4.0, 0.5 * avg_h)
    return sorted(items, key=lambda b: (int(b["box"][1] / row_band), b["box"][0]))


def resize_and_normalize_line_rgb(
    rgb: Sequence[int],
    in_w: int,
    in_h: int,
    target_h: int = 48,
    max_w: int = 640,
) -> tuple[list[float], int, int]:
    """Exact H=48 aspect-preserving bilinear RGB resize + [-1, 1] CHW normalization (1:1 JS mirror)."""
    if in_w <= 0 or in_h <= 0:
        raise ValueError("Input dimensions must be positive")
    scale = target_h / float(in_h)
    out_w = max(8, min(max_w, int(round(in_w * scale))))
    out_h = int(target_h)
    plane = out_h * out_w
    chw = [0.0] * (3 * plane)
    for y in range(out_h):
        sy = ((y + 0.5) * in_h / out_h) - 0.5
        y0 = max(0, min(in_h - 1, int(sy // 1)))
        y1 = min(in_h - 1, y0 + 1)
        wy = max(0.0, min(1.0, sy - y0))
        for x in range(out_w):
            sx = ((x + 0.5) * in_w / out_w) - 0.5
            x0 = max(0, min(in_w - 1, int(sx // 1)))
            x1 = min(in_w - 1, x0 + 1)
            wx = max(0.0, min(1.0, sx - x0))
            i00 = (y0 * in_w + x0) * 3
            i01 = (y0 * in_w + x1) * 3
            i10 = (y1 * in_w + x0) * 3
            i11 = (y1 * in_w + x1) * 3
            pix = y * out_w + x
            for c in range(3):
                v = (
                    rgb[i00 + c] * (1.0 - wx) * (1.0 - wy)
                    + rgb[i01 + c] * wx * (1.0 - wy)
                    + rgb[i10 + c] * (1.0 - wx) * wy
                    + rgb[i11 + c] * wx * wy
                )
                chw[c * plane + pix] = (v / 255.0 - 0.5) / 0.5
    return chw, out_h, out_w


def should_route_to_sense_fix(text: str, mean_conf: float, threshold: float = 0.92) -> bool:
    """Zero-overhead bypass when mean CTC confidence >=0.92 and NFC Bangla syntax is valid."""
    if not is_valid_bengali_nfc(text):
        return True
    return float(mean_conf) < float(threshold)
