"""HarfBuzz/RAQM synthetic Bangla OCR renderer (12 SIL OFL 1.1 fonts) + OCR corruption generator."""

from __future__ import annotations

from pathlib import Path
import random
import urllib.request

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

OFL_FONT_URLS: dict[str, str] = {
    "HindSiliguri-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/hindsiliguri/HindSiliguri-Regular.ttf",
    "HindSiliguri-SemiBold.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/hindsiliguri/HindSiliguri-SemiBold.ttf",
    "TiroBangla-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/tirobangla/TiroBangla-Regular.ttf",
    "Mina-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/mina/Mina-Regular.ttf",
    "Galada-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/galada/Galada-Regular.ttf",
    "Atma-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/atma/Atma-Regular.ttf",
    "NotoSansBengali-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/notosansbengali/NotoSansBengali%5Bwdth%2Cwght%5D.ttf",
    "NotoSerifBengali-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/notoserifbengali/NotoSerifBengali%5Bwdth%2Cwght%5D.ttf",
    "AnekBangla-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/anekbangla/AnekBangla%5Bwdth%2Cwght%5D.ttf",
    "BalooDa2-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/balooda2/BalooDa2%5Bwght%5D.ttf",
    "Alkatra-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/alkatra/Alkatra%5Bwght%5D.ttf",
}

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


def fetch_ofl_bengali_fonts(font_dir: Path) -> list[Path]:
    """Download SIL OFL 1.1 Bengali fonts into font_dir and fall back to installed Noto/Lohit Bengali fonts."""
    font_dir.mkdir(parents=True, exist_ok=True)
    found: list[Path] = []
    for fname, url in OFL_FONT_URLS.items():
        dst = font_dir / fname
        if not dst.is_file() or dst.stat().st_size < 10_000:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "shobdo-read-synth"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    data = resp.read()
                if len(data) > 10_000:
                    dst.write_bytes(data)
            except Exception:
                continue
        if dst.is_file() and dst.stat().st_size > 10_000:
            found.append(dst)
    for sys_glob in ("/usr/share/fonts/**/Noto*Bengali*.ttf", "/usr/share/fonts/**/Lohit*Bengali*.ttf"):
        for p in sorted(Path("/").glob(sys_glob.lstrip("/"))):
            if p.is_file() and p not in found:
                found.append(p)
    return found


def render_bangla_line_pil(
    text: str,
    font_path: Path,
    rng: random.Random,
    *,
    target_h: int = 48,
    max_w: int = 512,
    augment: bool = True,
):
    """Render a complex-shaped HarfBuzz/RAQM Bengali text line with print/UI/camera degradations."""
    from PIL import Image, ImageDraw, ImageFilter, ImageFont

    assert_raqm_available()
    txt = canonicalize_ocr_label(text)
    font_px = rng.randint(24, 34) if augment else 30
    font = ImageFont.truetype(str(font_path), font_px, layout_engine=ImageFont.Layout.RAQM)
    tmp = Image.new("RGB", (max_w * 2, target_h * 3), (255, 255, 255))
    td = ImageDraw.Draw(tmp)
    x0, y0, x1, y1 = td.textbbox((16, 16), txt, font=font)
    tw, th = max(8, int(x1 - x0)), max(8, int(y1 - y0))
    pad_x = rng.randint(6, 16) if augment else 10
    pad_y = rng.randint(6, 14) if augment else 8
    w, h = min(max_w * 2, tw + 2 * pad_x), max(target_h, th + 2 * pad_y)
    bg_luma = rng.randint(218, 255) if augment else 252
    bg = (
        max(0, min(255, bg_luma + rng.randint(-8, 4))),
        max(0, min(255, bg_luma + rng.randint(-8, 4))),
        max(0, min(255, bg_luma + rng.randint(-12, 4))),
    )
    fg_luma = rng.randint(0, 58) if augment else 15
    fg = (fg_luma, fg_luma, fg_luma)
    if augment and rng.random() < 0.12:
        bg, fg = (rng.randint(14, 38), rng.randint(18, 44), rng.randint(24, 52)), (236, 240, 246)
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)
    draw.text((pad_x - (x0 - 16), pad_y - (y0 - 16)), txt, font=font, fill=fg)
    if augment:
        if rng.random() < 0.35:
            img = img.rotate(rng.uniform(-2.2, 2.2), resample=Image.Resampling.BILINEAR, fillcolor=bg)
        if rng.random() < 0.25:
            img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.9)))
    new_w = max(8, min(max_w, int(round(img.width * (target_h / max(img.height, 1))))))
    return img.resize((new_w, target_h), Image.Resampling.BILINEAR), txt


def render_bangla_page_pil(lines: list[str], fonts: list[Path], rng: random.Random, *, size: int = 512):
    """Render a synthetic multi-line Bengali document page + exact DBNet line boxes and binary prob mask."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter, ImageFont

    assert_raqm_available()
    bg_v = rng.randint(226, 255)
    img = Image.new("RGB", (size, size), (bg_v, bg_v, max(210, bg_v - rng.randint(0, 10))))
    draw = ImageDraw.Draw(img)
    mask = np.zeros((size, size), dtype=np.float32)
    boxes: list[tuple[int, int, int, int]] = []
    y = rng.randint(18, 44)
    for raw in lines:
        if y >= size - 40:
            break
        txt = canonicalize_ocr_label(raw)
        fpx = rng.randint(18, 28)
        font = ImageFont.truetype(str(rng.choice(fonts)), fpx, layout_engine=ImageFont.Layout.RAQM)
        x = rng.randint(16, 48)
        bx0, by0, bx1, by1 = draw.textbbox((x, y), txt, font=font)
        if bx1 > size - 14:
            txt = txt[: max(6, int(len(txt) * (size - 24 - x) / max(bx1 - x, 1)))]
            bx0, by0, bx1, by1 = draw.textbbox((x, y), txt, font=font)
        if by1 >= size - 10 or bx1 - bx0 < 16 or by1 - by0 < 8:
            break
        fg = rng.randint(0, 52)
        draw.text((x, y), txt, font=font, fill=(fg, fg, fg))
        ix0, iy0, ix1, iy1 = max(0, int(bx0)), max(0, int(by0)), min(size, int(bx1)), min(size, int(by1))
        # Slightly shrunk DBNet core mask so adjacent Bangla matra/diacritic lines stay separated
        sh_y = max(1, int(0.18 * (iy1 - iy0)))
        sh_x = max(1, int(0.04 * (ix1 - ix0)))
        mask[iy0 + sh_y : max(iy0 + sh_y + 1, iy1 - sh_y), ix0 + sh_x : max(ix0 + sh_x + 1, ix1 - sh_x)] = 1.0
        boxes.append((ix0, iy0, ix1, iy1))
        y = iy1 + rng.randint(10, 26)
    if rng.random() < 0.25:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.8)))
    return img, mask, boxes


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
