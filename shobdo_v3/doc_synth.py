"""Realistic full-page Bangladeshi document synthesizer (Prescriptions, Porcha/Khatian HTML Tables, Bangla Docs)."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import random
import subprocess
import unicodedata
from typing import Any

from PIL import Image, ImageDraw, ImageFilter, ImageFont, features

from shobdo_v3.pharma_bd import (
    BD_DOSAGE_PATTERNS,
    BD_DURATIONS,
    BD_MEDICINES,
    BD_TIMINGS,
    schedule_to_spoken_bangla,
)

_ASCII_TO_BN = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")
_LAYOUT_ENGINE = ImageFont.Layout.RAQM if features.check("raqm") else ImageFont.Layout.BASIC

_CLINICS = (
    ("ঢাকা মেডিকেল কনসাল্টেশন সেন্টার", "ধানমন্ডি, ঢাকা-১২০৫"),
    ("চট্টগ্রাম পপুলার হেলথ কেয়ার", "পাঁচলাইশ, চট্টগ্রাম"),
    ("সিলেট মেডিকেয়ার ডায়াগনস্টিক", "জিন্দাবাজার, সিলেট"),
    ("রাজশাহী সিটি মেডিকেল সেন্টার", "সাহেব বাজার, রাজশাহী"),
    ("খুলনা আধুনিক স্বাস্থ্য সেবা", "সোনাডাঙ্গা, খুলনা"),
)
_DOCTORS = (
    ("ডা. মাহমুদুল হাসান", "এমবিবিএস, এফসিপিএস (মেডিসিন)"),
    ("ডা. ফারহানা রহমান", "এমবিবিএস, এমডি (হৃদরোগ)"),
    ("ডা. তানভীর আহমেদ", "এমবিবিএস, বিসিএস (স্বাস্থ্য)"),
    ("ডা. নুসরাত জাহান", "এমবিবিএস, ডিজিও"),
)
_PATIENTS = ("মোঃ করিম উদ্দিন", "রহিমা বেগম", "তানজিল ইসলাম", "সাদিয়া আক্তার", "জাহিদুল হক", "নাজমুল কবির")
_DISTRICTS = (
    ("ঢাকা", "সাভার", "বিরুলিয়া"),
    ("কুমিল্লা", "দাউদকান্দি", "গৌরীপুর"),
    ("সিলেট", "বিয়ানীবাজার", "মাথিউরা"),
    ("রাজশাহী", "পবা", "নওহাটা"),
    ("খুলনা", "ডুমুরিয়া", "চুকনগর"),
    ("বগুড়া", "শেরপুর", "মির্জাপুর"),
    ("বরিশাল", "উজিরপুর", "শিকারপুর"),
)
_LAND_CLASSES = ("নাল", "ভিটি", "বাড়ি", "পুকুর", "চারা", "বোরো", "বাগান")
_OWNERS = (
    "মোঃ আব্দুল হামিদ (পিতা: মৃত জব্বার আলী)",
    "হালিমা খাতুন (স্বামী: মোঃ রফিকুল ইসলাম)",
    "সাইফুল ইসলাম (পিতা: আব্দুর রহমান)",
    "কামরুজ্জামান মিয়া (পিতা: হাবিবুর রহমান)",
    "মর্জিনা বেগম (পিতা: সিরাজুল হক)",
    "আনোয়ার হোসেন (পিতা: শামসুল আলম)",
)
_DEFAULT_PARAGRAPHS = (
    "বাংলাদেশের ডিজিটাল সেবা এখন গ্রাম পর্যায়ে পৌঁছে যাচ্ছে। নাগরিকেরা মোবাইল ফোনের মাধ্যমে জমির খতিয়ান ও চিকিৎসার তথ্য সহজে যাচাই করতে পারেন।",
    "রোগীর সঠিক ডোজ ও সময়মতো ওষুধ সেবন নিশ্চিত করতে বাংলা ভাষায় স্পষ্ট নির্দেশনা অত্যন্ত জরুরি। এতে ভুল ওষুধ খাওয়ার ঝুঁকি কমে।",
    "সরকারি ও বেসরকারি দপ্তরের পুরনো কাগজপত্র সংরক্ষণের জন্য নির্ভুল বাংলা ওসিআর এবং টেবিল রূপান্তর ব্যবস্থা অপরিহার্য।",
    "আঞ্চলিক উচ্চারণ ও বাংলিশ মিশ্রিত কথাবার্তা বুঝতে পারলে কণ্ঠনির্ভর সেবা সাধারণ মানুষের দৈনন্দিন জীবনে বাস্তব ভূমিকা রাখবে।",
)


def to_bn_digits(val: str | int) -> str:
    return str(val).translate(_ASCII_TO_BN)


def discover_bangla_fonts() -> dict[str, list[str]]:
    """Locate Bengali and Latin TTF/OTF fonts via fc-list and standard Linux directories."""
    bn_paths: list[str] = []
    latin_paths: list[str] = []
    try:
        out = subprocess.check_output(["fc-list", ":lang=bn", "-f", "%{file}\n"], text=True, timeout=5)
        for line in out.splitlines():
            p = line.strip()
            if p and Path(p).is_file() and p not in bn_paths:
                bn_paths.append(p)
    except Exception:
        pass
    for root in (
        Path("/usr/share/fonts"),
        Path.home() / ".local" / "share" / "fonts",
        Path("/home/ubuntu/.local/share/fonts"),
    ):
        if not root.is_dir():
            continue
        for pat in ("*Bengali*.ttf", "*Bengali*.otf", "*Lohit*Beng*.ttf", "*Kalpurush*.ttf", "*Solaiman*.ttf"):
            for fp in sorted(root.rglob(pat)):
                s = str(fp)
                if s not in bn_paths:
                    bn_paths.append(s)
        for pat in ("*FreeSans*.ttf", "*FreeSerif*.ttf", "*DejaVuSans*.ttf", "*LiberationSans*.ttf", "*NotoSans-Regular*.ttf"):
            for fp in sorted(root.rglob(pat)):
                s = str(fp)
                if s not in latin_paths:
                    latin_paths.append(s)
    # Filter out bitmap/non-scalable or broken Unifont preference if Noto/Lohit exists
    preferred_bn = [p for p in bn_paths if "unifont" not in p.lower()]
    if preferred_bn:
        bn_paths = preferred_bn
    if not bn_paths:
        raise RuntimeError("No Bengali TrueType/OpenType fonts found; install fonts-noto-core and fonts-beng.")
    if not latin_paths:
        latin_paths = list(bn_paths)
    return {"bn": bn_paths, "latin": latin_paths}


def _load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(path, size=size, layout_engine=_LAYOUT_ENGINE)
    except Exception:
        return ImageFont.truetype(path, size=size)


def _apply_camera_degradation(img: Image.Image, rng: random.Random) -> Image.Image:
    """Apply realistic smartphone-photo artifacts (paper tint, uneven shadow, tilt, JPEG noise)."""
    w, h = img.size
    out = img.convert("RGB")
    # Optional crease / fold line
    if rng.random() < 0.55:
        draw = ImageDraw.Draw(out)
        y_fold = rng.randint(int(h * 0.28), int(h * 0.72))
        shade = rng.randint(205, 228)
        draw.line([(0, y_fold), (w, y_fold + rng.randint(-12, 12))], fill=(shade, shade - 3, shade - 6), width=rng.randint(2, 4))
    # Subtle rotation simulating handheld phone capture
    angle = rng.uniform(-2.2, 2.2)
    bg_col = (rng.randint(232, 246), rng.randint(228, 243), rng.randint(218, 236))
    out = out.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=bg_col)
    if rng.random() < 0.40:
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.25, 0.65)))
    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=rng.randint(60, 90))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _draw_stamp(draw: ImageDraw.ImageDraw, cx: int, cy: int, label: str, font: ImageFont.FreeTypeFont, rng: random.Random) -> None:
    col = rng.choice([(45, 72, 158), (150, 46, 52), (44, 118, 76)])
    r = rng.randint(38, 48)
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=col, width=2)
    draw.ellipse((cx - r + 5, cy - r + 5, cx + r - 5, cy + r - 5), outline=col, width=1)
    draw.text((cx - r + 10, cy - 10), label, fill=col, font=font)


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur: list[str] = []
    for w in words:
        trial = " ".join([*cur, w])
        bbox = draw.textbbox((0, 0), trial, font=font)
        if (bbox[2] - bbox[0]) <= max_width or not cur:
            cur.append(w)
        else:
            lines.append(" ".join(cur))
            cur = [w]
    if cur:
        lines.append(" ".join(cur))
    return lines


def render_prescription_page(rng: random.Random, fonts: dict[str, list[str]]) -> dict[str, Any]:
    """Render a synthetic Bangladeshi handwritten/mixed prescription page and exact JSON target."""
    w, h = rng.choice([(820, 1060), (880, 1120)])
    paper = (rng.randint(243, 252), rng.randint(240, 249), rng.randint(232, 245))
    img = Image.new("RGB", (w, h), paper)
    draw = ImageDraw.Draw(img)

    f_bn = rng.choice(fonts["bn"])
    f_lat = rng.choice(fonts["latin"])
    f_hdr = _load_font(f_bn, 25)
    f_sub = _load_font(f_bn, 17)
    f_rx = _load_font(f_lat, 32)
    f_med = _load_font(f_lat, rng.randint(21, 24))
    f_dos = _load_font(f_bn, rng.randint(19, 22))

    clinic, loc = rng.choice(_CLINICS)
    doc, deg = rng.choice(_DOCTORS)
    pat = rng.choice(_PATIENTS)
    age = to_bn_digits(rng.randint(18, 76))
    date_s = f"{to_bn_digits(rng.randint(1, 28)):>2}/{to_bn_digits(rng.randint(1, 12)):>2}/২০২৬".replace(" ", "০")

    header_col = rng.choice([(18, 52, 112), (20, 92, 68), (28, 32, 42)])
    draw.text((42, 32), clinic, fill=header_col, font=f_hdr)
    draw.text((42, 66), f"{loc}  |  {doc} ({deg})", fill=(48, 54, 64), font=f_sub)
    draw.line([(36, 102), (w - 36, 102)], fill=header_col, width=2)
    draw.text((42, 116), f"রোগী: {pat}    বয়স: {age} বছর    তারিখ: {date_s}", fill=(30, 30, 35), font=f_sub)
    draw.line([(36, 148), (w - 36, 148)], fill=(155, 162, 172), width=1)
    draw.line([(215, 154), (215, h - 100)], fill=(165, 172, 182), width=1)

    draw.text((42, 170), "C/C:\nFever\nWeakness\nAcidity", fill=(52, 58, 78), font=_load_font(f_lat, 17))
    draw.text((236, 168), "Rx", fill=header_col, font=f_rx)

    n_meds = rng.randint(3, 6)
    chosen = rng.sample(BD_MEDICINES, k=n_meds)
    meds_gt: list[dict[str, str]] = []
    ink = rng.choice([(22, 34, 88), (18, 22, 32), (28, 46, 112)])
    y = 225
    for idx, m in enumerate(chosen, 1):
        dosage = rng.choice(BD_DOSAGE_PATTERNS)
        timing = rng.choice(BD_TIMINGS)
        duration = rng.choice(BD_DURATIONS)
        meds_gt.append({
            "brand": m["brand"],
            "generic": m["generic"],
            "strength": m["strength"],
            "form": m["form"],
            "dosage": dosage,
            "timing": timing,
            "duration": duration,
        })
        dx = rng.randint(-6, 10)
        line1 = f"{idx}. {m['form']}. {m['brand']} {m['strength']}"
        line2 = f"    {dosage} — {timing} — {duration}"
        # Render slightly rotated patch per handwritten line for realistic slant
        patch = Image.new("RGBA", (w - 260, 86), (0, 0, 0, 0))
        pdraw = ImageDraw.Draw(patch)
        pdraw.text((8, 4), line1, fill=(*ink, 255), font=f_med)
        pdraw.text((16, 36), line2, fill=(*ink, 255), font=f_dos)
        patch = patch.rotate(rng.uniform(-1.6, 1.6), resample=Image.Resampling.BICUBIC, expand=False)
        img.paste(patch, (238 + dx, y), patch)
        y += rng.randint(92, 112)

    # Signature squiggle + stamp
    sx, sy = w - 220, h - 115
    pts = [(sx + i * 12, sy + rng.randint(-12, 12)) for i in range(11)]
    draw.line(pts, fill=ink, width=2)
    draw.text((sx, sy + 22), doc, fill=(45, 48, 56), font=_load_font(f_bn, 15))
    if rng.random() < 0.7:
        _draw_stamp(draw, w - 120, h - 220, "সত্যায়িত", _load_font(f_bn, 14), rng)

    final_img = _apply_camera_degradation(img, rng)
    target_obj = {
        "doc_type": "prescription",
        "medicines": meds_gt,
        "spoken_bangla": schedule_to_spoken_bangla(meds_gt),
    }
    return {
        "task": "prescription",
        "image": final_img,
        "prompt": (
            "Read this Bangladeshi medical prescription photo accurately. "
            "Output valid JSON with keys 'doc_type', 'medicines' (each with brand, generic, strength, form, dosage, timing, duration), "
            "and 'spoken_bangla'."
        ),
        "target": unicodedata.normalize("NFC", json.dumps(target_obj, ensure_ascii=False)),
        "meta": target_obj,
    }


def render_porcha_table_page(rng: random.Random, fonts: dict[str, list[str]]) -> dict[str, Any]:
    """Render a synthetic Bangladeshi Khatian/Porcha land record page with multi-column HTML table target."""
    w, h = 980, 740
    paper = (rng.randint(238, 249), rng.randint(236, 246), rng.randint(226, 240))
    img = Image.new("RGB", (w, h), paper)
    draw = ImageDraw.Draw(img)

    f_bn = rng.choice(fonts["bn"])
    f_title = _load_font(f_bn, 24)
    f_sub = _load_font(f_bn, 17)
    f_th = _load_font(f_bn, 16)
    f_td = _load_font(f_bn, 15)

    dist, upz, mouza = rng.choice(_DISTRICTS)
    khatian_no = to_bn_digits(rng.randint(102, 4890))
    jl_no = to_bn_digits(rng.randint(12, 240))

    draw.text((340, 24), "বাংলাদেশ ফরম নং ৫৪৬২ (সংশোধিত)", fill=(28, 30, 36), font=f_sub)
    draw.text((370, 52), "খতিয়ান / পর্চা বিবরণী", fill=(18, 24, 34), font=f_title)
    meta_line = f"জেলা: {dist}   উপজেলা: {upz}   মৌজা: {mouza}   জে.এল. নং: {jl_no}   খতিয়ান নং: {khatian_no}"
    draw.text((52, 92), meta_line, fill=(32, 36, 44), font=f_sub)

    headers = ["দাগ নং", "জমির শ্রেণি", "অংশ", "পরিমাণ (শতাংশ)", "মালিক বা দখলদারের নাম ও ঠিকানা"]
    col_x = [42, 145, 290, 395, 555, 938]
    n_rows = rng.randint(3, 5)
    rows: list[list[str]] = []
    for _ in range(n_rows):
        dag = to_bn_digits(rng.randint(101, 2999))
        cls = rng.choice(_LAND_CLASSES)
        share = rng.choice(("১.০০০", "০.৫০০", "০.২৫০", "০.১২৫"))
        area = f"{to_bn_digits(rng.randint(5, 85))}.{to_bn_digits(rng.randint(10, 99))}"
        owner = rng.choice(_OWNERS)
        rows.append([dag, cls, share, area, owner])

    y = 136
    row_h = 56
    # Draw header row
    draw.rectangle((col_x[0], y, col_x[-1], y + row_h), outline=(42, 46, 54), width=2, fill=(228, 231, 235))
    for ci, hdr in enumerate(headers):
        draw.line([(col_x[ci], y), (col_x[ci], y + row_h * (n_rows + 1))], fill=(42, 46, 54), width=2)
        draw.text((col_x[ci] + 8, y + 16), hdr, fill=(18, 22, 28), font=f_th)
    draw.line([(col_x[-1], y), (col_x[-1], y + row_h * (n_rows + 1))], fill=(42, 46, 54), width=2)

    y_cur = y + row_h
    for r in rows:
        draw.line([(col_x[0], y_cur), (col_x[-1], y_cur)], fill=(42, 46, 54), width=1)
        for ci, val in enumerate(r):
            draw.text((col_x[ci] + 8, y_cur + 17), val, fill=(28, 30, 38), font=f_td)
        y_cur += row_h
    draw.line([(col_x[0], y_cur), (col_x[-1], y_cur)], fill=(42, 46, 54), width=2)

    if rng.random() < 0.75:
        _draw_stamp(draw, 820, h - 120, "ভূমি অফিস", _load_font(f_bn, 13), rng)

    html_rows = ["<tr>" + "".join(f"<th>{h_}</th>" for h_ in headers) + "</tr>"]
    for r in rows:
        html_rows.append("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>")
    target = f"# খতিয়ান / পর্চা বিবরণী\n{meta_line}\n<table>\n" + "\n".join(html_rows) + "\n</table>"
    final_img = _apply_camera_degradation(img, rng)
    return {
        "task": "porcha_table",
        "image": final_img,
        "prompt": (
            "Extract this Bangladeshi Khatian/Porcha document accurately into Markdown with an exact HTML <table> containing all columns and rows."
        ),
        "target": unicodedata.normalize("NFC", target),
        "meta": {"headers": headers, "rows": rows, "khatian_no": khatian_no},
    }


def render_bangla_doc_page(rng: random.Random, fonts: dict[str, list[str]], paragraphs: list[str] | None = None) -> dict[str, Any]:
    """Render a scanned multi-paragraph Bangla document page into clean Unicode NFC text."""
    w, h = 840, 1020
    paper = (rng.randint(240, 252), rng.randint(239, 250), rng.randint(234, 247))
    img = Image.new("RGB", (w, h), paper)
    draw = ImageDraw.Draw(img)

    f_bn = rng.choice(fonts["bn"])
    f_h1 = _load_font(f_bn, 26)
    f_body = _load_font(f_bn, 20)

    pool = paragraphs if paragraphs else list(_DEFAULT_PARAGRAPHS)
    picked = [rng.choice(pool) for _ in range(rng.randint(3, 4))]
    title = rng.choice(("বিজ্ঞপ্তি ও নির্দেশিকা", "নাগরিক সেবা বিবরণী", "বাংলা নথি ও প্রতিবেদন", "তথ্য সংকলন"))
    draw.text((54, 42), title, fill=(22, 26, 36), font=f_h1)
    draw.line([(54, 82), (w - 54, 82)], fill=(70, 76, 88), width=2)

    y = 108
    rendered_paras: list[str] = [title]
    for p in picked:
        lines = _wrap_text(draw, p, f_body, w - 120)
        for ln in lines:
            if y > h - 80:
                break
            draw.text((54, y), ln, fill=(26, 28, 34), font=f_body)
            y += 34
        rendered_paras.append(p)
        y += 20

    final_img = _apply_camera_degradation(img, rng)
    return {
        "task": "bangla_doc",
        "image": final_img,
        "prompt": "Transcribe the complete Bangla text from this scanned document image cleanly in Unicode.",
        "target": unicodedata.normalize("NFC", "\n\n".join(rendered_paras)),
        "meta": {"title": title},
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", action="store_true", help="Render 3 sample document pages and verify outputs.")
    p.add_argument("--out-dir", type=Path, default=Path("/tmp/shobdo_v3_doc_smoke"))
    args = p.parse_args()
    if not args.smoke:
        p.print_help()
        return 0
    fonts = discover_bangla_fonts()
    rng = random.Random(20261217)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    samples = [
        ("rx_sample.png", render_prescription_page(rng, fonts)),
        ("porcha_sample.png", render_porcha_table_page(rng, fonts)),
        ("doc_sample.png", render_bangla_doc_page(rng, fonts)),
    ]
    for fname, sample in samples:
        out_p = args.out_dir / fname
        sample["image"].save(out_p)
        assert out_p.stat().st_size > 5_000, f"Empty/tiny image {out_p}"
        assert len(sample["target"]) > 30
        if sample["task"] == "prescription":
            parsed = json.loads(sample["target"])
            assert parsed["doc_type"] == "prescription" and len(parsed["medicines"]) >= 3
        elif sample["task"] == "porcha_table":
            assert "<table>" in sample["target"] and "</table>" in sample["target"]
        print(f"SMOKE_OK {sample['task']:14s} -> {out_p} ({out_p.stat().st_size:,} B, target={len(sample['target'])} chars)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
