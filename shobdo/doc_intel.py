"""Shobdo Document Intelligence: commercial BD/IN KYC, NID, Invoice, Receipt, and Form JSON extractor.

License: Apache-2.0.
Zero top-level heavy dependencies (torch, numpy, onnx, onnxruntime, PIL imported lazily only for image OCR).
Combines Read (OCR) + Sense (selective NFC/typo repair) + Guard (PII redaction & safety firewall).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import re
from typing import Any
import unicodedata

from shobdo_guard.pii import (
    detect_pii,
    normalize_bengali_digits,
    redact_text,
)
from shobdo_guard.runtime import GuardONNX
from shobdo_read.postprocess import should_route_to_sense_fix

_NUKTA_COMPOSE: tuple[tuple[str, str], ...] = (
    ("\u09a1\u09bc", "\u09dc"),
    ("\u09a2\u09bc", "\u09dd"),
    ("\u09af\u09bc", "\u09df"),
)

_IMAGE_EXTS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"})

_MONTH_MAP: dict[str, int] = {
    "jan": 1, "january": 1, "জানুয়ারি": 1, "জানুয়ারি": 1,
    "feb": 2, "february": 2, "ফেব্রুয়ারি": 2, "ফেব্রুয়ারি": 2,
    "mar": 3, "march": 3, "মার্চ": 3,
    "apr": 4, "april": 4, "এপ্রিল": 4,
    "may": 5, "মে": 5,
    "jun": 6, "june": 6, "জুন": 6,
    "jul": 7, "july": 7, "জুলাই": 7,
    "aug": 8, "august": 8, "আগস্ট": 8,
    "sep": 9, "sept": 9, "september": 9, "সেপ্টেম্বর": 9,
    "oct": 10, "october": 10, "অক্টোবর": 10,
    "nov": 11, "november": 11, "নভেম্বর": 11,
    "dec": 12, "december": 12, "ডিসেম্বর": 12,
}

_NID_LINE_RE = re.compile(
    r"(?:smart\s*(?:nid|id)|national\s*id(?:\s*(?:no|num|number|card))?|voter\s*id|"
    r"n\.i\.d\.?(?:\s*(?:no|number))?|nid(?:\s*(?:no|num|number|id))?|"
    r"জাতীয়\s*পরিচয়\s*(?:পত্র)?(?:\s*(?:নং|নম্বর))?|এনআইডি(?:\s*(?:নং|নম্বর))?|"
    r"আইডি(?:\s*(?:নং|নম্বর))?)\s*[:：#=-]?\s*([0-9][0-9\s-]{8,22}[0-9])",
    re.IGNORECASE,
)

_NAME_LINE_RE = re.compile(
    r"^(?:(?!(?:father|mother|spouse|husband|wife|nominee|merchant|company|shop|"
    r"পিতার|মাতার|স্বামীর|স্ত্রীর|নমিনির|প্রতিষ্ঠানের|দোকানের)).)*?"
    r"\b(?:full\s*name|applicant\s*name|customer\s*name|holder\s*name|cardholder\s*name|name)"
    r"\s*[:：-]\s*(.+)$",
    re.IGNORECASE,
)
_BN_NAME_LINE_RE = re.compile(
    r"^(?:(?!(?:পিতার|মাতার|স্বামীর|স্ত্রীর|নমিনির|প্রতিষ্ঠানের|দোকানের)).)*?"
    r"(?:গ্রাহকের\s*নাম|আবেদনকারীর\s*নাম|পুরো\s*নাম|নাম)\s*[:：-]\s*(.+)$"
)
_NAME_LABEL_ONLY_RE = re.compile(
    r"^(?:নাম|গ্রাহকের\s*নাম|আবেদনকারীর\s*নাম|name|full\s*name)\s*[:：-]?\s*$",
    re.IGNORECASE,
)
_NAME_TRAILING_SPLIT_RE = re.compile(
    r"\s+(?:father|mother|dob|date\s+of\s+birth|nid|phone|mobile|পিতা|মাতা|জন্ম|এনআইডি|ফোন)\b",
    re.IGNORECASE,
)

_DOB_LINE_RE = re.compile(
    r"(?:date\s*of\s*birth|d\.o\.b\.?|dob|birth\s*date|জন্ম\s*তারিখ|জন্মতারিখ)\s*[:：-]?\s*(.+)$",
    re.IGNORECASE,
)

_INVOICE_ID_RE = re.compile(
    r"\b(?:invoice|inv|bill|memo|receipt|voucher|challan|trx|transaction)"
    r"(?:\s*(?:no\.?|num|number|id|#))?\s*(?:[:：=#]|\s+-\s+)\s*([A-Za-z0-9][A-Za-z0-9/_-]{2,32})",
    re.IGNORECASE,
)
_BN_INVOICE_ID_RE = re.compile(
    r"(?:ইনভয়েস|চালান|বিল|রসিদ|ভাউচার|লেনদেন)\s*(?:নং|নম্বর|আইডি)?\s*(?:[:：=#]|\s+-\s+)\s*([A-Za-z0-9][A-Za-z0-9/_-]{2,32})"
)
_TRX_ID_RE = re.compile(
    r"(?:trx\s*id|tx\s*id|txn\s*id|ট্রানজেকশন\s*আইডি)\s*[:：#=-]?\s*([A-Za-z0-9]{5,24})",
    re.IGNORECASE,
)

_SUBTOTAL_RE = re.compile(
    r"(?:sub[\s-]*total|net\s*(?:amount|total)|উপমোট|সাবটোটাল|মোট\s*মূল্য|মোট\s*\(ভ্যাট\s*ছাড়া\))",
    re.IGNORECASE,
)
_VAT_RE = re.compile(
    r"(?:vat|tax|gst|মূসক|ভ্যাট|কর)(?:\s*\([^)]*\))?",
    re.IGNORECASE,
)
_DISCOUNT_RE = re.compile(r"(?:discount|ছাড়|ছাড়|ডিসকাউন্ট)", re.IGNORECASE)
_TOTAL_RE = re.compile(
    r"(?:grand\s*total|total\s*payable|total\s*amount|net\s*payable|amount\s*paid|"
    r"সর্বমোট(?:\s*টাকা)?|মোট\s*প্রদেয়|মোট\s*প্রদেয়|মোট\s*বিল|"
    r"^\s*total(?=$|[\s:：=.,/-])|^\s*মোট(?:\s*টাকা)?(?=$|[\s:：=.,/-]))",
    re.IGNORECASE,
)

_METADATA_LINE_RE = re.compile(
    r"^(?:date|তারিখ|invoice|inv|bill|receipt|challan|trx|ইনভয়েস|চালান|বিল\s*নং|রসিদ|"
    r"name|নাম|পিতা|মাতা|father|mother|dob|birth|জন্ম|nid|এনআইডি|phone|mobile|ফোন|মোবাইল|"
    r"email|ইমেইল|address|ঠিকানা|bkash|nagad|rocket|বিকাশ|নগদ|রকেট|account|একাউন্ট|অ্যাকাউন্ট|"
    r"customer|গ্রাহক|seller|বিক্রেতা|qty|item|description|বিবরণ|পরিমাণ|দর|টাকা)(?=$|[\s:：=.,/-])",
    re.IGNORECASE,
)

_ITEM_QTY_PRICE_AMT_RE = re.compile(
    r"^(?P<desc>.+?)\s+(?P<qty>\d+(?:\.\d+)?)\s*(?:[A-Za-z\u0980-\u09ff.]{1,10}\s+)?[xX×*@]\s*"
    r"(?P<unit>\d[\d,]*(?:\.\d+)?)\s*(?:=|টাকা|tk|bdt|inr|usd|৳|₹|\$)?\s*"
    r"(?P<amt>\d[\d,]*(?:\.\d+)?)\s*(?:টাকা|taka|tk\.?|bdt|inr|usd|rs\.?|৳|₹|\$|/-)?$",
    re.IGNORECASE,
)
_ITEM_QTY_PRICE_ONLY_RE = re.compile(
    r"^(?P<desc>.+?)\s+(?P<qty>\d+(?:\.\d+)?)\s*(?:[A-Za-z\u0980-\u09ff.]{1,10}\s+)?[xX×*@]\s*"
    r"(?P<unit>\d[\d,]*(?:\.\d+)?)\s*(?:টাকা|taka|tk\.?|bdt|inr|usd|rs\.?|৳|₹|\$|/-)?$",
    re.IGNORECASE,
)
_ITEM_COLS_3NUM_RE = re.compile(
    r"^(?P<desc>.+?)\s{1,}(?P<qty>\d+(?:\.\d+)?)\s{1,}(?P<unit>\d[\d,]*(?:\.\d+)?)\s{1,}"
    r"(?P<amt>\d[\d,]*(?:\.\d+)?)\s*(?:টাকা|taka|tk\.?|bdt|inr|usd|rs\.?|৳|₹|\$|/-)?$",
    re.IGNORECASE,
)
_ITEM_SINGLE_AMT_RE = re.compile(
    r"^(?P<desc>.+?)(?:\s*[:=-]\s*|\s{2,})(?:৳|₹|\$|BDT|TK|INR|USD|Rs\.?)?\s*"
    r"(?P<amt>\d[\d,]*(?:\.\d+)?)\s*(?:টাকা|taka|tk\.?|bdt|inr|usd|rs\.?|৳|₹|\$|/-)$",
    re.IGNORECASE,
)


def _normalize_bn_nfc(text: str) -> str:
    s = unicodedata.normalize("NFC", str(text or ""))
    if "\u09bc" in s:
        for src, dst in _NUKTA_COMPOSE:
            if src in s:
                s = s.replace(src, dst)
    return " ".join(s.split())


def _parse_money(raw: str) -> float | None:
    cleaned = normalize_bengali_digits(raw).replace(",", "")
    cleaned = re.sub(r"/-$", "", cleaned.strip())
    m = re.search(r"[-+]?\d+(?:\.\d+)?", cleaned)
    if not m:
        return None
    try:
        val = float(m.group(0))
        return round(val, 4)
    except ValueError:
        return None


def _extract_summary_amount(line_ascii: str) -> float | None:
    # Remove percentage annotations like (15%) or 15% before finding monetary amount
    no_pct = re.sub(r"\(?\s*\d+(?:\.\d+)?\s*%\s*\)?", " ", line_ascii)
    # Prefer number after ":" or "=" if present
    if ":" in no_pct or "=" in no_pct:
        tail = re.split(r"[:=]", no_pct)[-1]
        val = _parse_money(tail)
        if val is not None:
            return val
    matches = re.findall(r"\d[\d,]*(?:\.\d+)?", no_pct)
    if not matches:
        return None
    return _parse_money(matches[-1])


def _normalize_dob(raw: str) -> str | None:
    s = normalize_bengali_digits(_normalize_bn_nfc(raw))
    m_iso = re.search(r"\b((?:19|20)\d{2})[-/.](0?[1-9]|1[0-2])[-/.](0?[1-9]|[12]\d|3[01])\b", s)
    if m_iso:
        y, mo, d = int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
        return f"{y:04d}-{mo:02d}-{d:02d}"

    m_dmy = re.search(r"\b(0?[1-9]|[12]\d|3[01])[-/.](0?[1-9]|1[0-2])[-/.]((?:19|20)\d{2})\b", s)
    if m_dmy:
        d, mo, y = int(m_dmy.group(1)), int(m_dmy.group(2)), int(m_dmy.group(3))
        return f"{y:04d}-{mo:02d}-{d:02d}"

    # Month name formats: "15 Jan 1990", "১৫ জানুয়ারি ১৯৯০", "Jan 15, 1990"
    tokens = re.findall(r"[A-Za-z\u0980-\u09ff]+|\d+", s)
    for idx, tok in enumerate(tokens):
        mo = _MONTH_MAP.get(tok.lower())
        if mo is None:
            continue
        # Look for day before and year after (e.g. 15 Jan 1990)
        if idx >= 1 and idx + 1 < len(tokens):
            d_tok = re.sub(r"(?:st|nd|rd|th|ই|শে|রা|ঠা|লা)$", "", tokens[idx - 1], flags=re.IGNORECASE)
            y_tok = tokens[idx + 1]
            if d_tok.isdigit() and y_tok.isdigit() and 1 <= int(d_tok) <= 31 and 1900 <= int(y_tok) <= 2099:
                return f"{int(y_tok):04d}-{mo:02d}-{int(d_tok):02d}"
        # Look for day and year after (e.g. Jan 15, 1990)
        if idx + 2 < len(tokens):
            d_tok = re.sub(r"(?:st|nd|rd|th|ই|শে|রা|ঠা|লা)$", "", tokens[idx + 1], flags=re.IGNORECASE)
            y_tok = tokens[idx + 2]
            if d_tok.isdigit() and y_tok.isdigit() and 1 <= int(d_tok) <= 31 and 1900 <= int(y_tok) <= 2099:
                return f"{int(y_tok):04d}-{mo:02d}-{int(d_tok):02d}"
    return None


def _normalize_phone_digits(raw: str) -> str:
    s = normalize_bengali_digits(raw).strip()
    plus = "+" if s.startswith("+") else ""
    digits = "".join(ch for ch in s if ch.isdigit())
    return f"{plus}{digits}"


def _detect_currency(text_nfc: str) -> str | None:
    low = text_nfc.lower()
    if "৳" in text_nfc or "টাকা" in text_nfc or "bdt" in low or re.search(r"\btk\.?\b|\btaka\b", low):
        return "BDT"
    if "₹" in text_nfc or "inr" in low or re.search(r"\brs\.?\b|rupees", low):
        return "INR"
    if "$" in text_nfc or "usd" in low:
        return "USD"
    return None


def _is_probable_label_line(line_ascii: str) -> bool:
    low = line_ascii.lower().strip()
    return bool(
        _NAME_LINE_RE.match(line_ascii)
        or _BN_NAME_LINE_RE.match(line_ascii)
        or _DOB_LINE_RE.match(line_ascii)
        or _NID_LINE_RE.search(line_ascii)
        or _INVOICE_ID_RE.search(line_ascii)
        or _BN_INVOICE_ID_RE.search(line_ascii)
        or any(k in low for k in ("father", "mother", "address", "পিতা", "মাতা", "ঠিকানা"))
    )


class ShobdoDocumentIntelligence:
    """Structured commercial BD/IN Document Intelligence via Read + Sense + Guard.

    Supports KYC forms, Bangladesh/India NIDs, Bangla/Banglish/English invoices, and
    payment receipts from either raw OCR lines or image bytes/paths.
    """

    def __init__(
        self,
        read: Any = None,
        sense: Any = None,
        guard: GuardONNX | None = None,
        *,
        models_dir: str | Path = "web/models",
        threads: int = 1,
        conf_threshold: float = 0.92,
        auto_load: bool = False,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.threads = max(1, int(threads))
        self.conf_threshold = float(conf_threshold)
        self.read = read
        self.sense = sense
        self.guard = guard if guard is not None else GuardONNX(models_dir=self.models_dir, threads=self.threads)

        if auto_load:
            self._ensure_ocr_engines(load_sense=True)

    def _ensure_ocr_engines(self, *, load_sense: bool = False) -> None:
        if self.read is None:
            from shobdo.read import ReadONNX

            self.read = ReadONNX(
                models_dir=self.models_dir,
                threads=self.threads,
                conf_threshold=self.conf_threshold,
            )
        if load_sense and self.sense is None:
            sense_meta = self.models_dir / "shobdo-sense-meta.json"
            if sense_meta.is_file():
                from shobdo import SenseONNX

                self.sense = SenseONNX(models_dir=self.models_dir, threads=self.threads)

    def _repair_line_with_sense(self, text: str, conf: float) -> tuple[str, bool]:
        if self.sense is None or not text:
            return text, False
        if not should_route_to_sense_fix(text, conf, threshold=self.conf_threshold):
            return text, False
        run_fn = getattr(self.sense, "run", None)
        if callable(run_fn):
            repaired = str(run_fn(text, mode="<fix>"))
            if repaired.strip():
                return repaired, repaired != text
        return text, False

    def extract_from_image(
        self,
        image_or_bytes: Any,
        *,
        redact: bool = False,
        mask_format: str = "[REDACTED:{type}]",
        force_sense: bool = False,
    ) -> dict[str, Any]:
        """Run Read OCR (+ optional Sense repair) on an image/bytes, then extract structured JSON."""
        self._ensure_ocr_engines(load_sense=True)
        read_fn = getattr(self.read, "read_image", None)
        if not callable(read_fn):
            raise RuntimeError("Configured read engine does not implement read_image()")

        # Call read_image safely whether it is ReadONNX or a 1-arg mock
        raw_lines = read_fn(image_or_bytes)
        if force_sense and self.sense is not None:
            boosted: list[dict[str, Any]] = []
            for item in raw_lines:
                if isinstance(item, dict):
                    d = dict(item)
                    d["conf"] = min(float(d.get("conf", 1.0)), max(0.0, self.conf_threshold - 0.05))
                    boosted.append(d)
                else:
                    boosted.append({"text": str(item), "conf": max(0.0, self.conf_threshold - 0.05)})
            raw_lines = boosted
        return self.extract_from_lines(raw_lines, redact=redact, mask_format=mask_format)

    def extract_from_lines(
        self,
        ocr_lines: Sequence[str | dict[str, Any]],
        *,
        redact: bool = False,
        mask_format: str = "[REDACTED:{type}]",
    ) -> dict[str, Any]:
        """Extract typed KYC / NID / Invoice / Receipt fields from raw OCR lines or line dicts."""
        norm_lines: list[dict[str, Any]] = []
        for idx, entry in enumerate(ocr_lines):
            if isinstance(entry, dict):
                raw_txt = str(entry.get("text", "") or "")
                conf = float(entry.get("conf", 0.95) if entry.get("conf") is not None else 0.95)
                box = entry.get("box")
                already_repaired = bool(entry.get("sense_repaired", False))
            else:
                raw_txt = str(entry or "")
                conf = 0.95
                box = None
                already_repaired = False

            nfc_txt = _normalize_bn_nfc(raw_txt)
            if not nfc_txt:
                continue
            repaired_flag = already_repaired
            if not already_repaired:
                repaired_txt, did_fix = self._repair_line_with_sense(nfc_txt, conf)
                if did_fix:
                    nfc_txt = _normalize_bn_nfc(repaired_txt)
                    repaired_flag = True
            norm_lines.append(
                {
                    "index": idx,
                    "text": nfc_txt,
                    "ascii_text": normalize_bengali_digits(nfc_txt),
                    "conf": round(max(0.0, min(1.0, conf)), 4),
                    "box": box,
                    "sense_repaired": repaired_flag,
                }
            )

        joined_nfc = "\n".join(ln["text"] for ln in norm_lines)
        joined_ascii = "\n".join(ln["ascii_text"] for ln in norm_lines)

        # Guard safety + PII scan
        guard_scan = self.guard.scan(joined_nfc)
        pii_spans = guard_scan["pii_spans"]
        redacted_text: str | None = None
        if redact:
            red_res = self.guard.redact(joined_nfc, mask_format=mask_format, include_scan=False)
            redacted_text = red_res["redacted_text"]

        # Extract core typed fields
        field_confidences: dict[str, float] = {}

        nid_number: str | None = None
        name: str | None = None
        dob: str | None = None
        phone: str | None = None
        wallet_or_account: str | None = None
        invoice_id: str | None = None
        line_items: list[dict[str, Any]] = []
        subtotal: float | None = None
        vat: float | None = None
        discount: float | None = None
        total: float | None = None

        n_lines = len(norm_lines)
        for i, ln in enumerate(norm_lines):
            txt_nfc = ln["text"]
            txt_asc = ln["ascii_text"]
            l_conf = ln["conf"]

            # 1. NID number
            if nid_number is None:
                m_nid = _NID_LINE_RE.search(txt_asc)
                if m_nid:
                    digits = "".join(ch for ch in m_nid.group(1) if ch.isdigit())
                    if len(digits) in (10, 13, 17) and not (len(digits) == 13 and digits.startswith("8801")):
                        nid_number = digits
                        field_confidences["nid_number"] = round(min(0.99, 0.96 * l_conf + 0.03), 4)
                elif re.search(r"(?:nid|জাতীয়\s*পরিচয়|এনআইডি)", txt_asc, re.IGNORECASE) and i + 1 < n_lines:
                    nxt_digits = "".join(ch for ch in norm_lines[i + 1]["ascii_text"] if ch.isdigit())
                    if len(nxt_digits) in (10, 13, 17):
                        nid_number = nxt_digits
                        field_confidences["nid_number"] = round(min(0.96, 0.92 * norm_lines[i + 1]["conf"]), 4)

            # 2. Holder Name (avoid Father/Mother/Spouse lines)
            if name is None:
                m_nm = _NAME_LINE_RE.match(txt_nfc) or _BN_NAME_LINE_RE.match(txt_nfc)
                if m_nm:
                    cand = _NAME_TRAILING_SPLIT_RE.split(m_nm.group(1).strip())[0].strip(" :-\t")
                    if cand and not any(ch.isdigit() for ch in cand):
                        name = cand
                        field_confidences["name"] = round(min(0.97, 0.94 * l_conf + 0.02), 4)
                elif _NAME_LABEL_ONLY_RE.match(txt_nfc) and i + 1 < n_lines:
                    nxt = norm_lines[i + 1]["text"]
                    if not _is_probable_label_line(norm_lines[i + 1]["ascii_text"]):
                        name = nxt.strip(" :-\t")
                        field_confidences["name"] = round(min(0.93, 0.90 * norm_lines[i + 1]["conf"]), 4)

            # 3. Date of Birth
            if dob is None:
                m_dob = _DOB_LINE_RE.match(txt_asc)
                if m_dob:
                    parsed_dob = _normalize_dob(m_dob.group(1))
                    if parsed_dob is not None:
                        dob = parsed_dob
                        field_confidences["dob"] = round(min(0.97, 0.94 * l_conf + 0.02), 4)
                elif re.search(r"(?:date\s*of\s*birth|dob|জন্ম\s*তারিখ)", txt_asc, re.IGNORECASE) and i + 1 < n_lines:
                    parsed_dob = _normalize_dob(norm_lines[i + 1]["ascii_text"])
                    if parsed_dob is not None:
                        dob = parsed_dob
                        field_confidences["dob"] = round(min(0.94, 0.90 * norm_lines[i + 1]["conf"]), 4)

            # 4. Invoice / Receipt / Trx ID
            if invoice_id is None:
                m_inv = _INVOICE_ID_RE.search(txt_asc) or _BN_INVOICE_ID_RE.search(txt_asc) or _TRX_ID_RE.search(txt_asc)
                if m_inv:
                    invoice_id = m_inv.group(1).strip(" .,:;")
                    field_confidences["invoice_id"] = round(min(0.97, 0.94 * l_conf + 0.02), 4)

            # 5. Summary financial fields (subtotal, vat, discount, total)
            if _SUBTOTAL_RE.search(txt_asc):
                val = _extract_summary_amount(txt_asc)
                if val is not None:
                    subtotal = val
                    field_confidences["subtotal"] = round(min(0.97, 0.94 * l_conf + 0.02), 4)
                continue

            if _VAT_RE.search(txt_asc) and not _TOTAL_RE.search(txt_asc):
                val = _extract_summary_amount(txt_asc)
                if val is not None:
                    vat = val
                    field_confidences["vat"] = round(min(0.96, 0.93 * l_conf + 0.02), 4)
                continue

            if _DISCOUNT_RE.search(txt_asc):
                val = _extract_summary_amount(txt_asc)
                if val is not None:
                    discount = val
                    field_confidences["discount"] = round(min(0.95, 0.92 * l_conf + 0.02), 4)
                continue

            if _TOTAL_RE.search(txt_asc):
                val = _extract_summary_amount(txt_asc)
                if val is not None:
                    total = val
                    field_confidences["total"] = round(min(0.98, 0.95 * l_conf + 0.02), 4)
                continue

            # 6. Line items (only on non-metadata lines)
            if not _METADATA_LINE_RE.match(txt_asc):
                clean_item_line = re.sub(r"^\d+\s*[.)]\s*", "", txt_asc).strip()
                m_it = _ITEM_QTY_PRICE_AMT_RE.match(clean_item_line)
                if m_it:
                    qty = float(m_it.group("qty"))
                    unit = _parse_money(m_it.group("unit")) or 0.0
                    amt = _parse_money(m_it.group("amt")) or 0.0
                    desc = m_it.group("desc").strip(" -:\t")
                    if desc:
                        line_items.append({"description": desc, "qty": qty, "unit_price": unit, "amount": amt})
                        continue
                m_it2 = _ITEM_QTY_PRICE_ONLY_RE.match(clean_item_line)
                if m_it2:
                    qty = float(m_it2.group("qty"))
                    unit = _parse_money(m_it2.group("unit")) or 0.0
                    amt = round(qty * unit, 4)
                    desc = m_it2.group("desc").strip(" -:\t")
                    if desc:
                        line_items.append({"description": desc, "qty": qty, "unit_price": unit, "amount": amt})
                        continue
                m_cols = _ITEM_COLS_3NUM_RE.match(clean_item_line)
                if m_cols:
                    qty = float(m_cols.group("qty"))
                    unit = _parse_money(m_cols.group("unit")) or 0.0
                    amt = _parse_money(m_cols.group("amt")) or 0.0
                    desc = m_cols.group("desc").strip(" -:\t")
                    if desc and abs(qty * unit - amt) <= max(0.05, 0.05 * max(amt, 1.0)):
                        line_items.append({"description": desc, "qty": qty, "unit_price": unit, "amount": amt})
                        continue
                m_single = _ITEM_SINGLE_AMT_RE.match(clean_item_line)
                if m_single and not detect_pii(ln["text"]):
                    amt = _parse_money(m_single.group("amt"))
                    desc = m_single.group("desc").strip(" -:\t")
                    if desc and amt is not None:
                        line_items.append({"description": desc, "qty": 1.0, "unit_price": amt, "amount": amt})

        # Fallback from Guard PII spans
        for sp in pii_spans:
            sp_type = sp["type"]
            sp_conf = float(sp["confidence"])
            if sp_type == "BD_NID" and nid_number is None:
                digits = "".join(ch for ch in normalize_bengali_digits(sp["text"]) if ch.isdigit())
                if len(digits) in (10, 13, 17):
                    nid_number = digits
                    field_confidences["nid_number"] = sp_conf
            elif sp_type in ("BD_PHONE", "IN_PHONE") and phone is None:
                cand_phone = _normalize_phone_digits(sp["text"])
                cand_digits = "".join(ch for ch in cand_phone if ch.isdigit())
                if len(cand_digits) >= 10:
                    phone = cand_phone
                    field_confidences["phone"] = sp_conf
            elif sp_type in ("MOBILE_WALLET", "BANK_ACCOUNT_IBAN") and wallet_or_account is None:
                wallet_or_account = _normalize_phone_digits(sp["text"]) if sp_type == "MOBILE_WALLET" else normalize_bengali_digits(sp["text"]).replace(" ", "")
                field_confidences["wallet_or_account"] = sp_conf
            elif sp_type == "DATE" and dob is None:
                # Only treat unlabeled DATE as dob when NID/KYC context is present
                low_all = joined_ascii.lower()
                if any(k in low_all for k in ("nid", "জাতীয় পরিচয়", "এনআইডি", "kyc", "birth", "জন্ম")):
                    parsed = _normalize_dob(sp["text"])
                    if parsed is not None:
                        dob = parsed
                        field_confidences["dob"] = round(sp_conf * 0.85, 4)

        # Currency detection
        currency = _detect_currency(joined_nfc)
        if currency is None and (line_items or subtotal is not None or total is not None):
            currency = "INR" if any(sp["type"] == "IN_PHONE" for sp in pii_spans) else "BDT"

        # Totals reconciliation check
        totals_reconciled: bool | None = None
        items_sum = round(sum(float(it["amount"]) for it in line_items), 4) if line_items else None
        if line_items:
            field_confidences["line_items"] = round(
                sum(ln["conf"] for ln in norm_lines) / float(max(len(norm_lines), 1)), 4
            )
        reconciliation_details: dict[str, Any] = {}
        if (line_items and (subtotal is not None or total is not None)) or (subtotal is not None and total is not None):
            ref = max(abs(total or 0.0), abs(subtotal or 0.0), abs(items_sum or 0.0), 1.0)
            tol = max(0.05, 0.005 * ref)
            sub_ok = True
            if items_sum is not None and subtotal is not None:
                sub_ok = abs(items_sum - subtotal) <= tol
            base_val = subtotal if subtotal is not None else items_sum
            tot_ok = True
            expected_total: float | None = None
            if base_val is not None and total is not None:
                expected_total = round(base_val + (vat or 0.0) - (discount or 0.0), 4)
                tot_ok = abs(expected_total - total) <= tol
            totals_reconciled = bool(sub_ok and tot_ok)
            reconciliation_details = {
                "items_sum": items_sum,
                "subtotal": subtotal,
                "vat": vat,
                "discount": discount,
                "expected_total": expected_total,
                "observed_total": total,
                "tolerance": round(tol, 4),
                "reconciled": totals_reconciled,
            }
            if "total" in field_confidences:
                if totals_reconciled:
                    field_confidences["total"] = round(min(0.995, field_confidences["total"] + 0.03), 4)
                else:
                    field_confidences["total"] = round(max(0.30, field_confidences["total"] - 0.35), 4)

        # Document type classification
        doc_type = self._classify_doc_type(
            joined_nfc,
            joined_ascii,
            nid_number=nid_number,
            invoice_id=invoice_id,
            line_items=line_items,
            subtotal=subtotal,
            vat=vat,
            total=total,
            wallet_or_account=wallet_or_account,
        )
        field_confidences["doc_type"] = 0.95 if doc_type != "unknown" else 0.50

        return {
            "doc_type": doc_type,
            "nid_number": nid_number,
            "name": name,
            "dob": dob,
            "phone": phone,
            "wallet_or_account": wallet_or_account,
            "invoice_id": invoice_id,
            "line_items": line_items,
            "subtotal": subtotal,
            "vat": vat,
            "total": total,
            "currency": currency,
            "totals_reconciled": totals_reconciled,
            "reconciliation_details": reconciliation_details,
            "field_confidences": field_confidences,
            "pii_spans": pii_spans,
            "redacted_text": redacted_text,
            "safety": {
                "safe": guard_scan["safe"],
                "safety_label": guard_scan["safety_label"],
                "is_prompt_injection": guard_scan["is_prompt_injection"],
                "injection_matches": guard_scan["injection_matches"],
                "intent": guard_scan["intent"],
            },
            "raw_text": joined_nfc,
            "normalized_text": joined_ascii,
            "lines": [
                {
                    "text": ln["text"],
                    "conf": ln["conf"],
                    "box": ln["box"],
                    "sense_repaired": ln["sense_repaired"],
                }
                for ln in norm_lines
            ],
        }

    @staticmethod
    def _classify_doc_type(
        joined_nfc: str,
        joined_ascii: str,
        *,
        nid_number: str | None,
        invoice_id: str | None,
        line_items: list[dict[str, Any]],
        subtotal: float | None,
        vat: float | None,
        total: float | None,
        wallet_or_account: str | None,
    ) -> str:
        low = joined_ascii.lower()
        scores = {
            "nid": 0.0,
            "invoice": 0.0,
            "receipt": 0.0,
            "kyc_form": 0.0,
        }
        if any(k in joined_nfc for k in ("গণপ্রজাতন্ত্রী বাংলাদেশ", "জাতীয় পরিচয়", "পরিচয় পত্র", "এনআইডি", "ভোটার আইডি")):
            scores["nid"] += 4.0
        if any(k in low for k in ("national id", "smart card", "nid no", "nid:", "voter id")):
            scores["nid"] += 3.5
        if nid_number is not None:
            scores["nid"] += 2.5

        if any(k in joined_nfc for k in ("ইনভয়েস", "চালান", "বিল নং", "মূসক", "ভ্যাট", "সর্বমোট")):
            scores["invoice"] += 3.5
        if any(k in low for k in ("invoice", "tax invoice", "subtotal", "unit price", "bill no")):
            scores["invoice"] += 3.5
        if len(line_items) >= 1:
            scores["invoice"] += 2.5
        if subtotal is not None or vat is not None:
            scores["invoice"] += 1.5

        if any(k in joined_nfc for k in ("রসিদ", "মানি রিসিট", "ক্যাশ মেমো", "লেনদেন")):
            scores["receipt"] += 3.5
        if any(k in low for k in ("receipt", "money receipt", "cash memo", "trxid", "transaction id", "paid")):
            scores["receipt"] += 3.0
        if wallet_or_account is not None and total is not None and not line_items:
            scores["receipt"] += 2.0
        if invoice_id is not None and total is not None and not line_items and scores["invoice"] < 3.0:
            scores["receipt"] += 1.5

        if any(k in joined_nfc for k in ("কেওয়াইসি", "গ্রাহক তথ্য", "আবেদন ফরম", "নমিনি", "বর্তমান ঠিকানা")):
            scores["kyc_form"] += 4.0
        if any(k in low for k in ("kyc", "application form", "customer information", "account opening", "aadhaar", "pan card", "nominee")):
            scores["kyc_form"] += 4.0

        best_type, best_score = max(scores.items(), key=lambda kv: kv[1])
        return best_type if best_score >= 2.0 else "unknown"

    def extract(
        self,
        source: Any,
        *,
        redact: bool = False,
        mask_format: str = "[REDACTED:{type}]",
        force_sense: bool = False,
    ) -> dict[str, Any]:
        """Unified entrypoint accepting raw OCR lines, multi-line text, image path, bytes, or PIL Image."""
        if isinstance(source, (bytes, bytearray)):
            return self.extract_from_image(
                source, redact=redact, mask_format=mask_format, force_sense=force_sense
            )
        if isinstance(source, Path):
            return self.extract_from_image(
                source, redact=redact, mask_format=mask_format, force_sense=force_sense
            )
        if isinstance(source, str):
            p = Path(source)
            if "\n" not in source and p.suffix.lower() in _IMAGE_EXTS and p.is_file():
                return self.extract_from_image(
                    p, redact=redact, mask_format=mask_format, force_sense=force_sense
                )
            return self.extract_from_lines(
                source.splitlines(), redact=redact, mask_format=mask_format
            )
        if hasattr(source, "size") and hasattr(source, "convert"):
            return self.extract_from_image(
                source, redact=redact, mask_format=mask_format, force_sense=force_sense
            )
        if isinstance(source, Sequence):
            return self.extract_from_lines(
                source, redact=redact, mask_format=mask_format
            )
        raise TypeError(f"Unsupported document source type: {type(source).__name__}")


__all__ = ["ShobdoDocumentIntelligence", "normalize_bengali_digits", "redact_text"]
