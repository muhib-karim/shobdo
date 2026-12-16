"""Shobdo Document Intelligence: commercial BD/IN KYC, NID, Invoice, Receipt, and Form JSON extractor."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import re, unicodedata
from typing import Any

from shobdo_guard.pii import detect_pii, normalize_bengali_digits, redact_text
from shobdo_guard.runtime import GuardONNX
from shobdo_read.postprocess import should_route_to_sense_fix

_NUKTA_COMPOSE: tuple[tuple[str, str], ...] = (("\u09a1\u09bc", "\u09dc"), ("\u09a2\u09bc", "\u09dd"), ("\u09af\u09bc", "\u09df"))
_IMAGE_EXTS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"})
_MONTH_MAP: dict[str, int] = {
    **{k: 1 for k in ("jan", "january", "জানুয়ারি", "জানুয়ারি")}, **{k: 2 for k in ("feb", "february", "ফেব্রুয়ারি", "ফেব্রুয়ারি")},
    **{k: 3 for k in ("mar", "march", "মার্চ")}, **{k: 4 for k in ("apr", "april", "এপ্রিল")},
    "may": 5, "মে": 5, "jun": 6, "june": 6, "জুন": 6, "jul": 7, "july": 7, "জুলাই": 7, "aug": 8, "august": 8, "আগস্ট": 8,
    "sep": 9, "sept": 9, "september": 9, "সেপ্টেম্বর": 9, "oct": 10, "october": 10, "অক্টোবর": 10,
    "nov": 11, "november": 11, "নভেম্বর": 11, "dec": 12, "december": 12, "ডিসেম্বর": 12,
}
_NID_LINE_RE = re.compile(r"(?:smart\s*(?:nid|id)|national\s*id(?:\s*(?:no|num|number|card))?|voter\s*id|n\.i\.d\.?(?:\s*(?:no|number))?|nid(?:\s*(?:no|num|number|id))?|জাতীয়\s*পরিচয়\s*(?:পত্র)?(?:\s*(?:নং|নম্বর))?|এনআইডি(?:\s*(?:নং|নম্বর))?|আইডি(?:\s*(?:নং|নম্বর))?)\s*[:：#=-]?\s*([0-9][0-9\s-]{8,22}[0-9])", re.I)
_NAME_LINE_RE = re.compile(r"^(?:(?!(?:father|mother|spouse|husband|wife|nominee|merchant|company|shop|পিতার|মাতার|স্বামীর|স্ত্রীর|নমিনির|প্রতিষ্ঠানের|দোকানের)).)*?\b(?:full\s*name|applicant\s*name|customer\s*name|holder\s*name|cardholder\s*name|name)\s*[:：-]\s*(.+)$", re.I)
_BN_NAME_LINE_RE = re.compile(r"^(?:(?!(?:পিতার|মাতার|স্বামীর|স্ত্রীর|নমিনির|প্রতিষ্ঠানের|দোকানের)).)*?(?:গ্রাহকের\s*নাম|আবেদনকারীর\s*নাম|পুরো\s*নাম|নাম)\s*[:：-]\s*(.+)$")
_NAME_LABEL_ONLY_RE = re.compile(r"^(?:নাম|গ্রাহকের\s*নাম|আবেদনকারীর\s*নাম|name|full\s*name)\s*[:：-]?\s*$", re.I)
_NAME_TRAILING_SPLIT_RE = re.compile(r"\s+(?:father|mother|dob|date\s+of\s+birth|nid|phone|mobile|পিতা|মাতা|জন্ম|এনআইডি|ফোন)\b", re.I)
_DOB_LINE_RE = re.compile(r"(?:date\s*of\s*birth|d\.o\.b\.?|dob|birth\s*date|জন্ম\s*তারিখ|জন্মতারিখ)\s*[:：-]?\s*(.+)$", re.I)
_INVOICE_ID_RE = re.compile(r"\b(?:invoice|inv|bill|memo|receipt|voucher|challan|trx|transaction)(?:\s*(?:no\.?|num|number|id|#))?\s*(?:[:：=#]|\s+-\s+)\s*([A-Za-z0-9][A-Za-z0-9/_-]{2,32})", re.I)
_BN_INVOICE_ID_RE = re.compile(r"(?:ইনভয়েস|চালান|বিল|রসিদ|ভাউচার|লেনদেন)\s*(?:নং|নম্বর|আইডি)?\s*(?:[:：=#]|\s+-\s+)\s*([A-Za-z0-9][A-Za-z0-9/_-]{2,32})")
_TRX_ID_RE = re.compile(r"(?:trx\s*id|tx\s*id|txn\s*id|ট্রানজেকশন\s*আইডি)\s*[:：#=-]?\s*([A-Za-z0-9]{5,24})", re.I)
_SUBTOTAL_RE = re.compile(r"(?:sub[\s-]*total|net\s*(?:amount|total)|উপমোট|সাবটোটাল|মোট\s*মূল্য|মোট\s*\(ভ্যাট\s*ছাড়া\))", re.I)
_VAT_RE = re.compile(r"(?:vat|tax|gst|মূসক|ভ্যাট|কর)(?:\s*\([^)]*\))?", re.I)
_DISCOUNT_RE = re.compile(r"(?:discount|ছাড়|ছাড়|ডিসকাউন্ট)", re.I)
_TOTAL_RE = re.compile(r"(?:grand\s*total|total\s*payable|total\s*amount|net\s*payable|amount\s*paid|সর্বমোট(?:\s*টাকা)?|মোট\s*প্রদেয়|মোট\s*প্রদেয়|মোট\s*বিল|^\s*total(?=$|[\s:：=.,/-])|^\s*মোট(?:\s*টাকা)?(?=$|[\s:：=.,/-]))", re.I)
_METADATA_LINE_RE = re.compile(r"^(?:date|তারিখ|invoice|inv|bill|receipt|challan|trx|ইনভয়েস|চালান|বিল\s*নং|রসিদ|name|নাম|পিতা|মাতা|father|mother|dob|birth|জন্ম|nid|এনআইডি|phone|mobile|ফোন|মোবাইল|email|ইমেইল|address|ঠিকানা|bkash|nagad|rocket|বিকাশ|নগদ|রকেট|account|একাউন্ট|অ্যাকাউন্ট|customer|গ্রাহক|seller|বিক্রেতা|qty|item|description|বিবরণ|পরিমাণ|দর|টাকা)(?=$|[\s:：=.,/-])", re.I)
_ITEM_QTY_PRICE_AMT_RE = re.compile(r"^(?P<desc>.+?)\s+(?P<qty>\d+(?:\.\d+)?)\s*(?:[A-Za-z\u0980-\u09ff.]{1,10}\s+)?[xX×*@]\s*(?P<unit>\d[\d,]*(?:\.\d+)?)\s*(?:=|টাকা|tk|bdt|inr|usd|৳|₹|\$)?\s*(?P<amt>\d[\d,]*(?:\.\d+)?)\s*(?:টাকা|taka|tk\.?|bdt|inr|usd|rs\.?|৳|₹|\$|/-)?$", re.I)
_ITEM_QTY_PRICE_ONLY_RE = re.compile(r"^(?P<desc>.+?)\s+(?P<qty>\d+(?:\.\d+)?)\s*(?:[A-Za-z\u0980-\u09ff.]{1,10}\s+)?[xX×*@]\s*(?P<unit>\d[\d,]*(?:\.\d+)?)\s*(?:টাকা|taka|tk\.?|bdt|inr|usd|rs\.?|৳|₹|\$|/-)?$", re.I)
_ITEM_COLS_3NUM_RE = re.compile(r"^(?P<desc>.+?)\s{1,}(?P<qty>\d+(?:\.\d+)?)\s{1,}(?P<unit>\d[\d,]*(?:\.\d+)?)\s{1,}(?P<amt>\d[\d,]*(?:\.\d+)?)\s*(?:টাকা|taka|tk\.?|bdt|inr|usd|rs\.?|৳|₹|\$|/-)?$", re.I)
_ITEM_SINGLE_AMT_RE = re.compile(r"^(?P<desc>.+?)(?:\s*[:=-]\s*|\s{2,})(?:৳|₹|\$|BDT|TK|INR|USD|Rs\.?)?\s*(?P<amt>\d[\d,]*(?:\.\d+)?)\s*(?:টাকা|taka|tk\.?|bdt|inr|usd|rs\.?|৳|₹|\$|/-)$", re.I)

def _normalize_bn_nfc(text: str) -> str:
    s = unicodedata.normalize("NFC", str(text or ""))
    if "\u09bc" in s:
        for src, dst in _NUKTA_COMPOSE: s = s.replace(src, dst)
    return " ".join(s.split())

def _parse_money(raw: str) -> float | None:
    if not (m := re.search(r"[-+]?\d+(?:\.\d+)?", re.sub(r"/-$", "", normalize_bengali_digits(raw).replace(",", "").strip()))): return None
    try: return round(float(m.group(0)), 4)
    except ValueError: return None

def _extract_summary_amount(line_ascii: str) -> float | None:
    no_pct = re.sub(r"\(?\s*\d+(?:\.\d+)?\s*%\s*\)?", " ", line_ascii)
    if (":" in no_pct or "=" in no_pct) and (val := _parse_money(re.split(r"[:=]", no_pct)[-1])) is not None: return val
    return _parse_money(matches[-1]) if (matches := re.findall(r"\d[\d,]*(?:\.\d+)?", no_pct)) else None

def _normalize_dob(raw: str) -> str | None:
    s = normalize_bengali_digits(_normalize_bn_nfc(raw))
    if m := re.search(r"\b((?:19|20)\d{2})[-/.](0?[1-9]|1[0-2])[-/.](0?[1-9]|[12]\d|3[01])\b", s):
        return f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
    if m := re.search(r"\b(0?[1-9]|[12]\d|3[01])[-/.](0?[1-9]|1[0-2])[-/.]((?:19|20)\d{2})\b", s):
        return f"{int(m.group(3)):04d}-{int(m.group(2)):02d}-{int(m.group(1)):02d}"
    tokens = re.findall(r"[A-Za-z\u0980-\u09ff]+|\d+", s)
    for idx, tok in enumerate(tokens):
        if (mo := _MONTH_MAP.get(tok.lower())) is None: continue
        for d_off, y_off in ((-1, 1), (1, 2)):
            if 0 <= idx + d_off and idx + y_off < len(tokens):
                d_tok, y_tok = re.sub(r"(?:st|nd|rd|th|ই|শে|রা|ঠা|লা)$", "", tokens[idx + d_off], flags=re.I), tokens[idx + y_off]
                if d_tok.isdigit() and y_tok.isdigit() and 1 <= int(d_tok) <= 31 and 1900 <= int(y_tok) <= 2099:
                    return f"{int(y_tok):04d}-{mo:02d}-{int(d_tok):02d}"
    return None

def _normalize_phone_digits(raw: str) -> str:
    s = normalize_bengali_digits(raw).strip()
    return f"{'+' if s.startswith('+') else ''}{''.join(ch for ch in s if ch.isdigit())}"

def _detect_currency(text_nfc: str) -> str | None:
    low = text_nfc.lower()
    if "৳" in text_nfc or "টাকা" in text_nfc or "bdt" in low or re.search(r"\btk\.?\b|\btaka\b", low): return "BDT"
    if "₹" in text_nfc or "inr" in low or re.search(r"\brs\.?\b|rupees", low): return "INR"
    return "USD" if ("$" in text_nfc or "usd" in low) else None

def _is_probable_label_line(line_ascii: str) -> bool:
    low = line_ascii.lower().strip()
    return bool(_NAME_LINE_RE.match(line_ascii) or _BN_NAME_LINE_RE.match(line_ascii) or _DOB_LINE_RE.match(line_ascii)
                or _NID_LINE_RE.search(line_ascii) or _INVOICE_ID_RE.search(line_ascii) or _BN_INVOICE_ID_RE.search(line_ascii)
                or any(k in low for k in ("father", "mother", "address", "পিতা", "মাতা", "ঠিকানা")))

class ShobdoDocumentIntelligence:
    """Structured commercial BD/IN Document Intelligence via Read + Sense + Guard."""
    def __init__(self, read: Any = None, sense: Any = None, guard: GuardONNX | None = None, *, models_dir: str | Path = "web/models", threads: int = 1, conf_threshold: float = 0.92, auto_load: bool = False) -> None:
        self.models_dir, self.threads, self.conf_threshold = Path(models_dir), max(1, int(threads)), float(conf_threshold)
        self.read, self.sense = read, sense
        self.guard = guard if guard is not None else GuardONNX(models_dir=self.models_dir, threads=self.threads)
        if auto_load: self._ensure_ocr_engines(load_sense=True)

    def _ensure_ocr_engines(self, *, load_sense: bool = False) -> None:
        if self.read is None:
            from shobdo.read import ReadONNX
            self.read = ReadONNX(models_dir=self.models_dir, threads=self.threads, conf_threshold=self.conf_threshold)
        if load_sense and self.sense is None and (self.models_dir / "shobdo-sense-meta.json").is_file():
            from shobdo import SenseONNX
            self.sense = SenseONNX(models_dir=self.models_dir, threads=self.threads)

    def _repair_line_with_sense(self, text: str, conf: float) -> tuple[str, bool]:
        if self.sense is None or not text or not should_route_to_sense_fix(text, conf, threshold=self.conf_threshold): return text, False
        if callable(run_fn := getattr(self.sense, "run", None)) and (rep := str(run_fn(text, mode="<fix>"))).strip(): return rep, rep != text
        return text, False

    def extract_from_image(self, image_or_bytes: Any, *, redact: bool = False, mask_format: str = "[REDACTED:{type}]", force_sense: bool = False) -> dict[str, Any]:
        self._ensure_ocr_engines(load_sense=True)
        if not callable(read_fn := getattr(self.read, "read_image", None)): raise RuntimeError("Configured read engine does not implement read_image()")
        raw_lines = read_fn(image_or_bytes)
        if force_sense and self.sense is not None:
            low_c = max(0.0, self.conf_threshold - 0.05)
            raw_lines = [{**item, "conf": min(float(item.get("conf", 1.0)), low_c)} if isinstance(item, dict) else {"text": str(item), "conf": low_c} for item in raw_lines]
        return self.extract_from_lines(raw_lines, redact=redact, mask_format=mask_format)

    def extract_from_lines(self, ocr_lines: Sequence[str | dict[str, Any]], *, redact: bool = False, mask_format: str = "[REDACTED:{type}]") -> dict[str, Any]:
        norm_lines: list[dict[str, Any]] = []
        for idx, entry in enumerate(ocr_lines):
            raw_txt = str(entry.get("text", "") or "") if isinstance(entry, dict) else str(entry or "")
            conf = float(entry.get("conf", 0.95) if (isinstance(entry, dict) and entry.get("conf") is not None) else 0.95)
            box, rep_flag = (entry.get("box"), bool(entry.get("sense_repaired", False))) if isinstance(entry, dict) else (None, False)
            if not (nfc_txt := _normalize_bn_nfc(raw_txt)): continue
            if not rep_flag:
                rep_txt, did_fix = self._repair_line_with_sense(nfc_txt, conf)
                if did_fix: nfc_txt, rep_flag = _normalize_bn_nfc(rep_txt), True
            norm_lines.append({"index": idx, "text": nfc_txt, "ascii_text": normalize_bengali_digits(nfc_txt), "conf": round(max(0.0, min(1.0, conf)), 4), "box": box, "sense_repaired": rep_flag})
        joined_nfc, joined_ascii = "\n".join(ln["text"] for ln in norm_lines), "\n".join(ln["ascii_text"] for ln in norm_lines)
        guard_scan = self.guard.scan(joined_nfc); pii_spans = guard_scan["pii_spans"]
        redacted_text = self.guard.redact(joined_nfc, mask_format=mask_format, include_scan=False)["redacted_text"] if redact else None
        fc: dict[str, float] = {}; vals: dict[str, Any] = {k: None for k in ("nid_number", "name", "dob", "phone", "wallet_or_account", "invoice_id", "subtotal", "vat", "discount", "total")}
        line_items: list[dict[str, Any]] = []; n_lines = len(norm_lines)
        for i, ln in enumerate(norm_lines):
            tnfc, tasc, lc = ln["text"], ln["ascii_text"], ln["conf"]
            if vals["nid_number"] is None:
                if (m := _NID_LINE_RE.search(tasc)) and len(ds := "".join(c for c in m.group(1) if c.isdigit())) in (10, 13, 17) and not (len(ds) == 13 and ds.startswith("8801")):
                    vals["nid_number"], fc["nid_number"] = ds, round(min(0.99, 0.96 * lc + 0.03), 4)
                elif re.search(r"(?:nid|জাতীয়\s*পরিচয়|এনআইডি)", tasc, re.I) and i + 1 < n_lines and len(nd := "".join(c for c in norm_lines[i + 1]["ascii_text"] if c.isdigit())) in (10, 13, 17):
                    vals["nid_number"], fc["nid_number"] = nd, round(min(0.96, 0.92 * norm_lines[i + 1]["conf"]), 4)
            if vals["name"] is None:
                if (m := _NAME_LINE_RE.match(tnfc) or _BN_NAME_LINE_RE.match(tnfc)) and (cand := _NAME_TRAILING_SPLIT_RE.split(m.group(1).strip())[0].strip(" :-\t")) and not any(c.isdigit() for c in cand):
                    vals["name"], fc["name"] = cand, round(min(0.97, 0.94 * lc + 0.02), 4)
                elif _NAME_LABEL_ONLY_RE.match(tnfc) and i + 1 < n_lines and not _is_probable_label_line(norm_lines[i + 1]["ascii_text"]):
                    vals["name"], fc["name"] = norm_lines[i + 1]["text"].strip(" :-\t"), round(min(0.93, 0.90 * norm_lines[i + 1]["conf"]), 4)
            if vals["dob"] is None:
                if (m := _DOB_LINE_RE.match(tasc)) and (pd := _normalize_dob(m.group(1))) is not None: vals["dob"], fc["dob"] = pd, round(min(0.97, 0.94 * lc + 0.02), 4)
                elif re.search(r"(?:date\s*of\s*birth|dob|জন্ম\s*তারিখ)", tasc, re.I) and i + 1 < n_lines and (pd := _normalize_dob(norm_lines[i + 1]["ascii_text"])) is not None:
                    vals["dob"], fc["dob"] = pd, round(min(0.94, 0.90 * norm_lines[i + 1]["conf"]), 4)
            if vals["invoice_id"] is None and (m := _INVOICE_ID_RE.search(tasc) or _BN_INVOICE_ID_RE.search(tasc) or _TRX_ID_RE.search(tasc)):
                vals["invoice_id"], fc["invoice_id"] = m.group(1).strip(" .,:;"), round(min(0.97, 0.94 * lc + 0.02), 4)
            for fname, pat, guard_tot, c_hi, c_coef in (("subtotal", _SUBTOTAL_RE, False, 0.97, 0.94), ("vat", _VAT_RE, True, 0.96, 0.93), ("discount", _DISCOUNT_RE, False, 0.95, 0.92), ("total", _TOTAL_RE, False, 0.98, 0.95)):
                if pat.search(tasc) and (not guard_tot or not _TOTAL_RE.search(tasc)):
                    if (v := _extract_summary_amount(tasc)) is not None: vals[fname], fc[fname] = v, round(min(c_hi, c_coef * lc + 0.02), 4)
                    break
            else:
                if not _METADATA_LINE_RE.match(tasc):
                    cl = re.sub(r"^\d+\s*[.)]\s*", "", tasc).strip()
                    if (m := _ITEM_QTY_PRICE_AMT_RE.match(cl)) and (desc := m.group("desc").strip(" -:\t")):
                        line_items.append({"description": desc, "qty": float(m.group("qty")), "unit_price": _parse_money(m.group("unit")) or 0.0, "amount": _parse_money(m.group("amt")) or 0.0})
                    elif (m := _ITEM_QTY_PRICE_ONLY_RE.match(cl)) and (desc := m.group("desc").strip(" -:\t")):
                        qty, unit = float(m.group("qty")), _parse_money(m.group("unit")) or 0.0
                        line_items.append({"description": desc, "qty": qty, "unit_price": unit, "amount": round(qty * unit, 4)})
                    elif (m := _ITEM_COLS_3NUM_RE.match(cl)):
                        qty, unit, amt, desc = float(m.group("qty")), _parse_money(m.group("unit")) or 0.0, _parse_money(m.group("amt")) or 0.0, m.group("desc").strip(" -:\t")
                        if desc and abs(qty * unit - amt) <= max(0.05, 0.05 * max(amt, 1.0)): line_items.append({"description": desc, "qty": qty, "unit_price": unit, "amount": amt})
                    elif (m := _ITEM_SINGLE_AMT_RE.match(cl)) and not detect_pii(tnfc) and (amt := _parse_money(m.group("amt"))) is not None and (desc := m.group("desc").strip(" -:\t")):
                        line_items.append({"description": desc, "qty": 1.0, "unit_price": amt, "amount": amt})

        for sp in pii_spans:
            st, sc = sp["type"], float(sp["confidence"])
            if st == "BD_NID" and vals["nid_number"] is None:
                ds = "".join(c for c in normalize_bengali_digits(sp["text"]) if c.isdigit())
                if len(ds) in (10, 13, 17): vals["nid_number"], fc["nid_number"] = ds, sc
            elif st in ("BD_PHONE", "IN_PHONE") and vals["phone"] is None:
                cp = _normalize_phone_digits(sp["text"])
                if sum(c.isdigit() for c in cp) >= 10: vals["phone"], fc["phone"] = cp, sc
            elif st in ("MOBILE_WALLET", "BANK_ACCOUNT_IBAN") and vals["wallet_or_account"] is None:
                vals["wallet_or_account"], fc["wallet_or_account"] = (_normalize_phone_digits(sp["text"]) if st == "MOBILE_WALLET" else normalize_bengali_digits(sp["text"]).replace(" ", "")), sc
            elif st == "DATE" and vals["dob"] is None and any(k in joined_ascii.lower() for k in ("nid", "জাতীয় পরিচয়", "এনআইডি", "kyc", "birth", "জন্ম")) and (pd := _normalize_dob(sp["text"])) is not None:
                vals["dob"], fc["dob"] = pd, round(sc * 0.85, 4)

        subtotal, vat, discount, total = vals["subtotal"], vals["vat"], vals["discount"], vals["total"]
        currency = _detect_currency(joined_nfc) or (("INR" if any(sp["type"] == "IN_PHONE" for sp in pii_spans) else "BDT") if (line_items or subtotal is not None or total is not None) else None)
        totals_reconciled, rec_det, items_sum = None, {}, (round(sum(float(it["amount"]) for it in line_items), 4) if line_items else None)
        if line_items: fc["line_items"] = round(sum(ln["conf"] for ln in norm_lines) / float(max(len(norm_lines), 1)), 4)
        if (line_items and (subtotal is not None or total is not None)) or (subtotal is not None and total is not None):
            tol = max(0.05, 0.005 * max(abs(total or 0.0), abs(subtotal or 0.0), abs(items_sum or 0.0), 1.0))
            base_v = subtotal if subtotal is not None else items_sum
            exp_tot = round(base_v + (vat or 0.0) - (discount or 0.0), 4) if (base_v is not None and total is not None) else None
            totals_reconciled = bool((True if (items_sum is None or subtotal is None) else abs(items_sum - subtotal) <= tol) and (True if exp_tot is None else abs(exp_tot - total) <= tol))
            rec_det = {"items_sum": items_sum, "subtotal": subtotal, "vat": vat, "discount": discount, "expected_total": exp_tot, "observed_total": total, "tolerance": round(tol, 4), "reconciled": totals_reconciled}
            if "total" in fc: fc["total"] = round(min(0.995, fc["total"] + 0.03), 4) if totals_reconciled else round(max(0.30, fc["total"] - 0.35), 4)
        doc_type = self._classify_doc_type(joined_nfc, joined_ascii, nid_number=vals["nid_number"], invoice_id=vals["invoice_id"], line_items=line_items, subtotal=subtotal, vat=vat, total=total, wallet_or_account=vals["wallet_or_account"])
        fc["doc_type"] = 0.95 if doc_type != "unknown" else 0.50
        return {
            "doc_type": doc_type, **vals, "line_items": line_items, "currency": currency,
            "totals_reconciled": totals_reconciled, "reconciliation_details": rec_det, "field_confidences": fc,
            "pii_spans": pii_spans, "redacted_text": redacted_text,
            "safety": {k: guard_scan[k] for k in ("safe", "safety_label", "is_prompt_injection", "injection_matches", "intent")},
            "raw_text": joined_nfc, "normalized_text": joined_ascii,
            "lines": [{k: ln[k] for k in ("text", "conf", "box", "sense_repaired")} for ln in norm_lines],
        }

    @staticmethod
    def _classify_doc_type(joined_nfc: str, joined_ascii: str, *, nid_number: str | None, invoice_id: str | None, line_items: list[dict[str, Any]], subtotal: float | None, vat: float | None, total: float | None, wallet_or_account: str | None) -> str:
        low = joined_ascii.lower()
        scores = {
            "nid": 4.0 * any(k in joined_nfc for k in ("গণপ্রজাতন্ত্রী বাংলাদেশ", "জাতীয় পরিচয়", "পরিচয় পত্র", "এনআইডি", "ভোটার আইডি")) + 3.5 * any(k in low for k in ("national id", "smart card", "nid no", "nid:", "voter id")) + 2.5 * (nid_number is not None),
            "invoice": 3.5 * any(k in joined_nfc for k in ("ইনভয়েস", "চালান", "বিল নং", "মূসক", "ভ্যাট", "সর্বমোট")) + 3.5 * any(k in low for k in ("invoice", "tax invoice", "subtotal", "unit price", "bill no")) + 2.5 * bool(line_items) + 1.5 * (subtotal is not None or vat is not None),
            "receipt": 3.5 * any(k in joined_nfc for k in ("রসিদ", "মানি রিসিট", "ক্যাশ মেমো", "লেনদেন")) + 3.0 * any(k in low for k in ("receipt", "money receipt", "cash memo", "trxid", "transaction id", "paid")) + 2.0 * (wallet_or_account is not None and total is not None and not line_items),
            "kyc_form": 4.0 * any(k in joined_nfc for k in ("কেওয়াইসি", "গ্রাহক তথ্য", "আবেদন ফরম", "নমিনি", "বর্তমান ঠিকানা")) + 4.0 * any(k in low for k in ("kyc", "application form", "customer information", "account opening", "aadhaar", "pan card", "nominee")),
        }
        if invoice_id is not None and total is not None and not line_items and scores["invoice"] < 3.0: scores["receipt"] += 1.5
        best_type, best_score = max(scores.items(), key=lambda kv: kv[1])
        return best_type if best_score >= 2.0 else "unknown"

    def extract(self, source: Any, *, redact: bool = False, mask_format: str = "[REDACTED:{type}]", force_sense: bool = False) -> dict[str, Any]:
        if isinstance(source, (bytes, bytearray, Path)) or (hasattr(source, "size") and hasattr(source, "convert")): return self.extract_from_image(source, redact=redact, mask_format=mask_format, force_sense=force_sense)
        if isinstance(source, str):
            p = Path(source)
            if "\n" not in source and p.suffix.lower() in _IMAGE_EXTS and p.is_file(): return self.extract_from_image(p, redact=redact, mask_format=mask_format, force_sense=force_sense)
            return self.extract_from_lines(source.splitlines(), redact=redact, mask_format=mask_format)
        if isinstance(source, Sequence): return self.extract_from_lines(source, redact=redact, mask_format=mask_format)
        raise TypeError(f"Unsupported document source type: {type(source).__name__}")

__all__ = ["ShobdoDocumentIntelligence", "normalize_bengali_digits", "redact_text"]
