"""Shobdo v3 Bangla Studio: Gradio 5 Hugging Face Space (Option A Voice OS + Option B Doc/Healthcare VLM).

Supports standalone execution on Hugging Face Spaces (GPU live inference or graceful CPU demo fallback)
as well as repository-linked execution with shobdo_v3. License: Apache-2.0.
"""

from __future__ import annotations

import csv
from difflib import SequenceMatcher
from functools import lru_cache
import html
from html.parser import HTMLParser
import io
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any
import unicodedata
import urllib.request

try:
    import gradio as gr
except ImportError:  # Allows pure-Python helper tests when Gradio is not installed locally
    gr = None  # type: ignore[assignment]

ASR_REPO = "muhib-karim/shobdo-v3-asr"
DOC_REPO = "muhib-karim/shobdo-v3-doc"
TTS_REPO = "muhib-karim/shobdo-v3-tts"
SPACE_URL = "https://huggingface.co/spaces/muhib-karim/shobdo-v3-studio"
ASR_BASE_MODEL = "openai/whisper-large-v3-turbo"
DOC_BASE_MODEL = "Qwen/Qwen3-VL-4B-Instruct"

_ASR_BENCH_SPLITS: tuple[tuple[str, str], ...] = (
    ("fleurs_bn_test", "FLEURS"),
    ("subakko_bd_test", "SUBAK"),
    ("subakko_noisy_5db", "5dB"),
    ("ben10_dialect_test", "Ben-10"),
    ("commonvoice_bn_test", "CV-bn"),
)

_MODEL_CACHE: dict[str, Any] = {}

# Exact 87-entry Bangladesh DGDA/MedEx pharmaceutical catalog (self-contained for standalone HF Spaces).
_BUNDLED_BD_MEDICINES: tuple[dict[str, str], ...] = (
    {"brand": "Napa", "generic": "Paracetamol", "strength": "500mg", "form": "Tab"},
    {"brand": "Napa Extra", "generic": "Paracetamol + Caffeine", "strength": "500mg+65mg", "form": "Tab"},
    {"brand": "Napa Extend", "generic": "Paracetamol SR", "strength": "665mg", "form": "Tab"},
    {"brand": "Napa Syrup", "generic": "Paracetamol", "strength": "120mg/5ml", "form": "Syrup"},
    {"brand": "Ace", "generic": "Paracetamol", "strength": "500mg", "form": "Tab"},
    {"brand": "Ace Plus", "generic": "Paracetamol + Caffeine", "strength": "500mg+65mg", "form": "Tab"},
    {"brand": "Renova", "generic": "Paracetamol", "strength": "500mg", "form": "Tab"},
    {"brand": "Tamen", "generic": "Paracetamol", "strength": "500mg", "form": "Tab"},
    {"brand": "Sergel", "generic": "Esomeprazole", "strength": "20mg", "form": "Cap"},
    {"brand": "Sergel", "generic": "Esomeprazole", "strength": "40mg", "form": "Cap"},
    {"brand": "Maxpro", "generic": "Esomeprazole", "strength": "20mg", "form": "Tab"},
    {"brand": "Maxpro", "generic": "Esomeprazole", "strength": "40mg", "form": "Tab"},
    {"brand": "Nexum", "generic": "Esomeprazole", "strength": "20mg", "form": "Cap"},
    {"brand": "Esoral", "generic": "Esomeprazole", "strength": "20mg", "form": "Cap"},
    {"brand": "Seclo", "generic": "Omeprazole", "strength": "20mg", "form": "Cap"},
    {"brand": "Losectil", "generic": "Omeprazole", "strength": "20mg", "form": "Cap"},
    {"brand": "Pantonix", "generic": "Pantoprazole", "strength": "20mg", "form": "Tab"},
    {"brand": "Pantonix", "generic": "Pantoprazole", "strength": "40mg", "form": "Tab"},
    {"brand": "Finix", "generic": "Rabeprazole", "strength": "20mg", "form": "Tab"},
    {"brand": "Xeldrin", "generic": "Dexlansoprazole", "strength": "30mg", "form": "Cap"},
    {"brand": "Entacyd Plus", "generic": "Al-OH + Mg-OH + Simethicone", "strength": "200ml", "form": "Susp"},
    {"brand": "Gavisol", "generic": "Sodium Alginate + Bicarbonate", "strength": "200ml", "form": "Susp"},
    {"brand": "Monas", "generic": "Montelukast", "strength": "10mg", "form": "Tab"},
    {"brand": "Montair", "generic": "Montelukast", "strength": "10mg", "form": "Tab"},
    {"brand": "M-Kast", "generic": "Montelukast", "strength": "10mg", "form": "Tab"},
    {"brand": "Fexo", "generic": "Fexofenadine", "strength": "120mg", "form": "Tab"},
    {"brand": "Fexo", "generic": "Fexofenadine", "strength": "180mg", "form": "Tab"},
    {"brand": "Alatrol", "generic": "Cetirizine", "strength": "10mg", "form": "Tab"},
    {"brand": "Histacin", "generic": "Chlorpheniramine", "strength": "4mg", "form": "Tab"},
    {"brand": "Deslor", "generic": "Desloratadine", "strength": "5mg", "form": "Tab"},
    {"brand": "Rupada", "generic": "Rupatadine", "strength": "10mg", "form": "Tab"},
    {"brand": "Deflux", "generic": "Domperidone", "strength": "10mg", "form": "Tab"},
    {"brand": "Omidon", "generic": "Domperidone", "strength": "10mg", "form": "Tab"},
    {"brand": "Motigut", "generic": "Domperidone", "strength": "10mg", "form": "Tab"},
    {"brand": "Azith", "generic": "Azithromycin", "strength": "500mg", "form": "Tab"},
    {"brand": "Zimax", "generic": "Azithromycin", "strength": "500mg", "form": "Tab"},
    {"brand": "Azithromycin", "generic": "Azithromycin", "strength": "500mg", "form": "Tab"},
    {"brand": "Fimoxyl", "generic": "Amoxicillin", "strength": "500mg", "form": "Cap"},
    {"brand": "Moxaclav", "generic": "Amoxicillin + Clavulanic Acid", "strength": "625mg", "form": "Tab"},
    {"brand": "Ciprocin", "generic": "Ciprofloxacin", "strength": "500mg", "form": "Tab"},
    {"brand": "Cef-3", "generic": "Cefixime", "strength": "200mg", "form": "Cap"},
    {"brand": "Zinnat", "generic": "Cefuroxime", "strength": "500mg", "form": "Tab"},
    {"brand": "Flagyl", "generic": "Metronidazole", "strength": "400mg", "form": "Tab"},
    {"brand": "Amodis", "generic": "Metronidazole", "strength": "400mg", "form": "Tab"},
    {"brand": "Bactrim DS", "generic": "Sulfamethoxazole + Trimethoprim", "strength": "800/160mg", "form": "Tab"},
    {"brand": "Amdocal", "generic": "Amlodipine", "strength": "5mg", "form": "Tab"},
    {"brand": "Bizoran", "generic": "Amlodipine + Olmesartan", "strength": "5/20mg", "form": "Tab"},
    {"brand": "Osartil", "generic": "Losartan Potassium", "strength": "50mg", "form": "Tab"},
    {"brand": "Losardil", "generic": "Losartan Potassium", "strength": "50mg", "form": "Tab"},
    {"brand": "Concor", "generic": "Bisoprolol", "strength": "2.5mg", "form": "Tab"},
    {"brand": "Comet", "generic": "Metformin", "strength": "500mg", "form": "Tab"},
    {"brand": "Comet XR", "generic": "Metformin XR", "strength": "500mg", "form": "Tab"},
    {"brand": "Linatab", "generic": "Linagliptin", "strength": "5mg", "form": "Tab"},
    {"brand": "Empa", "generic": "Empagliflozin", "strength": "10mg", "form": "Tab"},
    {"brand": "Atorva", "generic": "Atorvastatin", "strength": "10mg", "form": "Tab"},
    {"brand": "Ecosprin", "generic": "Aspirin", "strength": "75mg", "form": "Tab"},
    {"brand": "Clopid", "generic": "Clopidogrel", "strength": "75mg", "form": "Tab"},
    {"brand": "Tufnil", "generic": "Tolfenamic Acid", "strength": "200mg", "form": "Tab"},
    {"brand": "Tofen", "generic": "Ketotifen", "strength": "1mg", "form": "Tab"},
    {"brand": "Brodil", "generic": "Salbutamol", "strength": "4mg", "form": "Tab"},
    {"brand": "Doxiva", "generic": "Doxofylline", "strength": "200mg", "form": "Tab"},
    {"brand": "Adryl", "generic": "Diphenhydramine", "strength": "100ml", "form": "Syrup"},
    {"brand": "Tuska", "generic": "Guaifenesin + Dextromethorphan", "strength": "100ml", "form": "Syrup"},
    {"brand": "Orsaline-N", "generic": "ORS", "strength": "Sachet", "form": "Powder"},
    {"brand": "Ceevit", "generic": "Ascorbic Acid", "strength": "250mg", "form": "Tab"},
    {"brand": "Neuro-B", "generic": "Vitamin B1+B6+B12", "strength": "100+200+200", "form": "Tab"},
    {"brand": "Neobion", "generic": "Vitamin B1+B6+B12", "strength": "100+200+200", "form": "Tab"},
    {"brand": "Coralcal-D", "generic": "Calcium + Vitamin D3", "strength": "500mg+200IU", "form": "Tab"},
    {"brand": "Calbo-D", "generic": "Calcium + Vitamin D3", "strength": "500mg+200IU", "form": "Tab"},
    {"brand": "D-Rise", "generic": "Cholecalciferol", "strength": "20000IU", "form": "Cap"},
    {"brand": "Filwel Gold", "generic": "Multivitamin + Minerals", "strength": "Standard", "form": "Tab"},
    {"brand": "Bextram Gold", "generic": "Multivitamin + Minerals", "strength": "Standard", "form": "Tab"},
    {"brand": "Xinc", "generic": "Zinc Sulfate", "strength": "20mg", "form": "Tab"},
    {"brand": "Folic Acid", "generic": "Folic Acid", "strength": "5mg", "form": "Tab"},
    {"brand": "Rivotril", "generic": "Clonazepam", "strength": "0.5mg", "form": "Tab"},
    {"brand": "Bactrocin", "generic": "Mupirocin", "strength": "2%", "form": "Ointment"},
    {"brand": "Sermion", "generic": "Nicergoline", "strength": "10mg", "form": "Tab"},
    {"brand": "Uromax", "generic": "Tamsulosin", "strength": "0.4mg", "form": "Cap"},
    {"brand": "Algin", "generic": "Tiemonium Methylsulfate", "strength": "50mg", "form": "Tab"},
    {"brand": "Visceralgin", "generic": "Tiemonium Methylsulfate", "strength": "50mg", "form": "Tab"},
    {"brand": "Hysomide", "generic": "Hyoscine Butylbromide", "strength": "10mg", "form": "Tab"},
    {"brand": "Rolac", "generic": "Ketorolac", "strength": "10mg", "form": "Tab"},
    {"brand": "Naprosyn", "generic": "Naproxen", "strength": "500mg", "form": "Tab"},
    {"brand": "Acelon", "generic": "Aceclofenac", "strength": "100mg", "form": "Tab"},
    {"brand": "Flexi", "generic": "Aceclofenac", "strength": "100mg", "form": "Tab"},
    {"brand": "Clofenac", "generic": "Diclofenac Sodium", "strength": "50mg", "form": "Tab"},
    {"brand": "Maxbon", "generic": "Calcium + Vitamin D3", "strength": "500mg+200IU", "form": "Tab"},
)

try:
    from shobdo_v3.pharma_bd import BD_MEDICINES as _REPO_BD_MEDICINES
    from shobdo_v3.pharma_bd import verify_and_ground_medicine as _repo_verify_medicine
except Exception:
    _REPO_BD_MEDICINES = None
    _repo_verify_medicine = None

BD_MEDICINES: tuple[dict[str, str], ...] = _REPO_BD_MEDICINES or _BUNDLED_BD_MEDICINES

_BN_DIGIT_TR = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_ASCII_TO_BN = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")
_QTY_WORDS = {"1": "একটি", "2": "দুটি", "3": "তিনটি", "4": "চারটি"}
_SLOT_LABELS = ("সকালে", "দুপুরে", "রাতে")

_DEMO_PRESCRIPTIONS: dict[str, dict[str, Any]] = {
    "Demo 1: Fever & Gastric (Napa + Sergel + Fexo)": {
        "clinic": "ঢাকা মেডিকেল কনসাল্টেশন সেন্টার",
        "doctor": "ডা. মাহমুদুল হাসান (এমবিবিএস, এফসিপিএস)",
        "medicines": [
            {"brand": "Napa", "strength": "500mg", "dosage": "1+0+1", "timing": "খাওয়ার পর", "duration": "৫ দিন"},
            {"brand": "Sergel", "strength": "20mg", "dosage": "1+0+0", "timing": "খাওয়ার আগে", "duration": "১৪ দিন"},
            {"brand": "Fexo", "strength": "120mg", "dosage": "0+0+1", "timing": "খাওয়ার পর", "duration": "৭ দিন"},
        ],
    },
    "Demo 2: Respiratory & Allergy (Azith + Monas + Maxpro)": {
        "clinic": "চট্টগ্রাম পপুলার হেলথ কেয়ার",
        "doctor": "ডা. ফারহানা রহমান (এমবিবিএস, এমডি)",
        "medicines": [
            {"brand": "Azith", "strength": "500mg", "dosage": "1+0+0", "timing": "খাওয়ার পর", "duration": "৫ দিন"},
            {"brand": "Monas", "strength": "10mg", "dosage": "0+0+1", "timing": "রাতে ঘুমানোর আগে", "duration": "১৪ দিন"},
            {"brand": "Maxpro", "strength": "20mg", "dosage": "1+0+1", "timing": "খালি পেটে", "duration": "১০ দিন"},
        ],
    },
    "Demo 3: Diabetes & BP Care (Comet + Amdocal + Atorva)": {
        "clinic": "সিলেট মেডিকেয়ার ডায়াগনস্টিক",
        "doctor": "ডা. তানভীর আহমেদ (এমবিবিএস, বিসিএস)",
        "medicines": [
            {"brand": "Comet", "strength": "500mg", "dosage": "1+0+1", "timing": "খাওয়ার পর", "duration": "চলবে"},
            {"brand": "Amdocal", "strength": "5mg", "dosage": "1+0+0", "timing": "খাওয়ার পর", "duration": "চলবে"},
            {"brand": "Atorva", "strength": "10mg", "dosage": "0+0+1", "timing": "রাতে ঘুমানোর আগে", "duration": "১ মাস"},
        ],
    },
}

_DEMO_PORCHA_MARKDOWN = (
    "# খতিয়ান / পর্চা বিবরণী\n"
    "জেলা: ঢাকা   উপজেলা: সাভার   মৌজা: বিরুলিয়া   জে.এল. নং: ১৪২   খতিয়ান নং: ১২৪৫\n"
    "<table>\n"
    "<tr><th>দাগ নং</th><th>জমির শ্রেণি</th><th>অংশ</th><th>পরিমাণ (শতাংশ)</th><th>মালিক বা দখলদারের নাম ও ঠিকানা</th></tr>\n"
    "<tr><td>৫১২</td><td>নাল</td><td>০.৫০০</td><td>৩৪.৫০</td><td>মোঃ আব্দুল হামিদ (পিতা: মৃত জব্বার আলী)</td></tr>\n"
    "<tr><td>৫১৪</td><td>ভিটি</td><td>০.৫০০</td><td>১২.২৫</td><td>হালিমা খাতুন (স্বামী: মোঃ রফিকুল ইসলাম)</td></tr>\n"
    "<tr><td>৫১৮</td><td>বাড়ি</td><td>১.০০০</td><td>১৮.০০</td><td>সাইফুল ইসলাম (পিতা: আব্দুর রহমান)</td></tr>\n"
    "</table>"
)

_DEMO_HANDWRITING_TEXT = (
    "নাগরিক সেবা বিবরণী\n\n"
    "বাংলাদেশের ডিজিটাল সেবা এখন গ্রাম পর্যায়ে পৌঁছে যাচ্ছে। নাগরিকেরা মোবাইল ফোনের মাধ্যমে জমির খতিয়ান ও চিকিৎসার তথ্য সহজে যাচাই করতে পারেন।\n\n"
    "রোগীর সঠিক ডোজ ও সময়মতো ওষুধ সেবন নিশ্চিত করতে বাংলা ভাষায় স্পষ্ট নির্দেশনা অত্যন্ত জরুরি।"
)

_DEMO_ASR_CLIPS: dict[str, dict[str, str]] = {
    "Bangla Healthcare Query": {
        "bangla": "আমার মায়ের জন্য প্রেসক্রিপশনটা একটু সহজ বাংলায় পড়ে শোনান, কোন ওষুধ কখন খাবেন।",
        "banglish": "amar mayer jonno prescription ta ektu sohoj banglay pore shonan, kon oshudh kokhon khaben.",
    },
    "Banglish Fintech Support": {
        "bangla": "ভাই আমার বিকাশ অ্যাকাউন্ট থেকে ক্যাশআউট চার্জ কত আর দৈনিক লিমিট কত একটু বলবেন?",
        "banglish": "vai amar bkash account theke cashout charge koto ar daily limit koto ektu bolben?",
    },
    "Sylheti Regional Dialect": {
        "bangla": "আপনে কিলা আছইন? আজকে বাজারে যাইতায় নি?",
        "banglish": "afne kila asoin? ajke bajare jaitay ni?",
    },
}


def verify_and_ground_medicine(raw_name: str) -> dict[str, Any]:
    """Fuzzy-match an OCR medicine string against the 87-entry Bangladesh DGDA/MedEx catalog."""
    if _repo_verify_medicine is not None:
        return _repo_verify_medicine(raw_name)
    q = " ".join(str(raw_name or "").strip().split())
    if not q:
        return {"matched": False, "confidence": 0.0, "query": q, "entry": None}
    q_low = q.lower()
    best_score = -1.0
    best_entry: dict[str, str] | None = None
    for entry in BD_MEDICINES:
        brand = entry["brand"].lower()
        combo = f"{entry['brand']} {entry['strength']}".lower()
        s1 = SequenceMatcher(None, q_low, brand).ratio()
        s2 = SequenceMatcher(None, q_low, combo).ratio()
        bonus = 0.15 if brand in q_low or q_low in combo else 0.0
        score = min(1.0, max(s1, s2) + bonus)
        if score > best_score:
            best_score = score
            best_entry = dict(entry)
    return {
        "matched": bool(best_entry is not None and best_score >= 0.62),
        "confidence": round(max(0.0, best_score), 4),
        "query": q,
        "entry": best_entry,
    }


def _qty_to_bangla(tok: str) -> str:
    clean = tok.strip().translate(_BN_DIGIT_TR)
    if clean in _QTY_WORDS:
        return _QTY_WORDS[clean]
    if clean in ("0.5", "1/2"):
        return "আধা টি"
    return f"{clean.translate(_ASCII_TO_BN)}টি"


def _timing_phrase(timing: str) -> str:
    t = " ".join(str(timing or "").strip().split())
    if t == "খাওয়ার পর":
        return "খাবার পর"
    if t == "খাওয়ার আগে":
        return "খাবার আগে"
    return t


def dosage_to_plain_bangla(dosage: str, timing: str = "") -> str:
    """Convert schedules like '1+0+1' + 'খাওয়ার পর' into natural spoken Bangladeshi Bangla."""
    clean = " ".join(str(dosage or "").strip().split()).translate(_BN_DIGIT_TR)
    timing_clean = _timing_phrase(timing)
    parts = [p.strip() for p in clean.split("+")]
    if len(parts) == 3:
        clauses: list[str] = []
        for slot_lbl, qty_tok in zip(_SLOT_LABELS, parts):
            if qty_tok in ("0", "0.0", ""):
                continue
            qty_bn = _qty_to_bangla(qty_tok)
            if timing_clean == "রাতে ঘুমানোর আগে" and slot_lbl == "রাতে":
                clauses.append(f"রাতে ঘুমানোর আগে {qty_bn}")
            elif timing_clean:
                clauses.append(f"{slot_lbl} {timing_clean} {qty_bn}")
            else:
                clauses.append(f"{slot_lbl} {qty_bn}")
        if clauses:
            return ", ".join(clauses) + " করে"
    return ", ".join(s for s in (clean, timing_clean) if s)


def build_plain_bangla_explanation(medicines: list[dict[str, Any]]) -> str:
    """Build patient-friendly spoken Bangladeshi Bangla prescription instructions without em-dashes."""
    if not medicines:
        return "কোনো ওষুধের তালিকা পাওয়া যায়নি। ডাক্তারের পরামর্শ অনুযায়ী ওষুধ খাবেন।"
    lines: list[str] = []
    for idx, item in enumerate(medicines, 1):
        idx_bn = str(idx).translate(_ASCII_TO_BN)
        brand = str(item.get("brand") or item.get("name") or "").strip()
        strength = str(item.get("strength") or "").strip()
        generic = str(item.get("generic") or "").strip()
        dosage = str(item.get("dosage") or "").strip()
        timing = str(item.get("timing") or "").strip()
        duration = str(item.get("duration") or "").strip()
        title = f"{brand} {strength}".strip()
        if generic:
            title = f"{title} ({generic})"
        dose_phrase = dosage_to_plain_bangla(dosage, timing)
        dur_phrase = "নিয়মিত চালিয়ে যাবেন" if duration == "চলবে" else (f"{duration} খাবেন" if duration else "খাবেন")
        segs = [s for s in (f"{idx_bn} নম্বর ওষুধ {title}", dose_phrase, dur_phrase) if s]
        lines.append(", ".join(segs) + "।")
    lines.append("ডাক্তারের পরামর্শ অনুযায়ী ওষুধ খাবেন।")
    return " ".join(lines)


def ground_prescription_items(raw_medicines: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[list[Any]]]:
    """Ground parsed prescription rows against BD_MEDICINES and build table rows."""
    grounded: list[dict[str, Any]] = []
    rows: list[list[Any]] = []
    for item in raw_medicines:
        if not isinstance(item, dict):
            continue
        raw_brand = str(item.get("brand") or item.get("name") or "").strip()
        match = verify_and_ground_medicine(raw_brand)
        entry = match.get("entry") or {}
        is_hit = bool(match.get("matched"))
        brand = entry.get("brand", raw_brand) if is_hit else raw_brand
        generic = str(item.get("generic") or (entry.get("generic", "") if is_hit else ""))
        strength = str(item.get("strength") or (entry.get("strength", "") if is_hit else ""))
        form = str(item.get("form") or (entry.get("form", "") if is_hit else ""))
        dosage = str(item.get("dosage") or "").strip()
        timing = str(item.get("timing") or "").strip()
        duration = str(item.get("duration") or "").strip()
        conf = float(match.get("confidence", 0.0))
        grounded.append({
            "brand": brand,
            "generic": generic,
            "strength": strength,
            "form": form,
            "dosage": dosage,
            "timing": timing,
            "duration": duration,
            "dgda_matched": is_hit,
            "match_confidence": conf,
        })
        rows.append([
            brand,
            generic or "Unlisted",
            strength,
            form,
            dosage,
            timing,
            duration,
            f"DGDA ({conf:.2f})" if is_hit else f"Unverified ({conf:.2f})",
        ])
    return grounded, rows


class _HtmlTableParser(HTMLParser):
    """Extract <tr> / <th> / <td> cells safely using Python's stdlib HTMLParser."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[str]] = []
        self._cur_row: list[str] | None = None
        self._cur_cell: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "tr":
            self._cur_row = []
        elif t in ("th", "td") and self._cur_row is not None:
            self._cur_cell = []

    def handle_data(self, data: str) -> None:
        if self._cur_cell is not None:
            self._cur_cell.append(data)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("th", "td") and self._cur_cell is not None and self._cur_row is not None:
            self._cur_row.append(" ".join("".join(self._cur_cell).split()))
            self._cur_cell = None
        elif t == "tr" and self._cur_row is not None:
            if any(cell for cell in self._cur_row):
                self.rows.append(self._cur_row)
            self._cur_row = None


def extract_porcha_table_and_csv(raw_text: str) -> tuple[str, str, list[list[str]]]:
    """Parse HTML table output into escaped HTML table preview, CSV string, and row matrix."""
    parser = _HtmlTableParser()
    parser.feed(str(raw_text or ""))
    rows = parser.rows
    if not rows:
        safe_pre = f"<p>No structured table detected in output.</p><pre>{html.escape(raw_text)}</pre>"
        return safe_pre, "", []
    buf = io.StringIO()
    writer = csv.writer(buf)
    for row in rows:
        writer.writerow(row)
    html_parts = ['<table style="width:100%;border-collapse:collapse;">']
    for r_idx, row in enumerate(rows):
        tag = "th" if r_idx == 0 else "td"
        bg = " style=\"background:#f1f3f6;text-align:left;padding:6px 10px;border:1px solid #dce2ea;\"" if r_idx == 0 else " style=\"padding:6px 10px;border:1px solid #dce2ea;\""
        cells = "".join(f"<{tag}{bg}>{html.escape(c)}</{tag}>" for c in row)
        html_parts.append(f"<tr>{cells}</tr>")
    html_parts.append("</table>")
    return "".join(html_parts), buf.getvalue(), rows


@lru_cache(maxsize=8)
def _repo_files(repo_id: str) -> frozenset[str]:
    try:
        from huggingface_hub import HfApi

        return frozenset(HfApi().list_repo_files(repo_id))
    except Exception:
        return frozenset()


def _has_gpu() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _load_doc_model():
    if "doc" in _MODEL_CACHE:
        return _MODEL_CACHE["doc"]
    if not _has_gpu():
        return None
    if "adapter_config.json" not in _repo_files(DOC_REPO):
        return None
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor

    try:
        from transformers import Qwen3VLForConditionalGeneration as VLMCls
    except Exception:
        from transformers import AutoModelForImageTextToText as VLMCls

    use_bf16 = bool(torch.cuda.get_device_capability(0)[0] >= 8)
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    processor = AutoProcessor.from_pretrained(DOC_BASE_MODEL, min_pixels=256 * 256, max_pixels=768 * 768)
    base = VLMCls.from_pretrained(DOC_BASE_MODEL, torch_dtype=dtype, device_map="auto", low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(base, DOC_REPO)
    model.eval()
    _MODEL_CACHE["doc"] = (model, processor, "cuda")
    return _MODEL_CACHE["doc"]


def _run_doc_vlm(image: Any, prompt: str, max_new_tokens: int = 640) -> str | None:
    bundle = _load_doc_model()
    if bundle is None or image is None:
        return None
    import torch

    model, processor, device = bundle
    pil_img = image.convert("RGB") if hasattr(image, "convert") else image
    msgs = [{"role": "user", "content": [{"type": "image", "image": pil_img}, {"type": "text", "text": prompt}]}]
    txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[txt], images=[pil_img], return_tensors="pt", padding=True).to(device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    gen = out[0, inputs["input_ids"].shape[1] :]
    return processor.decode(gen, skip_special_tokens=True).strip()


def _load_asr_model():
    if "asr" in _MODEL_CACHE:
        return _MODEL_CACHE["asr"]
    has_gpu = _has_gpu()
    if not has_gpu and os.environ.get("SHOBDO_HF_CPU_ASR", "0") != "1":
        return None
    files = _repo_files(ASR_REPO)
    if "adapter_config.json" not in files:
        return None
    import torch
    from peft import PeftModel
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    device = "cuda" if has_gpu else "cpu"
    dtype = (torch.bfloat16 if (torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16) if has_gpu else torch.float32
    processor = WhisperProcessor.from_pretrained(ASR_BASE_MODEL, language="bn", task="transcribe")
    base = WhisperForConditionalGeneration.from_pretrained(ASR_BASE_MODEL, torch_dtype=dtype)
    model = PeftModel.from_pretrained(base, ASR_REPO).to(device)
    model.eval()
    _MODEL_CACHE["asr"] = (model, processor, device, dtype)
    return _MODEL_CACHE["asr"]


def _load_tts_model():
    if "tts" in _MODEL_CACHE:
        return _MODEL_CACHE["tts"]
    if not _has_gpu():
        return None
    files = _repo_files(TTS_REPO)
    if "config.json" not in files:
        return None
    try:
        from huggingface_hub import snapshot_download
        from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel
        import torch

        local_dir = snapshot_download(TTS_REPO)
        dtype = torch.bfloat16 if (torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
        model = Qwen3TTSModel.from_pretrained(local_dir, torch_dtype=dtype, attn_implementation="sdpa")
        model.model.to("cuda")
        model.model.eval()
        _MODEL_CACHE["tts"] = model
        return model
    except Exception:
        return None


def _fetch_hf_sample_wav(epoch_hint: str | None = None, sample_idx: int = 4) -> str | None:
    """Download a pre-generated 24 kHz TTS sample WAV from muhib-karim/shobdo-v3-tts if uploaded."""
    files = _repo_files(TTS_REPO)
    candidates: list[str] = []
    if epoch_hint:
        candidates.append(f"samples/{epoch_hint}/sample_{sample_idx:02d}.wav")
    for ep in ("epoch_1", "epoch_2", "epoch_3", "epoch_4", "epoch_0_baseline"):
        rel = f"samples/{ep}/sample_{sample_idx:02d}.wav"
        if rel not in candidates:
            candidates.append(rel)
    target = next((c for c in candidates if c in files), None)
    if not target:
        return None
    try:
        from huggingface_hub import hf_hub_download

        return hf_hub_download(TTS_REPO, target)
    except Exception:
        return None


def _synthesize_or_sample_tts(text: str, ref_audio: str | None) -> tuple[str | None, str]:
    tts = _load_tts_model()
    if tts is not None and ref_audio:
        try:
            import numpy as np
            import soundfile as sf

            wavs, sr = tts.generate_voice_clone(
                text=text,
                language="Auto",
                ref_audio=ref_audio,
                x_vector_only_mode=True,
                non_streaming_mode=True,
                max_new_tokens=512,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.08,
            )
            out_path = Path(tempfile.gettempdir()) / "shobdo_v3_rx_explain.wav"
            sf.write(out_path, np.asarray(wavs[0], dtype=np.float32), sr, subtype="PCM_16")
            return str(out_path), "Live Shobdo-TTS-v3 3-second cloned voice (24 kHz WAV)."
        except Exception as err:
            sample = _fetch_hf_sample_wav(sample_idx=4)
            return sample, f"TTS inference fallback ({err}); using HF showcase sample." if sample else f"TTS fallback: {err}"
    sample = _fetch_hf_sample_wav(sample_idx=4)
    if sample:
        return sample, "Playing pre-generated Shobdo-TTS-v3 HF sample_04.wav (prescription explanation)."
    return None, "Audio readout awaiting live muhib-karim/shobdo-v3-tts checkpoint or GPU Space."


def handle_prescription(image: Any, preset_name: str, ref_audio: str | None, play_audio: bool) -> tuple[str, list[list[Any]], str, dict[str, Any], str | None]:
    """Tab 1 handler: Prescription Image -> Grounded DGDA JSON + Plain Bangla + Optional Cloned Voice."""
    prompt = (
        "Read this Bangladeshi medical prescription photo accurately. "
        "Output valid JSON with keys 'doc_type', 'medicines' (each with brand, generic, strength, form, dosage, timing, duration), "
        "and 'spoken_bangla'."
    )
    raw_pred = _run_doc_vlm(image, prompt, max_new_tokens=1200) if image is not None else None
    parsed: dict[str, Any] | None = None
    mode_note = ""

    if raw_pred:
        m = re.search(r"\{.*\}", raw_pred, flags=re.S)
        if m:
            try:
                parsed = json.loads(m.group(0))
            except Exception:
                parsed = None
    if parsed and isinstance(parsed.get("medicines"), list):
        raw_meds = parsed["medicines"]
        mode_note = f"**Mode:** Live `Shobdo-Doc-v3` (`{DOC_REPO}` on GPU) + 87-entry DGDA/MedEx grounding."
    else:
        preset = _DEMO_PRESCRIPTIONS.get(preset_name) or next(iter(_DEMO_PRESCRIPTIONS.values()))
        raw_meds = list(preset["medicines"])
        why = "CPU-only or pre-upload demo fallback" if image is not None else f"Built-in preset ({preset_name})"
        mode_note = f"**Mode:** {why}. Grounded against 87 Bangladesh DGDA/MedEx entries."

    grounded, rows = ground_prescription_items(raw_meds)
    spoken = build_plain_bangla_explanation(grounded)
    audio_path: str | None = None
    if play_audio:
        audio_path, audio_note = _synthesize_or_sample_tts(spoken, ref_audio)
        mode_note = f"{mode_note}\n\n**Voice:** {audio_note}"
    payload = {
        "doc_type": "prescription",
        "medicines": grounded,
        "spoken_bangla": spoken,
        "dgda_catalog_size": len(BD_MEDICINES),
    }
    return mode_note, rows, spoken, payload, audio_path


def handle_doc_ocr(image: Any, doc_mode: str) -> tuple[str, str, str, str, str | None]:
    """Tab 2 handler: Handwriting / Porcha-Khatian Land Table -> Unicode + HTML Table + CSV."""
    is_porcha = "Porcha" in doc_mode
    prompt = (
        "Extract this Bangladeshi Khatian/Porcha document accurately into Markdown with an exact HTML <table> containing all columns and rows."
        if is_porcha
        else "Transcribe the complete handwritten Bangla text in this document image accurately in Unicode."
    )
    raw_pred = _run_doc_vlm(image, prompt, max_new_tokens=640) if image is not None else None
    if raw_pred:
        status = f"**Mode:** Live `Shobdo-Doc-v3` (`{DOC_REPO}` on GPU)."
        text_out = unicodedata.normalize("NFC", raw_pred)
    else:
        status = "**Mode:** Built-in demo fallback (upload an image on a GPU Space once `muhib-karim/shobdo-v3-doc` is live for real VLM OCR)."
        text_out = _DEMO_PORCHA_MARKDOWN if is_porcha else _DEMO_HANDWRITING_TEXT

    if is_porcha:
        table_html, csv_text, _ = extract_porcha_table_and_csv(text_out)
        csv_file: str | None = None
        if csv_text:
            csv_path = Path(tempfile.gettempdir()) / "shobdo_porcha_khatian.csv"
            csv_path.write_text(csv_text, encoding="utf-8-sig")
            csv_file = str(csv_path)
        return status, text_out, table_html, csv_text, csv_file

    safe_html = "<p>" + "<br/>".join(html.escape(line) for line in text_out.splitlines() if line.strip()) + "</p>"
    return status, text_out, safe_html, "", None


def handle_asr(audio_path: str | None, script_mode: str, demo_clip: str) -> tuple[str, str, str]:
    """Tab 3 handler: Bangla & Banglish Voice Transcriber (Whisper-large-v3-turbo + Shobdo-ASR-v3 LoRA)."""
    asr_bundle = _load_asr_model() if audio_path else None
    if asr_bundle is not None and audio_path:
        try:
            import librosa
            import numpy as np
            import soundfile as sf
            import torch

            model, processor, device, dtype = asr_bundle
            try:
                wav, sr = sf.read(audio_path, dtype="float32", always_2d=False)
            except Exception:
                wav, sr = librosa.load(audio_path, sr=16000, mono=True)
            wav = np.asarray(wav, dtype=np.float32)
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
            if sr != 16000 and len(wav) > 0:
                wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
            feats = processor.feature_extractor(wav, sampling_rate=16000, return_tensors="pt").input_features.to(device=device, dtype=dtype)
            with torch.inference_mode():
                gen = model.generate(input_features=feats, language="bn", task="transcribe", max_new_tokens=192)
            transcript = unicodedata.normalize("NFC", processor.batch_decode(gen, skip_special_tokens=True)[0].strip())
            dur = len(wav) / 16000.0
            status = f"**Mode:** Live `Shobdo-ASR-v3` (`{ASR_REPO}` on `{device}`) | {dur:.2f}s audio | {script_mode}."
            return status, transcript, f"Script mode: {script_mode} | Source audio duration: {dur:.2f}s"
        except Exception as err:
            fallback = _DEMO_ASR_CLIPS.get(demo_clip) or next(iter(_DEMO_ASR_CLIPS.values()))
            return f"**Mode:** ASR fallback ({err}).", fallback["bangla"], fallback["banglish"]

    fallback = _DEMO_ASR_CLIPS.get(demo_clip) or next(iter(_DEMO_ASR_CLIPS.values()))
    reason = "Built-in demo preset" if not audio_path else "CPU demo fallback (set SHOBDO_HF_CPU_ASR=1 or attach GPU once muhib-karim/shobdo-v3-asr is live)"
    return f"**Mode:** {reason} ({script_mode}).", fallback["bangla"], fallback["banglish"]


def handle_tts_clone(ref_audio: str | None, text: str) -> tuple[str, str | None]:
    """Tab 4 handler: 3-Second Bangla Voice Cloning Studio."""
    clean_text = unicodedata.normalize("NFC", str(text or "").strip())
    if not clean_text:
        return "Please enter Bangla text to synthesize.", None
    audio_path, note = _synthesize_or_sample_tts(clean_text, ref_audio)
    return f"**Status:** {note}", audio_path


def handle_tts_showcase(epoch_choice: str, sample_idx_label: str) -> tuple[str, str | None]:
    """Fetch pre-generated 24 kHz evaluation sample WAVs from muhib-karim/shobdo-v3-tts."""
    idx_match = re.search(r"(\d+)", str(sample_idx_label or "4"))
    idx = int(idx_match.group(1)) if idx_match else 4
    wav_path = _fetch_hf_sample_wav(epoch_hint=epoch_choice, sample_idx=idx)
    if wav_path:
        return f"**Loaded:** `{TTS_REPO}` -> `{epoch_choice}/sample_{idx:02d}.wav`", wav_path
    return f"**Awaiting checkpoint:** `samples/{epoch_choice}/sample_{idx:02d}.wav` is not yet uploaded to `{TTS_REPO}`.", None


def _finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _fmt_bench_num(val: Any, suffix: str = "", digits: int = 2) -> str:
    f = _finite_float(val)
    return f"{f:.{digits}f}{suffix}" if f is not None else "pending"


def _fmt_epoch_tag(val: Any) -> str:
    if isinstance(val, bool) or val is None:
        return "epoch_?"
    if isinstance(val, int):
        return "epoch_0_baseline" if val == 0 else f"epoch_{val}"
    s = str(val).strip()
    if not s:
        return "epoch_?"
    if s in ("0", "epoch_0_baseline"):
        return "epoch_0_baseline"
    return s if s.startswith("epoch_") else f"epoch_{s}"


def _parse_entry_idx(entry: dict[str, Any], key: str, default: int = 0) -> int:
    val = entry.get(key)
    if isinstance(val, str) and val.startswith("epoch_"):
        if val == "epoch_0_baseline":
            return 0
        try:
            return int(val.split("_", 1)[1])
        except ValueError:
            return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _doc_composite_score(metrics: dict[str, Any]) -> float:
    if not isinstance(metrics, dict):
        return 0.0
    rx = metrics.get("bd_prescription_test") or {}
    pt = metrics.get("porcha_table_test") or {}
    ht = metrics.get("bn_htrd_real_test") or {}
    cer = _finite_float(ht.get("cer_pct"))
    cer_val = cer if cer is not None else 100.0
    brand_f1 = _finite_float(rx.get("brand_f1")) or 0.0
    dosage_f1 = _finite_float(rx.get("dosage_f1")) or 0.0
    cell_f1 = _finite_float(pt.get("cell_f1")) or 0.0
    return 0.40 * brand_f1 + 0.25 * dosage_f1 + 0.25 * cell_f1 + 0.10 * max(0.0, 1.0 - cer_val / 100.0)


def _format_track_metrics(track: str, metrics: dict[str, Any]) -> str:
    m = metrics if isinstance(metrics, dict) else {}
    if track == "asr":
        parts: list[str] = []
        for split_key, label in _ASR_BENCH_SPLITS:
            sp = m.get(split_key) or {}
            wer = _fmt_bench_num(sp.get("wer_pct"), "%", 2)
            cer = _finite_float(sp.get("cer_pct"))
            if wer == "pending" and cer is None:
                parts.append(f"{label} pending")
            elif cer is not None:
                parts.append(f"{label} WER {wer} (CER {cer:.2f}%)")
            else:
                parts.append(f"{label} WER {wer}")
        return ", ".join(parts)
    if track == "doc":
        rx = m.get("bd_prescription_test") or {}
        pt = m.get("porcha_table_test") or {}
        ht = m.get("bn_htrd_real_test") or {}
        return (
            f"Rx JSON {_fmt_bench_num(rx.get('json_valid_pct'), '%', 2)} "
            f"(Brand F1 {_fmt_bench_num(rx.get('brand_f1'), '', 4)}, Dosage F1 {_fmt_bench_num(rx.get('dosage_f1'), '', 4)}), "
            f"Porcha Cell F1 {_fmt_bench_num(pt.get('cell_f1'), '', 4)} "
            f"(CER {_fmt_bench_num(pt.get('cer_pct'), '%', 2)}), "
            f"HTRd CER {_fmt_bench_num(ht.get('cer_pct'), '%', 2)}"
        )
    w_cer = _fmt_bench_num(m.get("roundtrip_cer_pct"), "%", 2)
    w_wer = _fmt_bench_num(m.get("roundtrip_wer_pct"), "%", 2)
    s_cer = _fmt_bench_num(m.get("shobdo_asr_cer_pct"), "%", 2)
    s_wer = _fmt_bench_num(m.get("shobdo_asr_wer_pct"), "%", 2)
    return f"Whisper RT CER {w_cer} / WER {w_wer} | Shobdo-ASR RT CER {s_cer} / WER {s_wer}"


def _select_best_and_latest(track: str, data: dict[str, Any]) -> dict[str, Any]:
    hist = [h for h in (data.get("history") or []) if isinstance(h, dict)]
    idx_key = "epoch" if track == "tts" else "step"

    base_entry = next((h for h in hist if _parse_entry_idx(h, idx_key, -1) == 0), None)
    if base_entry is None and hist and _parse_entry_idx(hist[0], idx_key, 0) <= 0:
        base_entry = hist[0]

    latest_raw = data.get("latest")
    if isinstance(latest_raw, dict) and isinstance(latest_raw.get("metrics"), dict):
        latest_entry = latest_raw
    elif hist:
        latest_entry = hist[-1]
    else:
        latest_entry = {}

    trained = [h for h in hist if _parse_entry_idx(h, idx_key, 0) > 0 and isinstance(h.get("metrics"), dict)]
    if isinstance(latest_entry, dict) and isinstance(latest_entry.get("metrics"), dict):
        if _parse_entry_idx(latest_entry, idx_key, 0) > 0 and latest_entry not in trained:
            trained.append(latest_entry)

    best_entry: dict[str, Any] = {}
    best_shobdo_entry: dict[str, Any] = {}
    if trained:
        if track == "asr":
            def _asr_key(ent: dict[str, Any]) -> tuple[float, float, int]:
                em = ent.get("metrics") or {}
                fl = _finite_float((em.get("fleurs_bn_test") or {}).get("wer_pct"))
                wers = [
                    w for k, _ in _ASR_BENCH_SPLITS
                    if (w := _finite_float((em.get(k) or {}).get("wer_pct"))) is not None
                ]
                mean_w = (sum(wers) / len(wers)) if wers else float("inf")
                primary = fl if fl is not None else mean_w
                return (primary, mean_w, -_parse_entry_idx(ent, "step", 0))

            best_entry = min(trained, key=_asr_key)
        elif track == "doc":
            def _doc_key(pos_ent: tuple[int, dict[str, Any]]) -> tuple[float, int]:
                pos, ent = pos_ent
                return (_doc_composite_score(ent.get("metrics") or {}), pos)

            best_entry = max(enumerate(trained), key=_doc_key)[1]
        else:
            def _tts_key(ent: dict[str, Any]) -> tuple[float, float, int]:
                em = ent.get("metrics") or {}
                rc = _finite_float(em.get("roundtrip_cer_pct"))
                rw = _finite_float(em.get("roundtrip_wer_pct"))
                return (
                    rc if rc is not None else float("inf"),
                    rw if rw is not None else float("inf"),
                    -_parse_entry_idx(ent, "epoch", 0),
                )

            best_entry = min(trained, key=_tts_key)
            shobdo_candidates = [
                ent for ent in trained
                if _finite_float((ent.get("metrics") or {}).get("shobdo_asr_cer_pct")) is not None
            ]
            if shobdo_candidates:
                best_shobdo_entry = min(
                    shobdo_candidates,
                    key=lambda ent: (
                        _finite_float((ent.get("metrics") or {}).get("shobdo_asr_cer_pct")) or float("inf"),
                        _finite_float((ent.get("metrics") or {}).get("shobdo_asr_wer_pct")) or float("inf"),
                        -_parse_entry_idx(ent, "epoch", 0),
                    ),
                )

    if track == "tts":
        ep_raw = data.get("epoch") if data.get("epoch") is not None else latest_entry.get("epoch")
        lat_step_or_ep = _fmt_epoch_tag(ep_raw)
    else:
        lat_step_or_ep = f"Step {latest_entry.get('step', data.get('step', '?'))}"
    if best_entry:
        best_lbl = (
            _fmt_epoch_tag(best_entry.get("epoch"))
            if track == "tts"
            else f"Step {best_entry.get('step', '?')}"
        )
    else:
        best_lbl = "Baseline only"

    return {
        "baseline": base_entry or {},
        "latest": latest_entry or {},
        "best": best_entry or (base_entry or {}),
        "best_shobdo": best_shobdo_entry,
        "has_trained": bool(trained),
        "latest_label": str(lat_step_or_ep),
        "best_label": best_lbl,
    }


def format_hf_benchmark_row(title: str, repo_id: str, track: str, data: dict[str, Any]) -> tuple[list[str], str]:
    """Select baseline, best, and latest checkpoints across all splits/tracks and format a Gradio row + summary bullet."""
    sel = _select_best_and_latest(track, data)
    base_m = (sel["baseline"] or {}).get("metrics") or {}
    lat_m = (sel["latest"] or {}).get("metrics") or {}
    best_m = (sel["best"] or {}).get("metrics") or {}

    b_txt = _format_track_metrics(track, base_m)
    l_txt = _format_track_metrics(track, lat_m)
    k_txt = _format_track_metrics(track, best_m) if sel["has_trained"] else f"Baseline only ({b_txt})"

    progress = (
        f"Latest: {sel['latest_label']}"
        if not sel["has_trained"] or sel["best_label"] == sel["latest_label"]
        else f"Latest: {sel['latest_label']} | Best: {sel['best_label']}"
    )
    if track == "tts" and sel["best_shobdo"]:
        bs_ep = _fmt_epoch_tag(sel["best_shobdo"].get("epoch"))
        if bs_ep != sel["best_label"]:
            sm = sel["best_shobdo"].get("metrics") or {}
            k_txt += (
                f" (Best Shobdo-ASR @ {bs_ep}: CER {_fmt_bench_num(sm.get('shobdo_asr_cer_pct'), '%', 2)} / "
                f"WER {_fmt_bench_num(sm.get('shobdo_asr_wer_pct'), '%', 2)})"
            )
            progress = f"{progress} | Best Shobdo-ASR: {bs_ep}"

    row = [title, repo_id, "Live HF Checkpoint", progress, b_txt, k_txt, l_txt]
    bullet = f"- **{title}** ([`{repo_id}`](https://huggingface.co/{repo_id}), {progress}): {l_txt}"
    return row, bullet


def fetch_hf_benchmarks() -> tuple[str, list[list[str]]]:
    """Fetch eval_metrics.json from all three Shobdo v3 HF Hub repos with graceful fallback."""
    rows: list[list[str]] = []
    bullets: list[str] = []
    live_count = 0
    specs = (
        ("Shobdo-ASR-v3", ASR_REPO, "asr"),
        ("Shobdo-Doc-v3", DOC_REPO, "doc"),
        ("Shobdo-TTS-v3", TTS_REPO, "tts"),
    )
    for title, repo_id, track in specs:
        url = f"https://huggingface.co/{repo_id}/resolve/main/eval_metrics.json"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "shobdo-v3-studio/1.0"})
            with urllib.request.urlopen(req, timeout=6.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("eval_metrics.json root is not a JSON object")
            live_count += 1
            row, bullet = format_hf_benchmark_row(title, repo_id, track, data)
            rows.append(row)
            bullets.append(bullet)
        except Exception:
            rows.append([
                title,
                repo_id,
                "Awaiting live HF checkpoint",
                "Step 0 / Pending",
                "Baseline pending upload",
                "Best checkpoint pending upload",
                "Latest checkpoint pending upload",
            ])
            bullets.append(f"- **{title}** ([`{repo_id}`](https://huggingface.co/{repo_id})): Awaiting live HF checkpoint")

    links_line = (
        f"Links: [Shobdo-ASR-v3](https://huggingface.co/{ASR_REPO}) | "
        f"[Shobdo-Doc-v3](https://huggingface.co/{DOC_REPO}) | "
        f"[Shobdo-TTS-v3](https://huggingface.co/{TTS_REPO}) | "
        f"[Shobdo v3 Studio]({SPACE_URL})"
    )
    summary = (
        f"Live HF checkpoints active: **{live_count} / 3** (`muhib-karim/shobdo-v3-{{asr,doc,tts}}`).\n\n"
        f"{links_line}\n\n" + "\n".join(bullets)
    )
    return summary, rows


def build_demo():
    """Construct the Gradio 5 Blocks application for Shobdo v3 Bangla Studio."""
    if gr is None:
        raise RuntimeError("gradio is required to build the Shobdo v3 Bangla Studio UI.")

    with gr.Blocks(title="Shobdo v3 Bangla Studio") as app:
        gr.Markdown(
            "# Shobdo v3 Bangla Studio\n"
            "Practical Bangla AI for families, patients, clinics, and offices: "
            "**Prescription -> Plain Bangla Voice**, **Porcha/Khatian Land Table OCR**, "
            "**Bangla & Banglish ASR**, and **3-Second Bangla Voice Cloning**.\n\n"
            f"Models: [`{ASR_REPO}`](https://huggingface.co/{ASR_REPO}) | "
            f"[`{DOC_REPO}`](https://huggingface.co/{DOC_REPO}) | "
            f"[`{TTS_REPO}`](https://huggingface.co/{TTS_REPO}) | "
            f"[HF Space Studio]({SPACE_URL})"
        )

        with gr.Tabs():
            with gr.Tab("1. Prescription -> Plain Bangla Voice"):
                gr.Markdown(
                    "Upload a Bangladeshi prescription photo. `Shobdo-Doc-v3` extracts medicines, grounds brands against "
                    "the 87-entry Bangladesh DGDA/MedEx catalog, and reads schedules like `1+0+1` aloud in clear Bangla."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        rx_img = gr.Image(type="pil", label="Prescription Photo (Optional in Demo Mode)")
                        rx_preset = gr.Dropdown(
                            choices=list(_DEMO_PRESCRIPTIONS.keys()),
                            value=next(iter(_DEMO_PRESCRIPTIONS.keys())),
                            label="Built-in Demo Prescription Fallback",
                        )
                        rx_ref_audio = gr.Audio(
                            sources=["upload", "microphone"],
                            type="filepath",
                            label="Optional Family Voice Reference (3-6s WAV for Voice Cloning)",
                        )
                        rx_play_tts = gr.Checkbox(value=True, label="Play HF TTS Sample / Clone Voice")
                        rx_btn = gr.Button("Read & Explain Prescription in Plain Bangla", variant="primary")
                    with gr.Column(scale=1):
                        rx_status = gr.Markdown("Ready. Upload a prescription photo or click Run with a built-in demo.")
                        rx_spoken = gr.Textbox(label="Plain Spoken Bangla Explanation", lines=4)
                        rx_audio = gr.Audio(label="Spoken Bangla Audio (24 kHz)", type="filepath")
                rx_table = gr.Dataframe(
                    headers=["Brand", "Generic", "Strength", "Form", "Dosage", "Timing", "Duration", "DGDA Status"],
                    label="DGDA / MedEx Grounded Medicines",
                    interactive=False,
                )
                rx_json = gr.JSON(label="Structured Prescription JSON")
                rx_btn.click(
                    fn=handle_prescription,
                    inputs=[rx_img, rx_preset, rx_ref_audio, rx_play_tts],
                    outputs=[rx_status, rx_table, rx_spoken, rx_json, rx_audio],
                )

            with gr.Tab("2. Handwriting & Porcha/Khatian Land Table"):
                gr.Markdown(
                    "Convert Bangladeshi *Porcha/Khatian* land records into clean HTML `<table>` + downloadable CSV, "
                    "or transcribe handwritten Bangla pages to Unicode NFC."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        doc_img = gr.Image(type="pil", label="Porcha/Khatian or Handwritten Bangla Image (Optional in Demo Mode)")
                        doc_mode = gr.Radio(
                            choices=[
                                "Porcha / Khatian Land Table (HTML + CSV)",
                                "Handwritten / Printed Bangla Document (Unicode NFC)",
                            ],
                            value="Porcha / Khatian Land Table (HTML + CSV)",
                            label="Extraction Mode",
                        )
                        doc_btn = gr.Button("Extract Document / Porcha Table", variant="primary")
                    with gr.Column(scale=1):
                        doc_status = gr.Markdown("Ready.")
                        doc_text = gr.Textbox(label="Unicode / Markdown Output", lines=6)
                        doc_csv = gr.Textbox(label="CSV Preview", lines=4)
                        doc_csv_file = gr.File(label="Download CSV")
                doc_html = gr.HTML(label="Rendered HTML Table / Preview")
                doc_btn.click(
                    fn=handle_doc_ocr,
                    inputs=[doc_img, doc_mode],
                    outputs=[doc_status, doc_text, doc_html, doc_csv, doc_csv_file],
                )

            with gr.Tab("3. Bangla & Banglish Voice Transcriber"):
                gr.Markdown(
                    "Transcribe Bangladeshi/Indian Bangla, regional dialects, and Banglish code-switching with `Shobdo-ASR-v3` "
                    "(`muhib-karim/shobdo-v3-asr` LoRA on `openai/whisper-large-v3-turbo`)."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        asr_audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Upload or Record Bangla / Banglish Audio")
                        asr_script = gr.Radio(
                            choices=["Auto (Bangla + Banglish)", "Standard Bangla Unicode", "Verbatim Mixed Banglish"],
                            value="Auto (Bangla + Banglish)",
                            label="Display Mode",
                        )
                        asr_demo = gr.Dropdown(
                            choices=list(_DEMO_ASR_CLIPS.keys()),
                            value=next(iter(_DEMO_ASR_CLIPS.keys())),
                            label="Demo Fallback Clip (when no audio uploaded)",
                        )
                        asr_btn = gr.Button("Transcribe Audio", variant="primary")
                    with gr.Column(scale=1):
                        asr_status = gr.Markdown("Ready.")
                        asr_bn = gr.Textbox(label="Unicode Bangla Transcript", lines=4)
                        asr_banglish = gr.Textbox(label="Banglish / Romanized Reference", lines=3)
                asr_btn.click(
                    fn=handle_asr,
                    inputs=[asr_audio, asr_script, asr_demo],
                    outputs=[asr_status, asr_bn, asr_banglish],
                )

            with gr.Tab("4. 3-Second Bangla Voice Cloning Studio"):
                gr.Markdown(
                    "Clone any warm Bangla voice from 3 to 6 seconds of reference speech (`muhib-karim/shobdo-v3-tts`) "
                    "or audition pre-generated HF evaluation WAVs (including `sample_04.wav` prescription readout)."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        tts_ref = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Reference Voice (3-6s clean speech)")
                        tts_text = gr.Textbox(
                            value="সকালে খাবার পর একটি, রাতে খাবার পর একটি করে ৫ দিন খাবেন। ডাক্তারের পরামর্শ অনুযায়ী ওষুধ খাবেন।",
                            label="Bangla Text to Speak (24 kHz)",
                            lines=3,
                        )
                        tts_btn = gr.Button("Synthesize Cloned Bangla Voice", variant="primary")
                    with gr.Column(scale=1):
                        tts_status = gr.Markdown("Ready.")
                        tts_out = gr.Audio(label="Synthesized / Sample 24 kHz WAV", type="filepath")
                        with gr.Row():
                            tts_epoch = gr.Dropdown(
                                choices=["epoch_1", "epoch_2", "epoch_3", "epoch_4", "epoch_0_baseline"],
                                value="epoch_1",
                                label="HF Eval Epoch",
                            )
                            tts_sample = gr.Dropdown(
                                choices=[
                                    "sample_00 (BD Bangla Intro)",
                                    "sample_01 (Dhaka Weather)",
                                    "sample_02 (Fintech Safety)",
                                    "sample_03 (Currency & Date)",
                                    "sample_04 (Prescription Readout)",
                                    "sample_05 (Regional Dialects)",
                                ],
                                value="sample_04 (Prescription Readout)",
                                label="HF Showcase Sample",
                            )
                        tts_showcase_btn = gr.Button("Load HF Showcase Sample")
                tts_btn.click(fn=handle_tts_clone, inputs=[tts_ref, tts_text], outputs=[tts_status, tts_out])
                tts_showcase_btn.click(fn=handle_tts_showcase, inputs=[tts_epoch, tts_sample], outputs=[tts_status, tts_out])

        with gr.Accordion("Live Model Benchmarks (HF Hub eval_metrics.json)", open=False):
            bench_summary = gr.Markdown("Click Refresh to fetch live `eval_metrics.json` from `muhib-karim/shobdo-v3-{asr,doc,tts}`.")
            bench_table = gr.Dataframe(
                headers=["Model", "HF Repo", "Status", "Progress", "Baseline (Step 0 / Epoch 0)", "Best", "Latest"],
                interactive=False,
            )
            bench_btn = gr.Button("Refresh Live HF Hub Benchmarks")
            bench_btn.click(fn=fetch_hf_benchmarks, inputs=[], outputs=[bench_summary, bench_table])
            app.load(fn=fetch_hf_benchmarks, inputs=[], outputs=[bench_summary, bench_table])

    return app


demo = build_demo() if gr is not None else None

if __name__ == "__main__":
    if demo is None:
        raise RuntimeError("gradio>=5.0 is required to launch Shobdo v3 Bangla Studio.")
    demo.launch()
