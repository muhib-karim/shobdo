"""Bangladesh DGDA/MedEx pharmaceutical grounding and prescription-to-Bangla speech helpers."""

from __future__ import annotations

from difflib import SequenceMatcher
from typing import Any

BD_MEDICINES: tuple[dict[str, str], ...] = (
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
    {"brand": "Maxbon", "generic": "Calcium + Vitamin D3", "strength": "500mg", "form": "Tab"},
)

BD_DOSAGE_PATTERNS: tuple[str, ...] = (
    "1+0+1",
    "1+0+0",
    "0+0+1",
    "1+1+1",
    "0+1+0",
    "১+০+১",
    "১+০+০",
    "০+০+১",
)

BD_TIMINGS: tuple[str, ...] = (
    "খাওয়ার আগে",
    "খাওয়ার পর",
    "খালি পেটে",
    "রাতে ঘুমানোর আগে",
)

BD_DURATIONS: tuple[str, ...] = ("৫ দিন", "৭ দিন", "১০ দিন", "১৪ দিন", "১ মাস", "চলবে")

_DOSAGE_TO_SPOKEN = {
    "1+0+1": "সকালে ১টি ও রাতে ১টি",
    "1+0+0": "সকালে ১টি",
    "0+0+1": "রাতে ১টি",
    "1+1+1": "সকাল, দুপুর ও রাতে ১টি করে",
    "0+1+0": "দুপুরে ১টি",
    "১+০+১": "সকালে ১টি ও রাতে ১টি",
    "১+০+০": "সকালে ১টি",
    "০+০+১": "রাতে ১টি",
    "১+১+১": "সকাল, দুপুর ও রাতে ১টি করে",
    "০+১+০": "দুপুরে ১টি",
}

_BN_DIGIT_TR = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def verify_and_ground_medicine(raw_name: str) -> dict[str, Any]:
    """Fuzzy-match an OCR'd medicine string against the Bangladesh DGDA/MedEx catalog."""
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


def _dosage_to_bangla(dosage: str) -> str:
    clean = " ".join(str(dosage or "").strip().split())
    if clean in _DOSAGE_TO_SPOKEN:
        return _DOSAGE_TO_SPOKEN[clean]
    ascii_d = clean.translate(_BN_DIGIT_TR)
    if ascii_d in _DOSAGE_TO_SPOKEN:
        return _DOSAGE_TO_SPOKEN[ascii_d]
    return clean


def schedule_to_spoken_bangla(medicines: list[dict[str, Any]]) -> str:
    """Convert structured prescription medicine items into clear spoken Bangladeshi Bangla."""
    if not medicines:
        return "কোনো ওষুধের তালিকা পাওয়া যায়নি। ডাক্তারের পরামর্শ অনুযায়ী ওষুধ খাবেন।"
    lines: list[str] = []
    for idx, item in enumerate(medicines, 1):
        brand = str(item.get("brand") or item.get("name") or "").strip()
        strength = str(item.get("strength") or "").strip()
        dosage = _dosage_to_bangla(str(item.get("dosage") or "").strip())
        timing = str(item.get("timing") or "").strip()
        duration = str(item.get("duration") or "").strip()
        name_part = f"{brand} {strength}".strip()
        segs = [s for s in (f"{idx} নম্বর ওষুধ {name_part}", dosage, timing, duration) if s]
        lines.append(" — ".join(segs) + "।")
    lines.append("ডাক্তারের পরামর্শ অনুযায়ী ওষুধ খাবেন।")
    return " ".join(lines)
