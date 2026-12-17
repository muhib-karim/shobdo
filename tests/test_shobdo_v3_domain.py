"""Domain tests for expanded BD DGDA catalog, prescription grounding, and Shobdo v3 flagship notebook."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import subprocess
import sys
import unicodedata
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shobdo_v3.pharma_bd import (
    BD_MEDICINES,
    BD_MEDICINE_CATEGORIES,
    extract_and_ground_prescription,
    schedule_to_spoken_bangla,
    verify_and_ground_medicine,
)
from tests._helpers import EM_DASH, assert_all_numbers_finite

_PLACEHOLDER_RE = re.compile(r"\b(?:TODO|TBD|FIXME|pending)\b", flags=re.IGNORECASE)
_FORBIDDEN_LOCAL_PATHS = ("/home/ubuntu", "/Users/", "C:\\Users\\", "/root/")


class TestPharmaBdDomainCatalog(unittest.TestCase):
    def test_expanded_dgda_catalog_size_schema_and_uniqueness(self) -> None:
        self.assertGreaterEqual(len(BD_MEDICINES), 250)
        seen_pairs: set[tuple[str, str]] = set()
        for idx, item in enumerate(BD_MEDICINES):
            self.assertIsInstance(item, dict, f"Entry {idx} is not a dict")
            self.assertEqual(set(item.keys()), {"brand", "generic", "strength", "form"}, f"Bad keys at {idx}")
            for field, val in item.items():
                self.assertIsInstance(val, str, f"Non-str field {field} at {idx}")
                self.assertTrue(val.strip(), f"Empty field {field} at {idx}")
            pair = (item["brand"].lower(), item["strength"].lower())
            self.assertNotIn(pair, seen_pairs, f"Duplicate (brand, strength) pair: {pair}")
            seen_pairs.add(pair)

    def test_medicine_categories_and_core_staple_preservation(self) -> None:
        self.assertGreaterEqual(len(BD_MEDICINE_CATEGORIES), 100)
        for item in BD_MEDICINES:
            brand = item["brand"]
            self.assertIn(brand, BD_MEDICINE_CATEGORIES, f"Missing category for brand {brand!r}")
            self.assertTrue(isinstance(BD_MEDICINE_CATEGORIES[brand], str) and BD_MEDICINE_CATEGORIES[brand].strip())

        categories = set(BD_MEDICINE_CATEGORIES.values())
        for expected_domain in (
            "Cardiology / Hypertension",
            "Diabetes / Endocrinology",
            "GI / PPI / Antiemetics",
            "Antibiotics / Antivirals",
            "Respiratory / Asthma",
            "Pediatrics",
            "Dermatology",
            "Neurology / Psychiatry",
            "ENT / Ophthalmology",
            "Pain / Ortho / NSAIDs",
            "Urology / Renal",
            "Gynecology / Iron",
            "Vitamins / Minerals",
        ):
            self.assertIn(expected_domain, categories)

        catalog_brands = {item["brand"] for item in BD_MEDICINES}
        for core_brand in ("Napa", "Sergel", "Seclo", "Maxpro", "Orsaline-N", "Amdocal", "Comet", "Monas", "Azith"):
            self.assertIn(core_brand, catalog_brands)
            res = verify_and_ground_medicine(core_brand)
            self.assertTrue(res["matched"], f"Core brand {core_brand!r} failed grounding")
            self.assertEqual(res["entry"]["brand"], core_brand)

    def test_extract_and_ground_prescription_dict_json_text_and_empty(self) -> None:
        # 1. Structured dict with typo + unmatched drug
        dict_res = extract_and_ground_prescription({
            "doc_type": "prescription",
            "medicines": [
                {"brand": "Nappa", "dosage": "1+0+1", "timing": "খাওয়ার পর", "duration": "৫ দিন"},
                {"brand": "Seclo 20mg", "dosage": "1+0+0", "timing": "খাওয়ার আগে", "duration": "১৪ দিন"},
                {"brand": "ZxqFakeBrand999", "dosage": "0+0+1"},
            ],
        })
        assert_all_numbers_finite(dict_res)
        self.assertEqual(dict_res["status"], "ok")
        self.assertEqual(dict_res["source_format"], "dict")
        self.assertEqual(dict_res["total_items"], 3)
        self.assertEqual(dict_res["matched_count"], 2)
        self.assertEqual(dict_res["unmatched_count"], 1)
        self.assertAlmostEqual(dict_res["match_rate"], 0.6667, places=4)
        self.assertEqual([g["brand"] for g in dict_res["grounded"]], ["Napa", "Seclo"])
        self.assertEqual([u["raw_name"] for u in dict_res["unmatched"]], ["ZxqFakeBrand999"])
        self.assertIn("1 নম্বর ওষুধ Napa 500mg", dict_res["spoken_bangla"])
        self.assertIn("2 নম্বর ওষুধ Seclo 20mg", dict_res["spoken_bangla"])

        # 2. Single medicine dict & list of dicts
        single_res = extract_and_ground_prescription({"brand": "Maxpro", "dosage": "1+0+0"})
        self.assertEqual((single_res["total_items"], single_res["matched_count"]), (1, 1))
        self.assertEqual(single_res["grounded"][0]["brand"], "Maxpro")

        list_res = extract_and_ground_prescription([
            {"brand": "Amdocal", "dosage": "1+0+0"},
            {"brand": "Comet XR", "dosage": "0+0+1"},
        ])
        self.assertEqual((list_res["source_format"], list_res["total_items"], list_res["matched_count"]), ("list", 2, 2))

        # 3. JSON string (plain and markdown-fenced)
        json_payload = json.dumps({
            "doc_type": "prescription",
            "medicines": [
                {"brand": "Sergel", "strength": "20mg", "dosage": "1+0+0", "timing": "খাওয়ার আগে", "duration": "১৪ দিন"},
                {"brand": "Orsaline-N", "dosage": "1+0+1", "duration": "৩ দিন"},
            ],
        }, ensure_ascii=False)
        json_res = extract_and_ground_prescription(f"```json\n{json_payload}\n```")
        self.assertEqual(json_res["source_format"], "json_str")
        self.assertEqual((json_res["total_items"], json_res["matched_count"], json_res["match_rate"]), (2, 2, 1.0))
        self.assertEqual([g["brand"] for g in json_res["grounded"]], ["Sergel", "Orsaline-N"])

        # 4. Raw unstructured OCR text lines with header metadata and an unmatched line
        raw_text = "\n".join([
            "Rx",
            "Patient: Rahim Uddin",
            "Age: 42",
            f"1. Tab. Napa 500mg {EM_DASH} 1+0+1 {EM_DASH} খাওয়ার পর {EM_DASH} ৫ দিন",
            "2) Cap. Sergel 20mg 1+0+0 খাওয়ার আগে ১৪ দিন",
            "3. Tab. Monas 10mg 0+0+1 রাতে ঘুমানোর আগে ১ মাস",
            "4. UnknownCompoundXYZ 250mg 1+0+1",
        ])
        text_res = extract_and_ground_prescription(raw_text)
        assert_all_numbers_finite(text_res)
        self.assertEqual(text_res["source_format"], "text")
        self.assertEqual(text_res["total_items"], 4)
        self.assertEqual(text_res["matched_count"], 3)
        self.assertEqual(text_res["unmatched_count"], 1)
        self.assertAlmostEqual(text_res["match_rate"], 0.75, places=4)
        self.assertEqual([g["brand"] for g in text_res["grounded"]], ["Napa", "Sergel", "Monas"])
        self.assertEqual(text_res["grounded"][0]["dosage"], "1+0+1")
        self.assertEqual(text_res["grounded"][0]["timing"], unicodedata.normalize("NFC", "খাওয়ার পর"))
        self.assertEqual(text_res["grounded"][0]["duration"], "৫ দিন")
        self.assertEqual(text_res["grounded"][2]["timing"], unicodedata.normalize("NFC", "রাতে ঘুমানোর আগে"))
        self.assertEqual(text_res["unmatched"][0]["raw_name"], "UnknownCompoundXYZ 250mg")

        # 5. Strict min_confidence rejects fuzzy typo "Nappa"
        strict_res = extract_and_ground_prescription([{"brand": "Nappa", "dosage": "1+0+1"}], min_confidence=0.95)
        self.assertEqual((strict_res["matched_count"], strict_res["unmatched_count"]), (0, 1))

        # 6. Empty inputs
        expected_empty_spoken = unicodedata.normalize("NFC", schedule_to_spoken_bangla([]))
        for empty_val in ("", "   \n  ", {}, [], {"doc_type": "prescription", "medicines": []}):
            empty_res = extract_and_ground_prescription(empty_val)
            self.assertEqual(empty_res["total_items"], 0)
            self.assertEqual(empty_res["matched_count"], 0)
            self.assertEqual(empty_res["match_rate"], 0.0)
            self.assertEqual(empty_res["grounded"], [])
            self.assertEqual(empty_res["unmatched"], [])
            self.assertEqual(empty_res["spoken_bangla"], expected_empty_spoken)

    def test_zero_heavy_imports_on_pharma_bd(self) -> None:
        probe = (
            "import sys, shobdo_v3.pharma_bd as pb\n"
            "assert len(pb.BD_MEDICINES) >= 250\n"
            "assert len(pb.BD_MEDICINE_CATEGORIES) >= 100\n"
            "heavy = sorted({'torch', 'transformers', 'peft', 'qwen_tts', 'PIL', 'numpy', 'scipy', 'soundfile', 'onnxruntime'} & set(sys.modules))\n"
            "assert not heavy, f'Unexpected heavy imports: {heavy}'\n"
            "print('PHARMA_CLEAN')\n"
        )
        proc = subprocess.run([sys.executable, "-c", probe], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
        self.assertEqual((proc.returncode, proc.stdout.strip()), (0, "PHARMA_CLEAN"), proc.stderr)


class TestShobdoV3FlagshipNotebook(unittest.TestCase):
    def test_flagship_notebook_valid_nbformat_clean_and_complete(self) -> None:
        nb_path = REPO_ROOT / "notebooks" / "10_shobdo_v3_flagship_voice_doc_dictation.ipynb"
        self.assertTrue(nb_path.is_file(), f"Missing notebook: {nb_path}")
        raw = nb_path.read_text(encoding="utf-8")

        self.assertNotIn(EM_DASH, raw)
        self.assertIsNone(_PLACEHOLDER_RE.search(raw), "Placeholder found in notebook")
        for forbidden in _FORBIDDEN_LOCAL_PATHS:
            self.assertNotIn(forbidden, raw)

        blocked = [
            b.lower()
            for b in json.loads((REPO_ROOT / "data" / "provenance_registry.json").read_text(encoding="utf-8"))["blocked_sources"]
        ]
        raw_low = raw.lower()
        for blk in blocked:
            self.assertNotIn(blk, raw_low, f"Blocked provenance source {blk!r} found in notebook")

        nb = json.loads(raw)
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertEqual(nb.get("nbformat_minor"), 5)
        cells = nb.get("cells")
        self.assertIsInstance(cells, list)
        self.assertGreaterEqual(len(cells), 6)

        md_count = 0
        code_count = 0
        seen_ids: set[str] = set()
        for cell in cells:
            cid = cell.get("id")
            ctype = cell.get("cell_type")
            src = "".join(cell.get("source", [])) if isinstance(cell.get("source"), list) else str(cell.get("source", ""))
            self.assertTrue(isinstance(cid, str) and cid and cid not in seen_ids)
            seen_ids.add(cid)
            self.assertTrue(src.strip())
            if ctype == "markdown":
                md_count += 1
            elif ctype == "code":
                code_count += 1
                self.assertIsNone(cell.get("execution_count"))
                self.assertEqual(cell.get("outputs"), [])
                ast.parse(src, filename=f"{nb_path.name}:{cid}")
            else:
                self.fail(f"Unexpected cell_type: {ctype!r}")

        self.assertGreaterEqual(md_count, 3)
        self.assertGreaterEqual(code_count, 4)

        for required_symbol in (
            "ShobdoV3Engine",
            "HF_REPOS",
            "muhib-karim/shobdo-v3-asr",
            "muhib-karim/shobdo-v3-asr-mobile",
            "muhib-karim/shobdo-v3-doc",
            "muhib-karim/shobdo-v3-tts",
            "OfflineDictationPipeline",
            "postprocess_dictation_text",
            "extract_and_ground_prescription",
            "BD_MEDICINES",
            "BD_MEDICINE_CATEGORIES",
            "v3_results.tsv",
            "eval_metrics.json",
        ):
            self.assertIn(required_symbol, raw)


if __name__ == "__main__":
    unittest.main()
