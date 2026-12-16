"""Unit tests for the 100+ Case Bengali Linguistic, Orthographic & Edge-Pipeline Stress Suite."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import py_compile
import subprocess
import sys
import tempfile
import unittest

from eval.bangla_linguistic_stress_suite import (
    STRESS_CATEGORIES, SUITE_VERSION, run_conjuncts_and_phala, run_ear_bigram_lm_and_oov_rescoring,
    run_error_anatomy_exact_invariants, run_linguistic_stress_suite, run_nukta_nfc_nfd_invariance,
    run_repair_guard_hallucination_traps, run_schwa_deletion_and_vowel_harmony,
    run_sense_articulatory_frontend_10modes, run_south_asian_numbers_currency_dates,
    run_ssml_adversarial_and_prosody, run_unicode_control_zwj_adversarial, sanitize_finite,
)
from tests._helpers import EM_DASH, REPO_ROOT, strict_json_loads

SUITE_PATH = REPO_ROOT / "eval" / "bangla_linguistic_stress_suite.py"
TEST_PATH = Path(__file__).resolve()
EXPECTED_CATEGORIES = (
    "conjuncts_and_phala", "nukta_nfc_nfd_invariance", "schwa_deletion_and_vowel_harmony",
    "south_asian_numbers_currency_dates", "ssml_adversarial_and_prosody", "repair_guard_hallucination_traps",
    "ear_bigram_lm_and_oov_rescoring", "sense_articulatory_frontend_10modes",
    "unicode_control_zwj_adversarial", "error_anatomy_exact_invariants",
)
ALLOWED_IMPORT_ROOTS = frozenset(sys.stdlib_module_names | {"shobdo", "shobdo_voice", "shobdo_norm", "shobdo_ear", "shobdo_read", "shobdo_sense", "shobdo_interp"})


class TestBanglaLinguisticStressSuite(unittest.TestCase):
    def test_full_stress_suite_100_plus_cases_all_10_categories_pass(self) -> None:
        report = run_linguistic_stress_suite(REPO_ROOT)
        self.assertEqual((report["schema_version"], report["suite_version"], report["categories_total"], report["categories_passed"]), (1, SUITE_VERSION, 10, 10))
        self.assertTrue(report["all_passed"] and report["cases_total"] >= 100)
        self.assertEqual((STRESS_CATEGORIES, tuple(report["categories"].keys())), (EXPECTED_CATEGORIES, EXPECTED_CATEGORIES))
        self.assertEqual((report["cases_passed"], report["cases_failed"], report["cases_skipped"], report["pass_rate_pct"], report["advisories_count"], report["advisories"]),
                         (report["cases_total"], 0, 0, 100.0, 0, []))

        seen_ids, sum_cases = set(), 0
        for cat_key in EXPECTED_CATEGORIES:
            cat = report["categories"][cat_key]
            self.assertTrue(cat["passed"] and cat["total_cases"] >= 10)
            self.assertEqual((cat["passed_cases"], cat["failed_cases"], cat["skipped_cases"], cat["pass_rate_pct"], report["category_counts"][cat_key]),
                             (cat["total_cases"], 0, 0, 100.0, cat["total_cases"]))
            sum_cases += cat["total_cases"]
            for c in cat["cases"]:
                self.assertTrue(c["passed"] and not c["skipped"] and c["id"] not in seen_ids, f"{cat_key}::{c['id']}: {c['observed']}")
                seen_ids.add(c["id"])
        self.assertEqual(sum_cases, report["cases_total"])
        raw = json.dumps(report, ensure_ascii=False, allow_nan=False)
        self.assertNotIn(EM_DASH, raw)
        self.assertEqual(strict_json_loads(raw)["cases_total"], report["cases_total"])

    def test_determinism_across_repeated_runs(self) -> None:
        r1, r2 = run_linguistic_stress_suite(REPO_ROOT), run_linguistic_stress_suite(REPO_ROOT)
        for k in ("cases_total", "cases_passed", "category_counts", "advisories"):
            self.assertEqual(r1[k], r2[k])
        for cat_key in EXPECTED_CATEGORIES:
            self.assertEqual([(c["id"], c["passed"], c["skipped"]) for c in r1["categories"][cat_key]["cases"]],
                             [(c["id"], c["passed"], c["skipped"]) for c in r2["categories"][cat_key]["cases"]])

    def test_cli_json_returns_strict_finite_json_and_zero_exit(self) -> None:
        proc = subprocess.run([sys.executable, str(SUITE_PATH), "--json"], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(EM_DASH not in proc.stdout and EM_DASH not in proc.stderr)
        data = strict_json_loads(proc.stdout)
        self.assertTrue(data["all_passed"] and data["cases_total"] >= 100)
        self.assertEqual((data["cases_failed"], data["cases_skipped"], data["advisories_count"], data["advisories"], data["categories_total"], tuple(data["categories"].keys())),
                         (0, 0, 0, [], 10, EXPECTED_CATEGORIES))

    def test_cli_human_summary_and_external_cwd(self) -> None:
        proc_txt = subprocess.run([sys.executable, str(SUITE_PATH)], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
        self.assertEqual(proc_txt.returncode, 0, proc_txt.stderr)
        self.assertNotIn(EM_DASH, proc_txt.stdout)
        self.assertIn("Status: PASS", proc_txt.stdout)
        for cat_key in EXPECTED_CATEGORIES:
            self.assertIn(cat_key, proc_txt.stdout)

        proc_ext = subprocess.run([sys.executable, str(SUITE_PATH), "--json"], cwd=tempfile.gettempdir(), capture_output=True, text=True, check=False)
        self.assertEqual(proc_ext.returncode, 0, proc_ext.stderr)
        ext = strict_json_loads(proc_ext.stdout)
        self.assertTrue(ext["all_passed"] and ext["cases_total"] >= 100)

    def test_individual_category_runners_and_key_invariants(self) -> None:
        runners = (
            ("conjuncts_and_phala", lambda: run_conjuncts_and_phala(REPO_ROOT), "conj_3cons_kshma"),
            ("nukta_nfc_nfd_invariance", lambda: run_nukta_nfc_nfd_invariance(REPO_ROOT), "nukta_rra_phonology_v1_v2"),
            ("schwa_deletion_and_vowel_harmony", run_schwa_deletion_and_vowel_harmony, "minimal_pair_bari_vs_bari_flap"),
            ("south_asian_numbers_currency_dates", run_south_asian_numbers_currency_dates, "date_iso_2026_12_08"),
            ("ssml_adversarial_and_prosody", run_ssml_adversarial_and_prosody, "ssml_break_overflow_999999ms"),
            ("repair_guard_hallucination_traps", run_repair_guard_hallucination_traps, "guard_bypass_at_060_boundary"),
            ("ear_bigram_lm_and_oov_rescoring", lambda: run_ear_bigram_lm_and_oov_rescoring(REPO_ROOT), "lm_shipped_artifact_integrity"),
            ("sense_articulatory_frontend_10modes", lambda: run_sense_articulatory_frontend_10modes(REPO_ROOT), "sense_all_10_modes_encode_valid"),
            ("unicode_control_zwj_adversarial", lambda: run_unicode_control_zwj_adversarial(REPO_ROOT), "khanda_ta_coda_semantics"),
            ("error_anatomy_exact_invariants", run_error_anatomy_exact_invariants, "ea_nine_class_partition_exact_sum"),
        )
        for expected_cat, fn, required_case_id in runners:
            res = fn()
            self.assertEqual(res["category"], expected_cat)
            self.assertTrue(res["passed"])
            self.assertIn(required_case_id, {c["id"] for c in res["cases"]})

    def test_five_fixed_linguistic_bugs_are_hard_passes_without_advisories(self) -> None:
        report = run_linguistic_stress_suite(REPO_ROOT)
        by_id = {c["id"]: c for cat in report["categories"].values() for c in cat["cases"]}
        self.assertEqual(report["advisories_count"], 0)
        for cid in ("curr_taka_paisa_ascii", "percentages_fractions_and_negatives", "ordinals_tatsama_and_tomo",
                    "guard_latin_token_deletion_trap", "zwj_canonical_ya_phala_preserved", "rtl_bidi_override_resilience",
                    "zwsp_bom_nbsp_resilience", "combining_matra_kar_flood"):
            self.assertIn(cid, by_id)
            self.assertTrue(by_id[cid]["passed"])
            self.assertIsNone(by_id[cid]["advisory"])

    def test_sanitize_finite_strips_non_finite_floats(self) -> None:
        cleaned = sanitize_finite({"ok": 1.25, "nan": float("nan"), "pos_inf": float("inf"), "neg_inf": -float("inf"), "nested": [0.0, float("nan"), {"x": float("inf")}]})
        self.assertEqual((cleaned["ok"], cleaned["nan"], cleaned["pos_inf"], cleaned["neg_inf"], cleaned["nested"]),
                         (1.25, None, None, None, [0.0, None, {"x": None}]))
        strict_json_loads(json.dumps(cleaned, allow_nan=False))

    def test_zero_em_dashes_py_compile_and_zero_external_deps(self) -> None:
        for path in (SUITE_PATH, TEST_PATH):
            self.assertTrue(path.is_file())
            self.assertNotIn(EM_DASH, path.read_text(encoding="utf-8"))
            py_compile.compile(str(path), doraise=True)
        disallowed = [
            name for node in ast.walk(ast.parse(SUITE_PATH.read_text(encoding="utf-8")))
            for name in ([a.name for a in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            if name.split(".", 1)[0] not in ALLOWED_IMPORT_ROOTS
        ]
        self.assertEqual(disallowed, [])


if __name__ == "__main__":
    unittest.main()
