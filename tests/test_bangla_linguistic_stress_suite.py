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

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.bangla_linguistic_stress_suite import (  # noqa: E402
    STRESS_CATEGORIES,
    SUITE_VERSION,
    run_conjuncts_and_phala,
    run_ear_bigram_lm_and_oov_rescoring,
    run_error_anatomy_exact_invariants,
    run_linguistic_stress_suite,
    run_nukta_nfc_nfd_invariance,
    run_repair_guard_hallucination_traps,
    run_schwa_deletion_and_vowel_harmony,
    run_sense_articulatory_frontend_10modes,
    run_south_asian_numbers_currency_dates,
    run_ssml_adversarial_and_prosody,
    run_unicode_control_zwj_adversarial,
    sanitize_finite,
)

SUITE_PATH = REPO_ROOT / "eval" / "bangla_linguistic_stress_suite.py"
TEST_PATH = Path(__file__).resolve()
_EM_DASH = "\u2014"

EXPECTED_CATEGORIES: tuple[str, ...] = (
    "conjuncts_and_phala",
    "nukta_nfc_nfd_invariance",
    "schwa_deletion_and_vowel_harmony",
    "south_asian_numbers_currency_dates",
    "ssml_adversarial_and_prosody",
    "repair_guard_hallucination_traps",
    "ear_bigram_lm_and_oov_rescoring",
    "sense_articulatory_frontend_10modes",
    "unicode_control_zwj_adversarial",
    "error_anatomy_exact_invariants",
)

ALLOWED_IMPORT_ROOTS = frozenset(
    sys.stdlib_module_names
    | {
        "shobdo",
        "shobdo_voice",
        "shobdo_norm",
        "shobdo_ear",
        "shobdo_read",
        "shobdo_sense",
        "shobdo_interp",
    }
)


def _strict_json_loads(raw: str) -> dict:
    def _reject_const(tok: str) -> None:
        raise ValueError(f"Non-finite JSON constant rejected: {tok!r}")

    return json.loads(raw, parse_constant=_reject_const)


class TestBanglaLinguisticStressSuite(unittest.TestCase):
    def test_full_stress_suite_100_plus_cases_all_10_categories_pass(self) -> None:
        report = run_linguistic_stress_suite(REPO_ROOT)

        self.assertEqual(report["schema_version"], 1)
        self.assertEqual(report["suite_version"], SUITE_VERSION)
        self.assertTrue(report["all_passed"], f"Stress suite failed: {report['cases_failed']} failures")
        self.assertEqual(report["categories_total"], 10)
        self.assertEqual(report["categories_passed"], 10)
        self.assertEqual(STRESS_CATEGORIES, EXPECTED_CATEGORIES)
        self.assertEqual(tuple(report["categories"].keys()), EXPECTED_CATEGORIES)

        self.assertGreaterEqual(report["cases_total"], 100)
        self.assertEqual(report["cases_passed"], report["cases_total"])
        self.assertEqual(report["cases_failed"], 0)
        self.assertEqual(report["cases_skipped"], 0)
        self.assertEqual(report["pass_rate_pct"], 100.0)
        self.assertEqual(report["advisories_count"], 0, f"Unexpected open advisories: {report['advisories']}")
        self.assertEqual(report["advisories"], [])

        seen_ids: set[str] = set()
        sum_cases = 0
        for cat_key in EXPECTED_CATEGORIES:
            cat = report["categories"][cat_key]
            self.assertTrue(cat["passed"], f"Category {cat_key} failed")
            self.assertGreaterEqual(cat["total_cases"], 10, f"Category {cat_key} has <10 cases")
            self.assertEqual(cat["passed_cases"], cat["total_cases"])
            self.assertEqual(cat["failed_cases"], 0)
            self.assertEqual(cat["skipped_cases"], 0)
            self.assertEqual(cat["pass_rate_pct"], 100.0)
            self.assertEqual(report["category_counts"][cat_key], cat["total_cases"])
            sum_cases += cat["total_cases"]
            for c in cat["cases"]:
                self.assertTrue(c["passed"], f"Case {cat_key}::{c['id']} failed: {c['observed']}")
                self.assertFalse(c["skipped"], f"Case {cat_key}::{c['id']} was skipped")
                self.assertNotIn(c["id"], seen_ids, f"Duplicate case id: {c['id']}")
                seen_ids.add(c["id"])

        self.assertEqual(sum_cases, report["cases_total"])

        raw = json.dumps(report, ensure_ascii=False, allow_nan=False)
        self.assertNotIn(_EM_DASH, raw)
        parsed = _strict_json_loads(raw)
        self.assertEqual(parsed["cases_total"], report["cases_total"])

    def test_determinism_across_repeated_runs(self) -> None:
        r1 = run_linguistic_stress_suite(REPO_ROOT)
        r2 = run_linguistic_stress_suite(REPO_ROOT)

        self.assertEqual(r1["cases_total"], r2["cases_total"])
        self.assertEqual(r1["cases_passed"], r2["cases_passed"])
        self.assertEqual(r1["category_counts"], r2["category_counts"])
        self.assertEqual(r1["advisories"], r2["advisories"])
        for cat_key in EXPECTED_CATEGORIES:
            c1 = [(c["id"], c["passed"], c["skipped"]) for c in r1["categories"][cat_key]["cases"]]
            c2 = [(c["id"], c["passed"], c["skipped"]) for c in r2["categories"][cat_key]["cases"]]
            self.assertEqual(c1, c2, f"Non-deterministic outcome in category {cat_key}")

    def test_cli_json_returns_strict_finite_json_and_zero_exit(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(SUITE_PATH), "--json"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"CLI --json failed (rc={proc.returncode}):\n{proc.stderr}")
        self.assertNotIn(_EM_DASH, proc.stdout, "Forbidden em-dash U+2014 found in CLI --json output")
        self.assertNotIn(_EM_DASH, proc.stderr)

        data = _strict_json_loads(proc.stdout)
        self.assertTrue(data["all_passed"])
        self.assertGreaterEqual(data["cases_total"], 100)
        self.assertEqual(data["cases_failed"], 0)
        self.assertEqual(data["cases_skipped"], 0)
        self.assertEqual(data["advisories_count"], 0)
        self.assertEqual(data["advisories"], [])
        self.assertEqual(data["categories_total"], 10)
        self.assertEqual(tuple(data["categories"].keys()), EXPECTED_CATEGORIES)

    def test_cli_human_summary_and_external_cwd(self) -> None:
        proc_txt = subprocess.run(
            [sys.executable, str(SUITE_PATH)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_txt.returncode, 0, f"CLI summary failed:\n{proc_txt.stdout}\n{proc_txt.stderr}")
        self.assertNotIn(_EM_DASH, proc_txt.stdout)
        self.assertIn("Status: PASS", proc_txt.stdout)
        for cat_key in EXPECTED_CATEGORIES:
            self.assertIn(cat_key, proc_txt.stdout)

        # Running from outside repo root must still resolve web/models and pass 100%
        proc_ext = subprocess.run(
            [sys.executable, str(SUITE_PATH), "--json"],
            cwd=tempfile.gettempdir(),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_ext.returncode, 0, f"External-cwd CLI failed:\n{proc_ext.stderr}")
        ext_data = _strict_json_loads(proc_ext.stdout)
        self.assertTrue(ext_data["all_passed"])
        self.assertGreaterEqual(ext_data["cases_total"], 100)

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
            self.assertTrue(res["passed"], f"Runner {expected_cat} failed")
            case_ids = {c["id"] for c in res["cases"]}
            self.assertIn(required_case_id, case_ids, f"Missing anchor case {required_case_id} in {expected_cat}")

    def test_five_fixed_linguistic_bugs_are_hard_passes_without_advisories(self) -> None:
        report = run_linguistic_stress_suite(REPO_ROOT)
        by_id = {
            c["id"]: c
            for cat in report["categories"].values()
            for c in cat["cases"]
        }
        fixed_ids = (
            "curr_taka_paisa_ascii",
            "percentages_fractions_and_negatives",
            "ordinals_tatsama_and_tomo",
            "guard_latin_token_deletion_trap",
            "zwj_canonical_ya_phala_preserved",
            "rtl_bidi_override_resilience",
            "zwsp_bom_nbsp_resilience",
            "combining_matra_kar_flood",
        )
        self.assertEqual(report["advisories_count"], 0, f"Expected 0 open advisories, got: {report['advisories']}")
        for cid in fixed_ids:
            self.assertIn(cid, by_id, f"Missing fixed regression case {cid}")
            self.assertTrue(by_id[cid]["passed"], f"Fixed case {cid} failed: {by_id[cid]['observed']}")
            self.assertIsNone(by_id[cid]["advisory"], f"Fixed case {cid} still carries advisory: {by_id[cid]['advisory']}")

    def test_sanitize_finite_strips_non_finite_floats(self) -> None:
        dirty = {
            "ok": 1.25,
            "nan": float("nan"),
            "pos_inf": float("inf"),
            "neg_inf": -float("inf"),
            "nested": [0.0, float("nan"), {"x": float("inf")}],
        }
        cleaned = sanitize_finite(dirty)
        self.assertEqual(cleaned["ok"], 1.25)
        self.assertIsNone(cleaned["nan"])
        self.assertIsNone(cleaned["pos_inf"])
        self.assertIsNone(cleaned["neg_inf"])
        self.assertEqual(cleaned["nested"], [0.0, None, {"x": None}])
        raw = json.dumps(cleaned, allow_nan=False)
        _strict_json_loads(raw)

    def test_zero_em_dashes_py_compile_and_zero_external_deps(self) -> None:
        for path in (SUITE_PATH, TEST_PATH):
            self.assertTrue(path.is_file(), f"Missing owned file: {path}")
            src = path.read_text(encoding="utf-8")
            self.assertNotIn(_EM_DASH, src, f"Forbidden Unicode em-dash U+2014 found in {path}")
            py_compile.compile(str(path), doraise=True)

        # Verify eval/bangla_linguistic_stress_suite.py uses strictly stdlib + intra-repo Shobdo modules
        tree = ast.parse(SUITE_PATH.read_text(encoding="utf-8"))
        disallowed: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    if root not in ALLOWED_IMPORT_ROOTS:
                        disallowed.append(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".", 1)[0]
                if root not in ALLOWED_IMPORT_ROOTS:
                    disallowed.append(node.module)
        self.assertEqual(disallowed, [], f"Non-stdlib external imports found in stress suite: {disallowed}")


if __name__ == "__main__":
    unittest.main()
