"""Comprehensive unit tests for Bangla Linguistic Error Anatomy & Phonological Diagnostics."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.reporting.charts.linguistic_anatomy import (  # noqa: E402
    LINGUISTIC_ANATOMY_CHART_NAMES,
    build_linguistic_anatomy_charts,
    check_linguistic_anatomy_charts,
    render_all_linguistic_anatomy_charts,
    render_bangla_linguistic_anatomy_svg,
)
from shobdo_interp.error_anatomy import (  # noqa: E402
    LINGUISTIC_CLASSES,
    align_bangla_sequences,
    analyze_corpus,
    build_bangla_error_anatomy_report,
    classify_bangla_edit,
    display_bangla_token,
    normalize_bangla_text,
    parse_dialect_output,
    segment_bangla_graphemes,
)

JSON_PATH = REPO_ROOT / "results" / "telemetry" / "bangla_error_anatomy_v1.json"
DOC_PATH = REPO_ROOT / "docs" / "BANGLA_LINGUISTIC_ERROR_ANATOMY.md"
SVG_NAME = LINGUISTIC_ANATOMY_CHART_NAMES[0]
SVG_PATH = REPO_ROOT / "docs" / "charts" / SVG_NAME

OWNED_SOURCE_FILES = (
    REPO_ROOT / "shobdo_interp" / "error_anatomy.py",
    REPO_ROOT / "scripts" / "run_bangla_error_anatomy.py",
    REPO_ROOT / "scripts" / "reporting" / "charts" / "linguistic_anatomy.py",
)

_BAD_TOKEN_RE = re.compile(r"(?:\bNaN\b|\bundefined\b|\bInfinity\b|\bn/a\b|\bpending\b)", re.IGNORECASE)


def _reference_levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


class TestBanglaNormalizationAndAlignment(unittest.TestCase):
    def test_nfc_and_nukta_composition_equivalence(self) -> None:
        # Unicode NFC leaves ড+়, ঢ+়, য+় decomposed; normalize_bangla_text composes them.
        decomposed = "হ\u09af\u09bcে গ\u09c7ছে ড\u09bc ঢ\u09bc ক\u09c7\u09be"
        composed = "হ\u09dfে গেছ\u09c7 \u09dc \u09dd কো"
        self.assertEqual(normalize_bangla_text(decomposed), normalize_bangla_text(composed))

        res = align_bangla_sequences(
            "সকালে furnish-এর জন্য tentative miss হ\u09af\u09bcে গেছে।",
            "সকালে furnish-এর জন্য tentative miss হ\u09dfে গেছে।",
        )
        self.assertEqual(res.distance, 0)
        self.assertEqual(res.cer_pct, 0.0)
        self.assertEqual(sum(res.class_counts.values()), 0)

    def test_grapheme_cluster_segmentation(self) -> None:
        self.assertEqual(segment_bangla_graphemes("মার্চ"), ["মা", "র্চ"])
        self.assertEqual(segment_bangla_graphemes("স্বাস্থ্য"), ["স্বা", "স্থ্য"])
        self.assertEqual(segment_bangla_graphemes("ক্ষ্মী"), ["ক্ষ্মী"])
        self.assertEqual(segment_bangla_graphemes("চাঁদ"), ["চাঁ", "দ"])
        self.assertEqual(segment_bangla_graphemes("র\u200d\u09cdযাব"), ["র\u200d্যা", "ব"])
        self.assertEqual(segment_bangla_graphemes("র\u200d\u09cdযাংক"), ["র\u200d্যাং", "ক"])
        self.assertEqual(segment_bangla_graphemes(""), [])

    def test_parse_dialect_output(self) -> None:
        reg, bn, en = parse_dialect_output("[Barishal] আমি আজ বাজারে যাবো | I will go today")
        self.assertEqual(reg, "Barishal")
        self.assertEqual(bn, "আমি আজ বাজারে যাবো")
        self.assertEqual(en, "I will go today")

        reg2, bn2, en2 = parse_dialect_output("আমি বাংলায় গান গাই")
        self.assertIsNone(reg2)
        self.assertEqual(bn2, "আমি বাংলায় গান গাই")
        self.assertEqual(en2, "")

    def test_alignment_edge_cases_and_exact_levenshtein_parity(self) -> None:
        # Empty strings
        r_empty = align_bangla_sequences("", "")
        self.assertEqual(r_empty.distance, 0)
        self.assertEqual(r_empty.cer_pct, 0.0)
        self.assertEqual(r_empty.ops, ())

        # Empty ref
        r_ins = align_bangla_sequences("", "বাংলা")
        self.assertEqual(r_ins.distance, 5)
        self.assertEqual(r_ins.insertions, 5)
        self.assertEqual(r_ins.cer_pct, 100.0)

        # Empty hyp
        r_del = align_bangla_sequences("বাংলা", "")
        self.assertEqual(r_del.distance, 5)
        self.assertEqual(r_del.deletions, 5)
        self.assertEqual(r_del.cer_pct, 100.0)

        # Exact minimal distance parity + full 9-class partition invariant
        pairs = [
            ("বিদ্যাজীবী", "বিদাজীবী"),
            ("মার্চ", "মা্চ"),
            ("নোবেল পুরস্কার", "নবিল পুরস্কার"),
            ("কাপ ভরা কফি", "কাবারা কখ"),
            ("হাইতিতে", "হাইটিটে"),
            ("delivery-এর", "deeliveery এর"),
        ]
        for ref, hyp in pairs:
            res = align_bangla_sequences(ref, hyp, unit="char")
            exact = _reference_levenshtein(res.ref_norm, res.hyp_norm)
            self.assertEqual(res.distance, exact, f"Distance mismatch on {ref!r} vs {hyp!r}")
            self.assertEqual(sum(res.class_counts.values()), res.distance)
            self.assertEqual(res.substitutions + res.deletions + res.insertions, res.distance)

        # Grapheme alignment mode
        gres = align_bangla_sequences("স্বাস্থ্য ও শিক্ষা", "সাস্থ্য ও শিক্ষা", unit="grapheme")
        self.assertEqual(gres.distance, 1)
        self.assertEqual(gres.class_counts["virama_conjunct"], 1)

        with self.assertRaises(ValueError):
            align_bangla_sequences("বাংলা", "বাংলা", unit="word")

    def test_all_nine_linguistic_classes_classified_accurately(self) -> None:
        cases = (
            # (ref, hyp, expected_class)
            ("মার্চ", "মা্চ", "virama_conjunct"),
            ("বিদ্যাজীবী", "বিদাজীবী", "virama_conjunct"),
            ("চিৎকার", "চিতকার", "virama_conjunct"),
            ("নোবেল", "নবিল", "matra_vowel_sign"),
            ("প্রতীক", "প্রতিক", "matra_vowel_sign"),
            ("ছুড়ে", "ছুরে", "nukta_flap_retroflex"),
            ("ঢামানে", "ধামানে", "nukta_flap_retroflex"),
            ("হাইতিতে", "হাইটিটে", "nukta_flap_retroflex"),
            ("ভেদ", "ভেড", "nukta_flap_retroflex"),
            ("ঘেঁষা", "ঘেষা", "nasal_chandrabindu"),
            ("পারমানবিক", "পারমাণবিক", "nasal_chandrabindu"),
            ("বচ্চনের", "বচ্চলের", "nasal_chandrabindu"),
            ("শল্য", "সল্য", "sibilant_merger"),
            ("খবর আসে", "খবর আছে", "sibilant_merger"),
            ("রোদ", "রোধ", "aspiration_voicing"),
            ("চর্মরোগ", "চর্মরোক", "aspiration_voicing"),
            ("ফুট", "ফুড", "aspiration_voicing"),
            ("জানি", "চানি", "aspiration_voicing"),
            ("delivery", "deeliveery", "latin_codeswitch"),
            ("অসংখ্য", "অsংখ্য", "latin_codeswitch"),
            ("একতৃতীয়াংশ", "এক তৃতীয়াংশ", "whitespace_punct"),
            ("হেল্প .", "হেল্প।", "whitespace_punct"),
            ("ঐতিহ্য", "এতিহ্য", "other_grapheme"),
            ("জার্মানি", "যার্মানি", "other_grapheme"),
        )
        for ref, hyp, expected in cases:
            res = align_bangla_sequences(ref, hyp)
            self.assertGreater(
                res.class_counts[expected],
                0,
                f"Expected {expected!r} for {ref!r} -> {hyp!r}, got {res.class_counts}",
            )

        self.assertEqual(display_bangla_token(" "), "<sp>")
        self.assertEqual(display_bangla_token("\u09c7"), "\u25cc\u09c7")
        with self.assertRaises(ValueError):
            classify_bangla_edit("EQ", "ক", "ক")

    def test_analyze_corpus_empty_and_mixed(self) -> None:
        empty = analyze_corpus([], name="empty")
        self.assertEqual(empty["n_pairs"], 0)
        self.assertEqual(empty["total_edits"], 0)
        self.assertEqual(empty["sample_cer_pct"], 0.0)

        sample = analyze_corpus([("মার্চ", "মা্চ"), ("নোবেল", "নবিল")], name="tiny")
        self.assertEqual(sample["n_pairs"], 2)
        self.assertEqual(sample["total_edits"], 3)
        self.assertEqual(sum(sample["class_counts"].values()), 3)
        self.assertEqual(sample["conjunct_stats"]["conjunct_ref_chars"], 3)


class TestTelemetryArtifactsAndCLIDeterminism(unittest.TestCase):
    def test_zero_em_dashes_in_sources_and_generated_outputs(self) -> None:
        for path in (*OWNED_SOURCE_FILES, JSON_PATH, DOC_PATH, SVG_PATH):
            self.assertTrue(path.is_file(), f"Missing owned file: {path}")
            raw = path.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", raw, f"Forbidden Unicode em-dash U+2014 found in {path}")

    def test_strict_json_schema_and_partition_invariants(self) -> None:
        raw = JSON_PATH.read_text(encoding="utf-8")

        def _reject_nan(val: str) -> None:
            raise ValueError(f"Non-finite JSON constant rejected: {val}")

        data = json.loads(raw, parse_constant=_reject_nan)
        self.assertEqual(data["schema_version"], 1)
        self.assertEqual(tuple(data["linguistic_taxonomy"].keys()), LINGUISTIC_CLASSES)
        self.assertEqual(len(data["input_provenance"]), 6)

        agg = data["aggregate"]
        self.assertGreater(agg["n_pairs"], 100)
        self.assertGreater(agg["total_edits"], 500)
        self.assertEqual(sum(agg["class_counts"].values()), agg["total_edits"])
        self.assertAlmostEqual(sum(agg["class_shares_pct"].values()), 100.0, delta=0.2)

        for split_id, blk in data["per_split"].items():
            self.assertEqual(
                sum(blk["class_counts"].values()),
                blk["total_edits"],
                f"Partition mismatch in split {split_id}",
            )
            if blk["total_edits"] > 0:
                self.assertAlmostEqual(sum(blk["class_shares_pct"].values()), 100.0, delta=0.25)

        # Verify Voice 6 contrasts and Sense 5 regions are populated from live telemetry
        vdiag = data["voice_phonological_diagnostics"]
        self.assertEqual(len(vdiag["contrasts"]), 6)
        self.assertEqual(vdiag["contrasts"][0]["contrast_id"], "retroflex_flap")
        self.assertEqual(vdiag["contrasts"][0]["whisper_pro_pct"], 0.0)

        sdiag = data["sense_dialect_diagnostics"]
        self.assertEqual(len(sdiag["by_region"]), 5)
        self.assertEqual(sdiag["by_region"][0]["region"], "Chittagong")
        self.assertEqual(sdiag["by_region"][-1]["region"], "Mymensingh")

        # Verify Markdown report embeds SVG, Mermaid diagram, and live top confusion example
        doc = DOC_PATH.read_text(encoding="utf-8")
        self.assertIn("charts/v2_bangla_linguistic_anatomy.svg", doc)
        self.assertIn("```mermaid", doc)
        self.assertIn(f"{agg['total_edits']}", doc)
        top_ex = agg["top_confusions"][0]["examples"][0]
        self.assertIn(top_ex, doc)

    def test_runner_cli_check_passes_and_detects_drift(self) -> None:
        res = subprocess.run(
            [sys.executable, "scripts/run_bangla_error_anatomy.py", "--check"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, f"--check failed:\n{res.stdout}\n{res.stderr}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_json = Path(tmp) / "anatomy.json"
            tmp_doc = Path(tmp) / "anatomy.md"
            w_res = subprocess.run(
                [
                    sys.executable,
                    "scripts/run_bangla_error_anatomy.py",
                    "--json-output",
                    str(tmp_json),
                    "--doc-output",
                    str(tmp_doc),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(w_res.returncode, 0, w_res.stderr)
            self.assertEqual(tmp_json.read_bytes(), JSON_PATH.read_bytes())
            self.assertEqual(tmp_doc.read_bytes(), DOC_PATH.read_bytes())

            # Tamper and verify --check detects drift
            tmp_doc.write_text("# tampered\n", encoding="utf-8")
            bad = subprocess.run(
                [
                    sys.executable,
                    "scripts/run_bangla_error_anatomy.py",
                    "--json-output",
                    str(tmp_json),
                    "--doc-output",
                    str(tmp_doc),
                    "--check",
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("Drift detected", bad.stderr)


class TestLinguisticAnatomySVGChart(unittest.TestCase):
    def test_svg_xml_well_formed_viewbox_and_no_forbidden_tokens(self) -> None:
        self.assertTrue(SVG_PATH.is_file(), f"Missing generated SVG: {SVG_PATH}")
        raw = SVG_PATH.read_text(encoding="utf-8")
        self.assertGreater(len(raw), 15000)
        self.assertNotIn("\u2014", raw)

        root = ET.fromstring(raw)
        self.assertTrue(root.tag.endswith("svg"))
        self.assertEqual(root.attrib.get("viewBox"), "0 0 1200 660")

        for elem in root.iter():
            for piece in (elem.text, elem.tail):
                if piece:
                    self.assertIsNone(_BAD_TOKEN_RE.search(piece), f"Bad SVG text: {piece!r}")
            for attr_name, attr_val in elem.attrib.items():
                self.assertIsNone(
                    re.search(r"\b(?:NaN|undefined|Infinity)\b", attr_val, re.IGNORECASE),
                    f"Bad numeric attribute {attr_name}={attr_val!r}",
                )
                if attr_name in {"width", "height"}:
                    try:
                        self.assertGreaterEqual(float(attr_val), 0.0)
                    except ValueError:
                        pass

    def test_svg_reflects_live_telemetry_and_responds_to_mutation(self) -> None:
        report = json.loads(JSON_PATH.read_text(encoding="utf-8"))
        svg = SVG_PATH.read_text(encoding="utf-8")

        hl = report["headline"]
        self.assertIn(f"{hl['total_primary_pairs']} PAIRS | {hl['total_edits']} EDITS", svg)
        self.assertIn("Noto Sans Bengali", svg)
        self.assertIn("Chittagong", svg)
        self.assertIn("Mymensingh", svg)
        self.assertIn("Wh 0%", svg)
        exs = [str(e) for e in (report["aggregate"]["top_confusions"][0].get("examples") or []) if str(e).strip()]
        short_exs = [e for e in exs if len(e) <= 22]
        chosen_ex = short_exs[0] if short_exs else exs[0]
        if len(chosen_ex) > 23:
            chosen_ex = chosen_ex[:20] + "..."
        top_ex_escaped = chosen_ex.replace("->", "-&gt;")
        self.assertIn(top_ex_escaped, svg)

        # Mutate in-memory report to prove 100% dynamic rendering (zero hardcoded telemetry)
        mut = copy.deepcopy(report)
        mut["headline"]["total_primary_pairs"] = 222
        mut["headline"]["total_edits"] = 999
        mut["headline"]["top_error_class_share_pct"] = 33.7
        mut["sense_dialect_diagnostics"]["by_region"][0]["bn_cer_pct"] = 27.9
        mut["voice_phonological_diagnostics"]["contrasts"][0]["pro_safe_int8_pct"] = 81.4

        rendered = render_bangla_linguistic_anatomy_svg(mut)
        ET.fromstring(rendered)
        self.assertNotIn("\u2014", rendered)
        self.assertIn("222 PAIRS | 999 EDITS", rendered)
        self.assertIn("33.7%", rendered)
        self.assertIn("27.9%", rendered)
        self.assertIn("81.4%", rendered)

    def test_svg_byte_for_byte_determinism_and_drift_check(self) -> None:
        report = build_bangla_error_anatomy_report(REPO_ROOT)
        tel = {"bangla_error_anatomy": report}
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            p1 = render_all_linguistic_anatomy_charts(tel, Path(tmp1), repo_root=REPO_ROOT)
            p2 = render_all_linguistic_anatomy_charts(tel, Path(tmp2), repo_root=REPO_ROOT)
            self.assertEqual(len(p1), 1)
            self.assertEqual(p1[0].read_bytes(), p2[0].read_bytes())
            self.assertEqual(p1[0].read_bytes(), SVG_PATH.read_bytes())
            self.assertEqual(check_linguistic_anatomy_charts(tel, Path(tmp1), repo_root=REPO_ROOT), [])

            p1[0].write_text("<svg/>", encoding="utf-8")
            drifts = check_linguistic_anatomy_charts(tel, Path(tmp1), repo_root=REPO_ROOT)
            self.assertEqual(len(drifts), 1)
            self.assertIn("Drift detected", drifts[0])

        built = build_linguistic_anatomy_charts(tel, repo_root=REPO_ROOT)
        self.assertEqual(built[SVG_NAME], SVG_PATH.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
