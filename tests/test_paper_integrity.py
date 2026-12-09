"""End-to-end integrity tests for the LaTeX manuscript, bibliography, macros, and SVG charts."""

from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path
import re
import unittest
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = REPO_ROOT / "paper"
CHARTS_DIR = REPO_ROOT / "docs" / "charts"
RESULTS_TSV = REPO_ROOT / "autoresearch" / "results.tsv"

_BIB_ENTRY_RE = re.compile(r"@([A-Za-z]+)\s*\{\s*([^,\s]+)\s*,")
_CITE_RE = re.compile(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}")
_LABEL_RE = re.compile(r"\\label\{([^}]+)\}")
_REF_RE = re.compile(r"\\(?:page|eq)?ref\{([^}]+)\}")
_INPUT_RE = re.compile(r"\\input\{([^}]+)\}")
_MACRO_DEF_RE = re.compile(r"\\newcommand\{\\(Shobdo[A-Za-z0-9]+)\}\{([^}]*)\}")
_MACRO_USE_RE = re.compile(r"\\(Shobdo[A-Za-z0-9]+)\b")
_ENV_RE = re.compile(r"\\(begin|end)\{([A-Za-z0-9*]+)\}")
_BAD_MACRO_VAL_RE = re.compile(r"(?:n/a|\bpending\b|\bnan\b|\bundefined\b)", re.IGNORECASE)
_HARDCODED_PCT_RE = re.compile(r"(?<![A-Za-z\\])\b\d+(?:\.\d+)?\s*\\%")
_BAD_SVG_TEXT_RE = re.compile(r"(?:\bNaN\b|\bundefined\b|\bInfinity\b|\bn/a\b|\bpending\b)", re.IGNORECASE)


def _strip_latex_comments(text: str) -> str:
    cleaned: list[str] = []
    for line in text.splitlines():
        out: list[str] = []
        i = 0
        while i < len(line):
            ch = line[i]
            if ch == "\\" and i + 1 < len(line):
                out.append(ch)
                out.append(line[i + 1])
                i += 2
                continue
            if ch == "%":
                break
            out.append(ch)
            i += 1
        cleaned.append("".join(out))
    return "\n".join(cleaned)


def _check_balanced_braces(text: str, source_label: str) -> list[str]:
    errors: list[str] = []
    depth = 0
    i = 0
    while i < len(text):
        if text[i] == "\\" and i + 1 < len(text):
            i += 2
            continue
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth < 0:
                errors.append(f"Unmatched '}}' in {source_label}")
                depth = 0
        i += 1
    if depth != 0:
        errors.append(f"Unclosed '{{' (depth={depth}) in {source_label}")
    return errors


class TestPaperIntegrity(unittest.TestCase):
    def _all_tex_files(self) -> list[Path]:
        return sorted(PAPER_DIR.rglob("*.tex"))

    def _authored_tex_files(self) -> list[Path]:
        return [PAPER_DIR / "shobdo_paper.tex", *sorted((PAPER_DIR / "sections").glob("*.tex"))]

    def test_all_cite_keys_resolved_in_references_bib(self) -> None:
        bib_path = PAPER_DIR / "references.bib"
        self.assertTrue(bib_path.is_file(), f"Missing {bib_path}")
        bib_text = bib_path.read_text(encoding="ascii")

        brace_errors = _check_balanced_braces(bib_text, "paper/references.bib")
        self.assertEqual(brace_errors, [], f"Unbalanced braces in references.bib: {brace_errors}")

        entries = _BIB_ENTRY_RE.findall(bib_text)
        keys = [k for entry_type, k in entries if entry_type.lower() not in {"comment", "preamble", "string"}]
        self.assertGreaterEqual(len(keys), 10, "Expected >=10 BibTeX entries in paper/references.bib")

        dups = [k for k, cnt in Counter(keys).items() if cnt > 1]
        self.assertEqual(dups, [], f"Duplicate BibTeX keys in paper/references.bib: {dups}")
        bib_key_set = set(keys)

        cited_keys: list[tuple[str, str]] = []
        missing: list[str] = []
        for tex_path in self._all_tex_files():
            body = _strip_latex_comments(tex_path.read_text(encoding="ascii"))
            rel = str(tex_path.relative_to(REPO_ROOT))
            for match in _CITE_RE.finditer(body):
                for raw_key in match.group(1).split(","):
                    key = raw_key.strip()
                    if not key:
                        continue
                    cited_keys.append((rel, key))
                    if key not in bib_key_set:
                        missing.append(f"{rel}: \\cite{{{key}}}")

        self.assertGreaterEqual(len(cited_keys), 10, "Expected >=10 citations across paper/")
        self.assertEqual(missing, [], f"Undefined \\cite keys: {missing}")

    def test_all_ref_and_pageref_labels_resolved(self) -> None:
        labels: dict[str, list[str]] = {}
        refs: list[tuple[str, str, str]] = []
        missing_inputs: list[str] = []

        for tex_path in self._all_tex_files():
            body = _strip_latex_comments(tex_path.read_text(encoding="ascii"))
            rel = str(tex_path.relative_to(REPO_ROOT))
            for match in _LABEL_RE.finditer(body):
                labels.setdefault(match.group(1).strip(), []).append(rel)
            for match in _REF_RE.finditer(body):
                refs.append((rel, match.group(0), match.group(1).strip()))
            for match in _INPUT_RE.finditer(body):
                target = match.group(1).strip()
                resolved = PAPER_DIR / (target if target.endswith(".tex") else f"{target}.tex")
                if not resolved.is_file():
                    missing_inputs.append(f"{rel}: \\input{{{target}}}")

        dup_labels = {k: v for k, v in labels.items() if len(v) > 1}
        self.assertEqual(dup_labels, {}, f"Duplicate \\label definitions: {dup_labels}")
        self.assertEqual(missing_inputs, [], f"Unresolved \\input paths: {missing_inputs}")

        unresolved = [f"{rel}: {cmd}" for rel, cmd, key in refs if key not in labels]
        self.assertGreaterEqual(len(refs), 5, "Expected >=5 internal \\ref references")
        self.assertEqual(unresolved, [], f"Unresolved \\ref/\\pageref/\\eqref labels: {unresolved}")

    def test_all_shobdo_macros_defined_without_placeholders_or_hardcoded_percentages(self) -> None:
        macros_path = PAPER_DIR / "generated" / "macros.tex"
        self.assertTrue(macros_path.is_file(), f"Missing {macros_path}")
        macros_body = _strip_latex_comments(macros_path.read_text(encoding="ascii"))

        defined = dict(_MACRO_DEF_RE.findall(macros_body))
        self.assertGreaterEqual(len(defined), 25, "Expected generated \\Shobdo* macros in macros.tex")

        bad_values = {
            name: val
            for name, val in defined.items()
            if not val.strip() or _BAD_MACRO_VAL_RE.search(val)
        }
        self.assertEqual(bad_values, {}, f"Macros contain n/a, pending, or empty values: {bad_values}")

        undefined: list[str] = []
        hardcoded_pcts: list[str] = []
        for tex_path in self._authored_tex_files():
            rel = str(tex_path.relative_to(REPO_ROOT))
            raw = tex_path.read_text(encoding="ascii")
            body = _strip_latex_comments(raw)
            for name in _MACRO_USE_RE.findall(body):
                if name not in defined:
                    undefined.append(f"{rel}: \\{name}")
            for lineno, line in enumerate(raw.splitlines(), start=1):
                if line.lstrip().startswith("%"):
                    continue
                for m in _HARDCODED_PCT_RE.finditer(line):
                    hardcoded_pcts.append(f"{rel}:{lineno}: {m.group(0)!r}")

        self.assertEqual(undefined, [], f"Undefined \\Shobdo* macros: {undefined}")
        self.assertEqual(hardcoded_pcts, [], f"Hardcoded numeric percentages in prose: {hardcoded_pcts}")

    def test_paper_tex_and_bib_files_pure_ascii(self) -> None:
        files = [*self._all_tex_files(), *sorted(PAPER_DIR.rglob("*.bib"))]
        self.assertGreaterEqual(len(files), 12)
        non_ascii: list[str] = []
        for path in files:
            raw = path.read_bytes()
            try:
                raw.decode("ascii")
            except UnicodeDecodeError as exc:
                non_ascii.append(f"{path.relative_to(REPO_ROOT)}: {exc}")
        self.assertEqual(non_ascii, [], f"Non-ASCII bytes found in paper sources: {non_ascii}")

    def test_balanced_latex_environments_and_braces(self) -> None:
        tex_files = self._all_tex_files()
        self.assertGreaterEqual(len(tex_files), 10)
        errors: list[str] = []

        for tex_path in tex_files:
            rel = str(tex_path.relative_to(REPO_ROOT))
            body = _strip_latex_comments(tex_path.read_text(encoding="ascii"))
            errors.extend(_check_balanced_braces(body, rel))

            stack: list[str] = []
            for kind, env in _ENV_RE.findall(body):
                if kind == "begin":
                    stack.append(env)
                else:
                    if not stack:
                        errors.append(f"{rel}: unexpected \\end{{{env}}}")
                    else:
                        top = stack.pop()
                        if top != env:
                            errors.append(f"{rel}: mismatched \\begin{{{top}}} vs \\end{{{env}}}")
            if stack:
                errors.append(f"{rel}: unclosed environments {stack}")

        self.assertEqual(errors, [], f"LaTeX balance errors: {errors}")

    def test_all_docs_charts_svg_valid_xml_and_clean(self) -> None:
        svg_files = sorted(CHARTS_DIR.glob("*.svg"))
        self.assertGreaterEqual(len(svg_files), 6, f"Expected SVG charts in {CHARTS_DIR}")

        issues: list[str] = []
        for svg_path in svg_files:
            rel = str(svg_path.relative_to(REPO_ROOT))
            raw = svg_path.read_text(encoding="utf-8")
            try:
                root = ET.fromstring(raw)
            except ET.ParseError as exc:
                issues.append(f"{rel}: invalid XML ({exc})")
                continue
            if not root.tag.endswith("svg"):
                issues.append(f"{rel}: root element is {root.tag!r}, expected <svg>")

            for elem in root.iter():
                for text_piece in (elem.text, elem.tail):
                    if text_piece and _BAD_SVG_TEXT_RE.search(text_piece):
                        issues.append(f"{rel}: bad text token in {text_piece.strip()!r}")
                for attr_name, attr_val in elem.attrib.items():
                    if re.search(r"\b(?:NaN|undefined|Infinity)\b", attr_val, re.IGNORECASE):
                        issues.append(f"{rel}: bad attribute {attr_name}={attr_val!r}")
                    if attr_name in {"width", "height"}:
                        try:
                            if float(attr_val) < 0:
                                issues.append(f"{rel}: negative {attr_name}={attr_val!r}")
                        except ValueError:
                            pass

        self.assertEqual(issues, [], f"SVG integrity issues found: {issues}")

    def test_generated_macros_and_autoresearch_ledger_consistency(self) -> None:
        macros = dict(_MACRO_DEF_RE.findall((PAPER_DIR / "generated" / "macros.tex").read_text(encoding="ascii")))
        expected_macros = {
            "ShobdoEarSizeMb": "23.31 MB",
            "ShobdoEarChunkMs": "8.66 ms",
            "ShobdoReadTotalMb": "6.19 MB",
            "ShobdoReadUiCer": "1.57\\%",
            "ShobdoReadPrintedCer": "1.87\\%",
            "ShobdoReadHandwrittenCer": "16.02\\%",
            "ShobdoVoiceVTwoSafeIntEightMb": "9.13 MB",
            "ShobdoVoiceVTwoLitePer": "6.02\\%",
            "ShobdoVoiceVTwoProPer": "5.00\\%",
            "ShobdoSenseVashantorRegionAcc": "86.00\\%",
            "ShobdoSenseVTwoLoopTwoRegAcc": "85.73\\%",
        }
        for key, expected in expected_macros.items():
            self.assertEqual(macros.get(key), expected, f"Macro \\{key} drifted from expected {expected!r}")

        with RESULTS_TSV.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        counts = Counter(row["status"] for row in rows)
        self.assertGreaterEqual(len(rows), 12)
        self.assertGreaterEqual(counts["BASELINE"], 2)
        self.assertGreaterEqual(counts["KEEP"], 7)
        self.assertGreaterEqual(counts["DISCARD"], 3)
        paper_main = (PAPER_DIR / "shobdo_paper.tex").read_text(encoding="utf-8")
        expected_summary = (
            f"{len(rows)} AutoResearch experiments "
            f"({counts['BASELINE']} \\texttt{{BASELINE}}, "
            f"{counts['KEEP']} \\texttt{{KEEP}}, "
            f"{counts['DISCARD']} \\texttt{{DISCARD}})"
        )
        self.assertIn(expected_summary, paper_main, f"shobdo_paper.tex out of sync with results.tsv: expected {expected_summary!r}")

    def test_linguistic_anatomy_table_and_macros_integrity(self) -> None:
        anat_path = REPO_ROOT / "results" / "telemetry" / "bangla_error_anatomy_v1.json"
        tab_path = PAPER_DIR / "generated" / "tables" / "tab_linguistic_anatomy.tex"
        macros_path = PAPER_DIR / "generated" / "macros.tex"
        sec06_path = PAPER_DIR / "sections" / "06_bench_interp.tex"

        self.assertTrue(anat_path.is_file(), f"Missing {anat_path}")
        self.assertTrue(tab_path.is_file(), f"Missing {tab_path}")

        # Pure-ASCII and em-dash hygiene
        tab_raw = tab_path.read_bytes()
        tab_text = tab_raw.decode("ascii")
        self.assertNotIn("\u2014", tab_text)

        # Verify column specification and strict per-row column consistency
        spec_match = re.search(r"\\begin\{tabular\}\{([^}]+)\}", tab_text)
        self.assertIsNotNone(spec_match, "tab_linguistic_anatomy.tex missing \\begin{tabular}{...}")
        col_spec = re.sub(r"[^lcrp]", "", spec_match.group(1))
        expected_cols = len(col_spec)
        self.assertEqual(expected_cols, 4, f"Expected 4 columns in tab_linguistic_anatomy.tex, got {col_spec!r}")

        data_rows: list[str] = []
        for raw_line in _strip_latex_comments(tab_text).splitlines():
            line = raw_line.strip()
            if not line or not line.endswith("\\\\"):
                continue
            body_row = line[:-2]
            cells = re.split(r"(?<!\\)&", body_row)
            self.assertEqual(
                len(cells),
                expected_cols,
                f"Column count mismatch in tab_linguistic_anatomy.tex row: {line!r}",
            )
            data_rows.append(line)

        # Header + 9 linguistic classes + Total row = 11 tabular rows
        self.assertEqual(len(data_rows), 11, f"Expected header + 9 classes + total row, got {len(data_rows)}")

        # Cross-check live bangla_error_anatomy_v1.json values verbatim
        anat = json.loads(anat_path.read_text(encoding="utf-8"))
        ranking = anat["vulnerability_ranking"]
        self.assertEqual(len(ranking), 9)
        class_rows = data_rows[1:10]
        for item, row in zip(ranking, class_rows):
            self.assertIn(item["label"], row)
            self.assertIn(f"& {item['edits']} & {item['share_pct']:.2f}\\% &", row)

        total_row = data_rows[10]
        self.assertIn(f"& {anat['aggregate']['total_edits']} & 100.00\\% &", total_row)

        # Cross-check all \ShobdoLing* macros against live telemetry and ensure 100% are used in 06_bench_interp.tex
        macros = dict(_MACRO_DEF_RE.findall(macros_path.read_text(encoding="ascii")))
        ling_macros = {k: v for k, v in macros.items() if k.startswith("ShobdoLing")}
        self.assertGreaterEqual(len(ling_macros), 8)

        hl = anat["headline"]
        shares = anat["aggregate"]["class_shares_pct"]
        htrd_drop = anat["per_split"]["read_bn_htrd_handwritten"]["conjunct_stats"]["conjunct_penalty_pp"]
        expected_ling_macros = {
            "ShobdoLingPairs": str(hl["total_primary_pairs"]),
            "ShobdoLingRefChars": f"{int(hl['total_ref_chars']):,}",
            "ShobdoLingEdits": str(hl["total_edits"]),
            "ShobdoLingSampleCer": f"{hl['aggregate_sample_cer_pct']:.2f}\\%",
            "ShobdoLingGraphemeGer": f"{hl['aggregate_grapheme_error_rate_pct']:.2f}\\%",
            "ShobdoLingMatraShare": f"{shares['matra_vowel_sign']:.2f}\\%",
            "ShobdoLingConjunctShare": f"{shares['virama_conjunct']:.2f}\\%",
            "ShobdoLingNuktaShare": f"{shares['nukta_flap_retroflex']:.2f}\\%",
            "ShobdoLingConjunctAcc": f"{hl['aggregate_conjunct_acc_pct']:.2f}\\%",
            "ShobdoLingHandwrittenConjDrop": f"{htrd_drop:.2f} pp",
            "ShobdoLingVoiceFlapPro": f"{hl['hardest_voice_contrast_pro_pct']:.2f}\\%",
            "ShobdoLingVoiceFlapWhisper": f"{hl['hardest_voice_contrast_whisper_pct']:.2f}\\%",
            "ShobdoLingHardDialectCer": f"{hl['hardest_dialect_bn_cer_pct']:.2f}\\%",
            "ShobdoLingEasyDialectCer": f"{hl['easiest_dialect_bn_cer_pct']:.2f}\\%",
        }
        for key, expected in expected_ling_macros.items():
            self.assertEqual(ling_macros.get(key), expected, f"Macro \\{key} drifted from {expected!r}")

        sec06_text = sec06_path.read_text(encoding="ascii")
        self.assertIn("\\subsection{Bengali Linguistic Error Anatomy}", sec06_text)
        self.assertIn("\\input{generated/tables/tab_linguistic_anatomy}", sec06_text)
        self.assertIn("Table~\\ref{tab:linguistic_anatomy}", sec06_text)

        used_ling = set(_MACRO_USE_RE.findall(_strip_latex_comments(sec06_text)))
        unused_ling = sorted(k for k in ling_macros if k not in used_ling)
        self.assertEqual(unused_ling, [], f"Unused \\ShobdoLing* macros not cited in 06_bench_interp.tex: {unused_ling}")

        # Zero-manual-numbers check inside the linguistic anatomy subsection
        ling_sub = sec06_text.split("\\subsection{Bengali Linguistic Error Anatomy}", 1)[1]
        self.assertEqual(
            _HARDCODED_PCT_RE.findall(ling_sub),
            [],
            "Hardcoded percentage found in Bengali Linguistic Error Anatomy subsection",
        )
        # Disallow raw decimal metrics outside model version strings (e.g. v2.0, v2.1)
        ling_prose = re.sub(r"\bv\d+\.\d+\b", "", ling_sub)
        self.assertEqual(
            re.findall(r"(?<![A-Za-z0-9\\])\d+\.\d+", ling_prose),
            [],
            "Hardcoded decimal metric found in Bengali Linguistic Error Anatomy subsection",
        )


if __name__ == "__main__":
    unittest.main()
