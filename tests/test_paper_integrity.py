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
        out, i = [], 0
        while i < len(line):
            if line[i] == "\\" and i + 1 < len(line):
                out.extend((line[i], line[i + 1]))
                i += 2
                continue
            if line[i] == "%":
                break
            out.append(line[i])
            i += 1
        cleaned.append("".join(out))
    return "\n".join(cleaned)


def _check_balanced_braces(text: str, source_label: str) -> list[str]:
    errors, depth, i = [], 0, 0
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

    def test_all_cite_keys_resolved_in_references_bib(self) -> None:
        bib_text = (PAPER_DIR / "references.bib").read_text(encoding="ascii")
        self.assertEqual(_check_balanced_braces(bib_text, "paper/references.bib"), [])
        keys = [k for et, k in _BIB_ENTRY_RE.findall(bib_text) if et.lower() not in {"comment", "preamble", "string"}]
        self.assertGreaterEqual(len(keys), 10)
        self.assertEqual([k for k, cnt in Counter(keys).items() if cnt > 1], [])
        bib_set, cited, missing = set(keys), [], []
        for tex in self._all_tex_files():
            body, rel = _strip_latex_comments(tex.read_text(encoding="ascii")), str(tex.relative_to(REPO_ROOT))
            for m in _CITE_RE.finditer(body):
                for raw in m.group(1).split(","):
                    k = raw.strip()
                    if k:
                        cited.append((rel, k))
                        if k not in bib_set:
                            missing.append(f"{rel}: \\cite{{{k}}}")
        self.assertGreaterEqual(len(cited), 10)
        self.assertEqual(missing, [])

    def test_all_ref_and_pageref_labels_resolved(self) -> None:
        labels: dict[str, list[str]] = {}
        refs, missing_in = [], []
        for tex in self._all_tex_files():
            body, rel = _strip_latex_comments(tex.read_text(encoding="ascii")), str(tex.relative_to(REPO_ROOT))
            for m in _LABEL_RE.finditer(body):
                labels.setdefault(m.group(1).strip(), []).append(rel)
            for m in _REF_RE.finditer(body):
                refs.append((rel, m.group(0), m.group(1).strip()))
            for m in _INPUT_RE.finditer(body):
                t = m.group(1).strip()
                if not (PAPER_DIR / (t if t.endswith(".tex") else f"{t}.tex")).is_file():
                    missing_in.append(f"{rel}: \\input{{{t}}}")
        self.assertEqual({k: v for k, v in labels.items() if len(v) > 1}, {})
        self.assertEqual(missing_in, [])
        self.assertGreaterEqual(len(refs), 5)
        self.assertEqual([f"{r}: {c}" for r, c, k in refs if k not in labels], [])

    def test_all_shobdo_macros_defined_without_placeholders_or_hardcoded_percentages(self) -> None:
        defined = dict(_MACRO_DEF_RE.findall(_strip_latex_comments((PAPER_DIR / "generated" / "macros.tex").read_text(encoding="ascii"))))
        v35_mp = PAPER_DIR / "generated" / "tables" / "v35_macros.tex"
        if v35_mp.is_file():
            defined.update(_MACRO_DEF_RE.findall(_strip_latex_comments(v35_mp.read_text(encoding="ascii"))))
        self.assertGreaterEqual(len(defined), 25)
        self.assertEqual({k: v for k, v in defined.items() if not v.strip() or _BAD_MACRO_VAL_RE.search(v)}, {})
        undef, pcts = [], []
        for tex in [PAPER_DIR / "shobdo_paper.tex", *sorted((PAPER_DIR / "sections").glob("*.tex"))]:
            raw, rel = tex.read_text(encoding="ascii"), str(tex.relative_to(REPO_ROOT))
            for nm in _MACRO_USE_RE.findall(_strip_latex_comments(raw)):
                if nm not in defined:
                    undef.append(f"{rel}: \\{nm}")
            for ln, line in enumerate(raw.splitlines(), 1):
                if not line.lstrip().startswith("%"):
                    pcts.extend(f"{rel}:{ln}: {m.group(0)!r}" for m in _HARDCODED_PCT_RE.finditer(line))
        self.assertEqual((undef, pcts), ([], []))

    def test_paper_tex_and_bib_files_pure_ascii(self) -> None:
        files = [*self._all_tex_files(), *sorted(PAPER_DIR.rglob("*.bib"))]
        self.assertGreaterEqual(len(files), 12)
        for p in files:
            p.read_bytes().decode("ascii")

    def test_balanced_latex_environments_and_braces(self) -> None:
        tex_files = self._all_tex_files()
        self.assertGreaterEqual(len(tex_files), 10)
        errors: list[str] = []
        for tex in tex_files:
            rel, body = str(tex.relative_to(REPO_ROOT)), _strip_latex_comments(tex.read_text(encoding="ascii"))
            errors.extend(_check_balanced_braces(body, rel))
            stack: list[str] = []
            for kind, env in _ENV_RE.findall(body):
                if kind == "begin":
                    stack.append(env)
                elif not stack:
                    errors.append(f"{rel}: unexpected \\end{{{env}}}")
                else:
                    top = stack.pop()
                    if top != env:
                        errors.append(f"{rel}: mismatched \\begin{{{top}}} vs \\end{{{env}}}")
            if stack:
                errors.append(f"{rel}: unclosed environments {stack}")
        self.assertEqual(errors, [])

    def test_all_docs_charts_svg_valid_xml_and_clean(self) -> None:
        svg_files = sorted(CHARTS_DIR.glob("*.svg"))
        self.assertGreaterEqual(len(svg_files), 6)
        issues: list[str] = []
        for sp in svg_files:
            rel = str(sp.relative_to(REPO_ROOT))
            try:
                root = ET.fromstring(sp.read_text(encoding="utf-8"))
            except ET.ParseError as exc:
                issues.append(f"{rel}: invalid XML ({exc})")
                continue
            if not root.tag.endswith("svg"):
                issues.append(f"{rel}: root {root.tag!r}")
            for elem in root.iter():
                for txt in (elem.text, elem.tail):
                    if txt and _BAD_SVG_TEXT_RE.search(txt):
                        issues.append(f"{rel}: bad text {txt.strip()!r}")
                for ak, av in elem.attrib.items():
                    if re.search(r"\b(?:NaN|undefined|Infinity)\b", av, re.IGNORECASE):
                        issues.append(f"{rel}: bad {ak}={av!r}")
                    if ak in {"width", "height"}:
                        try:
                            if float(av) < 0:
                                issues.append(f"{rel}: negative {ak}={av!r}")
                        except ValueError:
                            pass
        self.assertEqual(issues, [])

    def test_generated_macros_and_autoresearch_ledger_consistency(self) -> None:
        macros = dict(_MACRO_DEF_RE.findall((PAPER_DIR / "generated" / "macros.tex").read_text(encoding="ascii")))
        for k, exp in (("ShobdoEarSizeMb", "23.31 MB"), ("ShobdoEarChunkMs", "8.66 ms"), ("ShobdoReadTotalMb", "7.01 MB"),
                       ("ShobdoReadUiCer", "1.58\\%"), ("ShobdoReadPrintedCer", "1.81\\%"), ("ShobdoReadHandwrittenCer", "6.86\\%"),
                       ("ShobdoVoiceVTwoSafeIntEightMb", "8.82 MB"), ("ShobdoVoiceVTwoLitePer", "6.02\\%"),
                       ("ShobdoVoiceVTwoProPer", "5.00\\%"), ("ShobdoSenseVashantorRegionAcc", "86.10\\%"),
                       ("ShobdoSenseVTwoLoopTwoRegAcc", "86.64\\%")):
            self.assertEqual(macros.get(k), exp)

        with RESULTS_TSV.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        c = Counter(row["status"] for row in rows)
        self.assertTrue(len(rows) >= 12 and c["BASELINE"] >= 2 and c["KEEP"] >= 7 and c["DISCARD"] >= 3)
        exp_sum = f"{len(rows)} AutoResearch experiments ({c['BASELINE']} \\texttt{{BASELINE}}, {c['KEEP']} \\texttt{{KEEP}}, {c['DISCARD']} \\texttt{{DISCARD}})"
        self.assertIn(exp_sum, (PAPER_DIR / "shobdo_paper.tex").read_text(encoding="utf-8"))

    def test_linguistic_anatomy_table_and_macros_integrity(self) -> None:
        anat_path = REPO_ROOT / "results" / "telemetry" / "bangla_error_anatomy_v1.json"
        tab_text = (PAPER_DIR / "generated" / "tables" / "tab_linguistic_anatomy.tex").read_bytes().decode("ascii")
        self.assertNotIn("\u2014", tab_text)
        m = re.search(r"\\begin\{tabular\}\{([^}]+)\}", tab_text)
        self.assertIsNotNone(m)
        self.assertEqual(len(re.sub(r"[^lcrp]", "", m.group(1))), 4)

        data_rows = []
        for raw_line in _strip_latex_comments(tab_text).splitlines():
            line = raw_line.strip()
            if line and line.endswith("\\\\"):
                self.assertEqual(len(re.split(r"(?<!\\)&", line[:-2])), 4)
                data_rows.append(line)
        self.assertEqual(len(data_rows), 11)

        anat = json.loads(anat_path.read_text(encoding="utf-8"))
        ranking = anat["vulnerability_ranking"]
        self.assertEqual(len(ranking), 9)
        for item, row in zip(ranking, data_rows[1:10]):
            self.assertTrue(item["label"] in row and f"& {item['edits']} & {item['share_pct']:.2f}\\% &" in row)
        self.assertIn(f"& {anat['aggregate']['total_edits']} & 100.00\\% &", data_rows[10])

        macros = dict(_MACRO_DEF_RE.findall((PAPER_DIR / "generated" / "macros.tex").read_text(encoding="ascii")))
        ling_macros = {k: v for k, v in macros.items() if k.startswith("ShobdoLing")}
        self.assertGreaterEqual(len(ling_macros), 8)
        hl, sh = anat["headline"], anat["aggregate"]["class_shares_pct"]
        for k, exp in (
            ("ShobdoLingPairs", str(hl["total_primary_pairs"])), ("ShobdoLingRefChars", f"{int(hl['total_ref_chars']):,}"),
            ("ShobdoLingEdits", str(hl["total_edits"])), ("ShobdoLingSampleCer", f"{hl['aggregate_sample_cer_pct']:.2f}\\%"),
            ("ShobdoLingGraphemeGer", f"{hl['aggregate_grapheme_error_rate_pct']:.2f}\\%"),
            ("ShobdoLingMatraShare", f"{sh['matra_vowel_sign']:.2f}\\%"), ("ShobdoLingConjunctShare", f"{sh['virama_conjunct']:.2f}\\%"),
            ("ShobdoLingNuktaShare", f"{sh['nukta_flap_retroflex']:.2f}\\%"), ("ShobdoLingConjunctAcc", f"{hl['aggregate_conjunct_acc_pct']:.2f}\\%"),
            ("ShobdoLingHandwrittenConjDrop", f"{anat['per_split']['read_bn_htrd_handwritten']['conjunct_stats']['conjunct_penalty_pp']:.2f} pp"),
            ("ShobdoLingVoiceFlapPro", f"{hl['hardest_voice_contrast_pro_pct']:.2f}\\%"),
            ("ShobdoLingVoiceFlapWhisper", f"{hl['hardest_voice_contrast_whisper_pct']:.2f}\\%"),
            ("ShobdoLingHardDialectCer", f"{hl['hardest_dialect_bn_cer_pct']:.2f}\\%"),
            ("ShobdoLingEasyDialectCer", f"{hl['easiest_dialect_bn_cer_pct']:.2f}\\%"),
        ):
            self.assertEqual(ling_macros.get(k), exp, k)

        sec06 = (PAPER_DIR / "sections" / "06_bench_interp.tex").read_text(encoding="ascii")
        for tok in ("\\subsection{Bengali Linguistic Error Anatomy}", "\\input{generated/tables/tab_linguistic_anatomy}", "Table~\\ref{tab:linguistic_anatomy}"):
            self.assertIn(tok, sec06)
        used = set(_MACRO_USE_RE.findall(_strip_latex_comments(sec06)))
        self.assertEqual(sorted(k for k in ling_macros if k not in used), [])
        ling_sub = sec06.split("\\subsection{Bengali Linguistic Error Anatomy}", 1)[1]
        self.assertEqual(_HARDCODED_PCT_RE.findall(ling_sub), [])
        self.assertEqual(re.findall(r"(?<![A-Za-z0-9\\])\d+\.\d+", re.sub(r"\bv\d+\.\d+\b", "", ling_sub)), [])


if __name__ == "__main__":
    unittest.main()
