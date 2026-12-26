"""Unit tests for paper LaTeX hygiene/macros, docs/SHOBDO_BENCH.md, and runnable offline examples."""
from __future__ import annotations

import json
import py_compile
import re
import subprocess
import sys
import unittest

from tests._helpers import REPO_ROOT

PAPER_DIR, EXAMPLES_DIR = REPO_ROOT / "paper", REPO_ROOT / "examples"
_MACRO_DEF_RE = re.compile(r"\\newcommand\{\\(Shobdo[A-Za-z0-9]+)\}")
_MACRO_USE_RE = re.compile(r"\\(Shobdo[A-Za-z0-9]+)\b")
_ENV_RE = re.compile(r"\\(begin|end)\{([A-Za-z0-9*]+)\}")


def _strip_latex_comments(text: str) -> str:
    cleaned_lines = []
    for line in text.splitlines():
        out, i = [], 0
        while i < len(line):
            if line[i] == "\\" and i + 1 < len(line):
                out.append(line[i:i + 2])
                i += 2
                continue
            if line[i] == "%":
                break
            out.append(line[i])
            i += 1
        cleaned_lines.append("".join(out))
    return "\n".join(cleaned_lines)


def _strip_math_and_ids(text: str) -> str:
    c = re.sub(r"\\begin\{equation\*?\}.*?\\end\{equation\*?\}", " ", text, flags=re.DOTALL)
    c = re.sub(r"(?<!\\)\$.*?(?<!\\)\$", " ", c, flags=re.DOTALL)
    return re.sub(r"\\(?:label|ref|eqref|cite|input|url)\{[^}]*\}", " ", c)


class TestExamplesAndPaper(unittest.TestCase):
    def test_all_paper_tex_files_are_pure_ascii(self) -> None:
        tex_files = sorted(PAPER_DIR.rglob("*.tex"))
        self.assertGreaterEqual(len(tex_files), 10)
        for p in tex_files:
            p.read_bytes().decode("ascii")

    def test_all_shobdo_macros_in_paper_are_defined(self) -> None:
        macros_path = PAPER_DIR / "generated" / "macros.tex"
        self.assertTrue(macros_path.is_file())
        defined = set(_MACRO_DEF_RE.findall(macros_path.read_text(encoding="ascii")))
        v35_macros_path = PAPER_DIR / "generated" / "tables" / "v35_macros.tex"
        if v35_macros_path.is_file():
            defined |= set(_MACRO_DEF_RE.findall(v35_macros_path.read_text(encoding="ascii")))
        self.assertGreaterEqual(len(defined), 20)
        targets = sorted((PAPER_DIR / "sections").glob("*.tex")) + [p for p in (PAPER_DIR / "shobdo_paper.tex", PAPER_DIR / "main.tex") if p.is_file()]
        self.assertGreaterEqual(len(targets), 9)
        undef = [f"{p.relative_to(REPO_ROOT)}: \\{n}" for p in targets for n in _MACRO_USE_RE.findall(_strip_latex_comments(p.read_text(encoding="ascii"))) if n not in defined]
        self.assertEqual(undef, [])

    def test_paper_sections_balanced_braces_environments_and_clean_escapes(self) -> None:
        from scripts.reporting.renderers.latex import lint_paper_sections
        sections = sorted((PAPER_DIR / "sections").glob("*.tex"))
        self.assertTrue(len(sections) >= 8 and lint_paper_sections(sections) == [])
        for p in [*sections, PAPER_DIR / "shobdo_paper.tex"]:
            body = _strip_latex_comments(p.read_text(encoding="ascii"))
            depth, i = 0, 0
            while i < len(body):
                if body[i] == "\\" and i + 1 < len(body):
                    i += 2
                    continue
                depth += 1 if body[i] == "{" else (-1 if body[i] == "}" else 0)
                self.assertGreaterEqual(depth, 0, p)
                i += 1
            self.assertEqual(depth, 0, p)
            stack = []
            for kind, env in _ENV_RE.findall(body):
                if kind == "begin":
                    stack.append(env)
                else:
                    self.assertTrue(stack and stack.pop() == env, p)
            self.assertEqual(stack, [], p)
        for sec in sections:
            raw = sec.read_text(encoding="ascii")
            for line in raw.splitlines():
                if not line.lstrip().startswith("%"):
                    self.assertEqual(re.findall(r"(?<!\\)%", line), [], sec)
            tm = _strip_math_and_ids(_strip_latex_comments(raw))
            self.assertTrue("<" not in tm and ">" not in tm and re.findall(r"(?<!\\)_", tm) == [], sec)

    def test_all_examples_compile_cleanly(self) -> None:
        ex_files = sorted(EXAMPLES_DIR.glob("*.py"))
        self.assertTrue({"speech_to_speech_offline.py", "ocr_to_speech_offline.py", "autoresearch_quickstart.py"}.issubset({p.name for p in ex_files}))
        for p in ex_files:
            py_compile.compile(str(p), doraise=True)

    def test_speech_to_speech_offline_dry_run_exits_zero(self) -> None:
        s = EXAMPLES_DIR / "speech_to_speech_offline.py"
        r1 = subprocess.run([sys.executable, str(s), "--dry-run"], cwd=REPO_ROOT, capture_output=True, text=True)
        self.assertTrue(r1.returncode == 0 and "DRY-RUN OK" in r1.stdout, r1.stderr)
        r2 = subprocess.run([sys.executable, str(s), "--dry-run", "--mode", "auto", "--voice", "bd_female", "--json"], cwd=REPO_ROOT, capture_output=True, text=True)
        self.assertEqual(r2.returncode, 0, r2.stderr)
        d = json.loads(r2.stdout)
        self.assertTrue(d["dry_run"] and d["routing_passed"] == d["routing_total"] and d["sample_rate"] == 24000 and d["phoneme_count"] > 0)

    def test_ocr_to_speech_offline_dry_run_exits_zero(self) -> None:
        s = EXAMPLES_DIR / "ocr_to_speech_offline.py"
        r1 = subprocess.run([sys.executable, str(s), "--dry-run"], cwd=REPO_ROOT, capture_output=True, text=True)
        self.assertTrue(r1.returncode == 0 and "DRY-RUN OK" in r1.stdout, r1.stderr)
        r2 = subprocess.run([sys.executable, str(s), "--dry-run", "--voice", "in_male", "--json"], cwd=REPO_ROOT, capture_output=True, text=True)
        self.assertEqual(r2.returncode, 0, r2.stderr)
        d = json.loads(r2.stdout)
        self.assertTrue(d["dry_run"] and d["security_16mp_cap_verified"] and d["high_conf_bypass_verified"] and d["low_conf_and_nfc_repair_verified"] and d["sample_rate"] == 24000 and d["phoneme_count"] > 0)

    def test_autoresearch_quickstart_cli_and_json_exit_zero(self) -> None:
        from scripts.autoresearch_ledger import best_by_track, load_results
        s = EXAMPLES_DIR / "autoresearch_quickstart.py"
        r1 = subprocess.run([sys.executable, str(s)], cwd=REPO_ROOT, capture_output=True, text=True)
        self.assertEqual(r1.returncode, 0, r1.stderr)
        for tok in (best_by_track(load_results())["ear"].exp_id, "EXP-EAR-001", "EXP-VOICE-001"):
            self.assertIn(tok, r1.stdout)
        r2 = subprocess.run([sys.executable, str(s), "--json"], cwd=REPO_ROOT, capture_output=True, text=True)
        self.assertEqual(r2.returncode, 0, r2.stderr)
        d = json.loads(r2.stdout)
        self.assertTrue(d["total_experiments"] >= 4 and d["status_counts"]["KEEP"] >= 1 and d["status_counts"]["DISCARD"] >= 1)
        for tr in ("ear", "read", "sense", "voice"):
            self.assertTrue(tr in d["tracks"] and d["tracks"][tr]["best_frontier"] is not None)

    def test_shobdo_bench_doc_matches_live_eight_axis_schema(self) -> None:
        doc = (REPO_ROOT / "docs" / "SHOBDO_BENCH.md").read_text(encoding="utf-8")
        bench = json.loads((REPO_ROOT / "results" / "telemetry" / "bench_v1.json").read_text(encoding="utf-8"))
        self.assertTrue(len(bench["axes"]) == 8 and "python3 -m bench.runner verify" in doc and "python3 -m bench.runner run" in doc)
        for ax in bench["axes"]:
            self.assertIn(ax["name"], doc)


if __name__ == "__main__":
    unittest.main()
