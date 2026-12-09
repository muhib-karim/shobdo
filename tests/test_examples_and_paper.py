"""Unit tests for paper LaTeX hygiene/macros, docs/SHOBDO_BENCH.md, and runnable offline examples."""

from __future__ import annotations

import json
from pathlib import Path
import py_compile
import re
import subprocess
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = REPO_ROOT / "paper"
EXAMPLES_DIR = REPO_ROOT / "examples"

_MACRO_DEF_RE = re.compile(r"\\newcommand\{\\(Shobdo[A-Za-z0-9]+)\}")
_MACRO_USE_RE = re.compile(r"\\(Shobdo[A-Za-z0-9]+)\b")
_ENV_RE = re.compile(r"\\(begin|end)\{([A-Za-z0-9*]+)\}")


def _strip_latex_comments(text: str) -> str:
    cleaned_lines: list[str] = []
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
        cleaned_lines.append("".join(out))
    return "\n".join(cleaned_lines)


def _strip_math_and_ids(text: str) -> str:
    # Remove equation environments, inline $...$ spans, and LaTeX identifier args (\label/\ref/\cite/\input/\url)
    # where literal underscores are required by LaTeX and not typeset in text mode.
    cleaned = re.sub(r"\\begin\{equation\*?\}.*?\\end\{equation\*?\}", " ", text, flags=re.DOTALL)
    cleaned = re.sub(r"(?<!\\)\$.*?(?<!\\)\$", " ", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"\\(?:label|ref|eqref|cite|input|url)\{[^}]*\}", " ", cleaned)
    return cleaned


class TestExamplesAndPaper(unittest.TestCase):
    def test_all_paper_tex_files_are_pure_ascii(self) -> None:
        tex_files = sorted(PAPER_DIR.rglob("*.tex"))
        self.assertGreaterEqual(len(tex_files), 10, "Expected main paper, sections, and generated tables/macros")
        for tex_path in tex_files:
            raw = tex_path.read_bytes()
            try:
                raw.decode("ascii")
            except UnicodeDecodeError as exc:
                self.fail(f"Non-ASCII byte in {tex_path.relative_to(REPO_ROOT)}: {exc}")

    def test_all_shobdo_macros_in_paper_are_defined(self) -> None:
        macros_path = PAPER_DIR / "generated" / "macros.tex"
        self.assertTrue(macros_path.is_file(), f"Missing {macros_path}")
        defined = set(_MACRO_DEF_RE.findall(macros_path.read_text(encoding="ascii")))
        self.assertGreaterEqual(len(defined), 20, "Expected generated Shobdo macros in paper/generated/macros.tex")

        targets = sorted((PAPER_DIR / "sections").glob("*.tex"))
        for root_tex in (PAPER_DIR / "shobdo_paper.tex", PAPER_DIR / "main.tex"):
            if root_tex.is_file():
                targets.append(root_tex)
        self.assertGreaterEqual(len(targets), 9)

        undefined: list[str] = []
        for tex_path in targets:
            body = _strip_latex_comments(tex_path.read_text(encoding="ascii"))
            for name in _MACRO_USE_RE.findall(body):
                if name not in defined:
                    undefined.append(f"{tex_path.relative_to(REPO_ROOT)}: \\{name}")
        self.assertEqual(undefined, [], f"Undefined \\Shobdo* macros found: {undefined}")

    def test_paper_sections_balanced_braces_environments_and_clean_escapes(self) -> None:
        from scripts.reporting.renderers.latex import lint_paper_sections

        sections = sorted((PAPER_DIR / "sections").glob("*.tex"))
        self.assertGreaterEqual(len(sections), 8)
        self.assertEqual(lint_paper_sections(sections), [])

        for tex_path in [*sections, PAPER_DIR / "shobdo_paper.tex"]:
            raw = tex_path.read_text(encoding="ascii")
            body = _strip_latex_comments(raw)

            # Check balanced braces (ignoring escaped \{ and \})
            depth = 0
            i = 0
            while i < len(body):
                if body[i] == "\\" and i + 1 < len(body):
                    i += 2
                    continue
                if body[i] == "{":
                    depth += 1
                elif body[i] == "}":
                    depth -= 1
                    self.assertGreaterEqual(depth, 0, f"Unmatched '}}' in {tex_path}")
                i += 1
            self.assertEqual(depth, 0, f"Unbalanced braces (depth={depth}) in {tex_path}")

            # Check balanced \begin{...} / \end{...}
            env_stack: list[str] = []
            for kind, env in _ENV_RE.findall(body):
                if kind == "begin":
                    env_stack.append(env)
                else:
                    self.assertTrue(env_stack, f"Unexpected \\end{{{env}}} in {tex_path}")
                    top = env_stack.pop()
                    self.assertEqual(top, env, f"Mismatched environment \\begin{{{top}}} vs \\end{{{env}}} in {tex_path}")
            self.assertEqual(env_stack, [], f"Unclosed environments {env_stack} in {tex_path}")

        # Section-specific check: zero raw <, >, unescaped _, or unescaped % in text mode
        for sec_path in sections:
            raw_sec = sec_path.read_text(encoding="ascii")
            for lineno, line in enumerate(raw_sec.splitlines(), start=1):
                if line.lstrip().startswith("%"):
                    continue
                self.assertEqual(
                    re.findall(r"(?<!\\)%", line),
                    [],
                    f"Unescaped '%' on non-comment line {sec_path}:{lineno}",
                )
            text_mode = _strip_math_and_ids(_strip_latex_comments(raw_sec))
            self.assertNotIn("<", text_mode, f"Raw '<' found outside math mode in {sec_path}")
            self.assertNotIn(">", text_mode, f"Raw '>' found outside math mode in {sec_path}")
            unescaped_underscores = re.findall(r"(?<!\\)_", text_mode)
            self.assertEqual(unescaped_underscores, [], f"Unescaped '_' found outside math mode in {sec_path}")

    def test_all_examples_compile_cleanly(self) -> None:
        example_files = sorted(EXAMPLES_DIR.glob("*.py"))
        names = {p.name for p in example_files}
        for req in (
            "speech_to_speech_offline.py",
            "ocr_to_speech_offline.py",
            "autoresearch_quickstart.py",
        ):
            self.assertIn(req, names, f"Missing required example script: examples/{req}")

        for py_path in example_files:
            try:
                py_compile.compile(str(py_path), doraise=True)
            except py_compile.PyCompileError as exc:
                self.fail(f"Syntax/compile error in {py_path.relative_to(REPO_ROOT)}: {exc}")

    def test_speech_to_speech_offline_dry_run_exits_zero(self) -> None:
        script = EXAMPLES_DIR / "speech_to_speech_offline.py"
        res_txt = subprocess.run(
            [sys.executable, str(script), "--dry-run"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_txt.returncode, 0, res_txt.stderr + res_txt.stdout)
        self.assertIn("DRY-RUN OK", res_txt.stdout)

        res_json = subprocess.run(
            [sys.executable, str(script), "--dry-run", "--mode", "auto", "--voice", "bd_female", "--json"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_json.returncode, 0, res_json.stderr + res_json.stdout)
        payload = json.loads(res_json.stdout)
        self.assertTrue(payload["dry_run"])
        self.assertEqual(payload["routing_passed"], payload["routing_total"])
        self.assertEqual(payload["sample_rate"], 24000)
        self.assertGreater(payload["phoneme_count"], 0)

    def test_ocr_to_speech_offline_dry_run_exits_zero(self) -> None:
        script = EXAMPLES_DIR / "ocr_to_speech_offline.py"
        res_txt = subprocess.run(
            [sys.executable, str(script), "--dry-run"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_txt.returncode, 0, res_txt.stderr + res_txt.stdout)
        self.assertIn("DRY-RUN OK", res_txt.stdout)

        res_json = subprocess.run(
            [sys.executable, str(script), "--dry-run", "--voice", "in_male", "--json"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_json.returncode, 0, res_json.stderr + res_json.stdout)
        payload = json.loads(res_json.stdout)
        self.assertTrue(payload["dry_run"])
        self.assertTrue(payload["security_16mp_cap_verified"])
        self.assertTrue(payload["high_conf_bypass_verified"])
        self.assertTrue(payload["low_conf_and_nfc_repair_verified"])
        self.assertEqual(payload["sample_rate"], 24000)
        self.assertGreater(payload["phoneme_count"], 0)

    def test_autoresearch_quickstart_cli_and_json_exit_zero(self) -> None:
        script = EXAMPLES_DIR / "autoresearch_quickstart.py"
        res_txt = subprocess.run(
            [sys.executable, str(script)],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_txt.returncode, 0, res_txt.stderr + res_txt.stdout)
        from scripts.autoresearch_ledger import best_by_track, load_results
        ear_best_id = best_by_track(load_results())["ear"].exp_id
        self.assertIn(ear_best_id, res_txt.stdout)
        self.assertIn("EXP-EAR-001", res_txt.stdout)
        self.assertIn("EXP-VOICE-001", res_txt.stdout)

        res_json = subprocess.run(
            [sys.executable, str(script), "--json"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_json.returncode, 0, res_json.stderr + res_json.stdout)
        payload = json.loads(res_json.stdout)
        self.assertGreaterEqual(payload["total_experiments"], 4)
        self.assertGreaterEqual(payload["status_counts"]["KEEP"], 1)
        self.assertGreaterEqual(payload["status_counts"]["DISCARD"], 1)
        for track in ("ear", "read", "sense", "voice"):
            self.assertIn(track, payload["tracks"])
            self.assertIsNotNone(payload["tracks"][track]["best_frontier"])

    def test_shobdo_bench_doc_matches_live_eight_axis_schema(self) -> None:
        doc_path = REPO_ROOT / "docs" / "SHOBDO_BENCH.md"
        bench_path = REPO_ROOT / "results" / "telemetry" / "bench_v1.json"
        self.assertTrue(doc_path.is_file(), "Missing docs/SHOBDO_BENCH.md")
        doc_txt = doc_path.read_text(encoding="utf-8")
        bench_data = json.loads(bench_path.read_text(encoding="utf-8"))
        self.assertEqual(len(bench_data["axes"]), 8)
        self.assertIn("python3 -m bench.runner verify", doc_txt)
        self.assertIn("python3 -m bench.runner run", doc_txt)
        for ax in bench_data["axes"]:
            self.assertIn(ax["name"], doc_txt, f"docs/SHOBDO_BENCH.md missing axis {ax['name']!r}")


if __name__ == "__main__":
    unittest.main()
