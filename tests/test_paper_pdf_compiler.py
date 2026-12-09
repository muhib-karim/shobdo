"""Unit and end-to-end tests for scripts/colab_compile_paper_pdf.py."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = REPO_ROOT / "paper"
SCRIPT_PATH = REPO_ROOT / "scripts" / "colab_compile_paper_pdf.py"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import colab_compile_paper_pdf as compiler  # noqa: E402


def _strict_json_loads(raw: str) -> dict:
    def _reject_non_finite(token: str) -> None:
        raise ValueError(f"Non-finite JSON constant encountered: {token!r}")

    data = json.loads(raw, parse_constant=_reject_non_finite)
    if not isinstance(data, dict):
        raise AssertionError("Expected top-level JSON object")
    return data


CLEAN_PDFLATEX_LOG = """\
This is pdfTeX, Version 3.141592653-2.6-1.40.25 (TeX Live 2023/Debian) (preloaded format=pdflatex 2026.1.1)
entering extended mode
(./shobdo_paper.tex
LaTeX2e <2023-11-01> patch level 1
(./generated/macros.tex)
(./sections/01_intro.tex)
(./shobdo_paper.bbl) [1] [2] [3] [4] [5] [6] [7] [8] [9]
(./shobdo_paper.aux) )
Output written on shobdo_paper.pdf (9 pages, 248312 bytes).
Transcript written on shobdo_paper.log.
"""

CLEAN_BIBTEX_BLG = """\
This is BibTeX, Version 0.99d (TeX Live 2023/Debian)
The top-level auxiliary file: shobdo_paper.aux
The style file: plain.bst
Database file #1: references.bib
You've used 12 entries,
            2118 wiz_defined-function locations,
            570 strings with 6812 characters,
and the built_in function-call counts, 4301 in all, are:
"""


class TestPaperPdfCompiler(unittest.TestCase):
    def test_real_paper_static_preflight_passes_cleanly(self) -> None:
        report = compiler.run_static_latex_preflight(PAPER_DIR, tex_file="shobdo_paper.tex")

        self.assertTrue(report["ok"], f"Static pre-flight errors on real paper/: {report['errors']}")
        self.assertEqual(report["errors"], [])
        self.assertTrue(report["has_documentclass"])
        self.assertTrue(report["has_begin_document"])
        self.assertTrue(report["has_end_document"])
        self.assertTrue(report["document_order_ok"])
        self.assertTrue(report["has_bibliography"])
        self.assertTrue(report["ascii_clean"])

        counts = report["counts"]
        self.assertGreaterEqual(counts["tex_files_checked"], 16)
        self.assertEqual(counts["bib_files_checked"], 1)
        self.assertGreaterEqual(counts["bib_entries"], 12)
        self.assertGreaterEqual(counts["total_citations"], 12)
        self.assertEqual(counts["missing_inputs"], 0)
        self.assertEqual(counts["input_cycles"], 0)
        self.assertEqual(counts["missing_bib_files"], 0)
        self.assertEqual(counts["missing_citations"], 0)
        self.assertEqual(counts["duplicate_bib_keys"], 0)
        self.assertEqual(counts["duplicate_labels"], 0)
        self.assertEqual(counts["missing_refs"], 0)
        self.assertEqual(counts["unbalanced_braces"], 0)
        self.assertEqual(counts["unbalanced_environments"], 0)
        self.assertEqual(counts["non_ascii_issues"], 0)
        self.assertEqual(counts["em_dash_issues"], 0)
        self.assertEqual(counts["unresolved_markers"], 0)
        self.assertEqual(counts["undefined_shobdo_macros"], 0)
        self.assertEqual(counts["unused_bib_keys"], 0)

    def test_static_preflight_catches_all_error_classes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp)
            (pdir / "sections").mkdir()
            (pdir / "references.bib").write_text(
                "@misc{known2026,\n  author = {Test},\n  title = {Known},\n  year = {2026}\n}\n",
                encoding="utf-8",
            )
            (pdir / "sections" / "bad.tex").write_text(
                "\\section{Bad}\n"
                "See \\cite{known2026,missing2099} and Table~\\ref{tab:ghost}.\n"
                "Unbalanced brace { here.\n"
                "\\begin{table}\n"
                "Text with raw em-dash \u2014 and non-ASCII caf\u00e9.\n"
                "Marker TODO and TBD and ??? left behind.\n"
                "\\end{figure}\n",
                encoding="utf-8",
            )
            (pdir / "main.tex").write_text(
                "\\documentclass{article}\n"
                "\\begin{document}\n"
                "\\input{sections/bad}\n"
                "\\input{sections/does_not_exist}\n"
                "\\bibliography{references}\n"
                "\\end{document}\n",
                encoding="utf-8",
            )

            report = compiler.run_static_latex_preflight(pdir, tex_file="main.tex")
            self.assertFalse(report["ok"])
            self.assertFalse(report["ascii_clean"])
            counts = report["counts"]
            self.assertEqual(counts["missing_inputs"], 1)
            self.assertEqual(counts["missing_citations"], 1)
            self.assertEqual(counts["missing_refs"], 1)
            self.assertGreaterEqual(counts["unbalanced_braces"], 1)
            self.assertGreaterEqual(counts["unbalanced_environments"], 1)
            self.assertEqual(counts["em_dash_issues"], 1)
            self.assertGreaterEqual(counts["non_ascii_issues"], 2)
            self.assertEqual(counts["unresolved_markers"], 3)

    def test_static_preflight_missing_structure_and_cycle_and_escapes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp)
            # Escaped braces, escaped percent, newline before comment, and \verb must NOT false-positive
            (pdir / "clean.tex").write_text(
                "\\documentclass{article}\n"
                "\\begin{document}\n"
                "Set $\\mathcal{P} = \\{a, b\\}$ at 50\\% row \\\\% comment with unmatched { and \\end{foo}\n"
                "Inline verbatim \\verb|{unclosed|\\ works cleanly.\n"
                "\\end{document}\n",
                encoding="ascii",
            )
            clean_rep = compiler.run_static_latex_preflight(pdir, tex_file="clean.tex")
            self.assertTrue(clean_rep["ok"], f"Unexpected false-positive errors: {clean_rep['errors']}")

            # Missing \documentclass / \begin{document} + circular \input cycle
            (pdir / "a.tex").write_text("\\input{b}\n", encoding="ascii")
            (pdir / "b.tex").write_text("\\input{a}\n", encoding="ascii")
            broken_rep = compiler.run_static_latex_preflight(pdir, tex_file="a.tex")
            self.assertFalse(broken_rep["ok"])
            self.assertFalse(broken_rep["has_documentclass"])
            self.assertFalse(broken_rep["has_begin_document"])
            self.assertFalse(broken_rep["has_end_document"])
            self.assertEqual(broken_rep["counts"]["input_cycles"], 1)

    def test_parse_latex_build_log_clean(self) -> None:
        parsed = compiler.parse_latex_build_log(CLEAN_PDFLATEX_LOG, CLEAN_BIBTEX_BLG)
        self.assertTrue(parsed["ok"])
        self.assertTrue(parsed["strict_warnings_ok"])
        self.assertEqual(parsed["blocking_reasons"], [])
        self.assertEqual(parsed["fatal_error_count"], 0)
        self.assertEqual(parsed["undefined_reference_count"], 0)
        self.assertEqual(parsed["undefined_citation_count"], 0)
        self.assertEqual(parsed["question_mark_placeholder_count"], 0)
        self.assertEqual(parsed["overfull_hbox_count"], 0)
        self.assertEqual(parsed["max_overfull_hbox_pt"], 0.0)
        self.assertEqual(parsed["bibtex_error_count"], 0)
        self.assertEqual(parsed["bibtex_warning_count"], 0)
        self.assertEqual(parsed["bibtex_entries_used"], 12)
        self.assertEqual(parsed["page_count"], 9)
        self.assertEqual(parsed["output_bytes_from_log"], 248312)
        self.assertEqual(parsed["output_filename_from_log"], "shobdo_paper.pdf")

    def test_parse_latex_build_log_undefined_references_and_placeholders(self) -> None:
        log = (
            "LaTeX Warning: Reference `tab:missing_one' on page 3 undefined on input line 42.\n"
            "LaTeX Warning: Reference `sec:wrapped_ref' on page 5\n"
            "undefined on input line 88.\n"
            "Overfull \\hbox (2.0pt too wide) in paragraph at lines 40--44\n"
            "[]\\T1/cmr/m/n/10.95 See Table ?? for details.\n"
            "LaTeX Warning: There were undefined references.\n"
            "Output written on shobdo_paper.pdf (9 pages, 210000 bytes).\n"
        )
        parsed = compiler.parse_latex_build_log(log, CLEAN_BIBTEX_BLG)
        self.assertFalse(parsed["ok"])
        self.assertFalse(parsed["strict_warnings_ok"])
        self.assertEqual(parsed["undefined_reference_count"], 2)
        self.assertEqual(parsed["undefined_references"], ["tab:missing_one", "sec:wrapped_ref"])
        self.assertEqual(parsed["question_mark_placeholder_count"], 1)
        self.assertEqual(parsed["page_count"], 9)

    def test_parse_latex_build_log_undefined_citations(self) -> None:
        log = (
            "LaTeX Warning: Citation `ghost2026' on page 2 undefined on input line 17.\n"
            "Package natbib Warning: Citation `phantom2025' on page 4 undefined on input line 55.\n"
            "LaTeX Warning: There were undefined citations.\n"
            "Output written on shobdo_paper.pdf (9 pages, 210500 bytes).\n"
        )
        blg = (
            'Warning--I didn\'t find a database entry for "ghost2026"\n'
            "(There was 1 warning)\n"
        )
        parsed = compiler.parse_latex_build_log(log, blg)
        self.assertFalse(parsed["ok"])
        self.assertEqual(parsed["undefined_citation_count"], 2)
        self.assertEqual(parsed["undefined_citations"], ["ghost2026", "phantom2025"])
        self.assertEqual(parsed["bibtex_missing_entries"], ["ghost2026"])
        self.assertEqual(parsed["bibtex_warning_count"], 1)

    def test_parse_latex_build_log_bibtex_errors(self) -> None:
        blg = (
            "This is BibTeX, Version 0.99d (TeX Live 2023/Debian)\n"
            "The top-level auxiliary file: shobdo_paper.aux\n"
            "The style file: plain.bst\n"
            "Database file #1: references.bib\n"
            "Repeated entry---line 42 of file references.bib\n"
            "I couldn't open database file missing.bib\n"
            "(There were 2 error messages)\n"
        )
        parsed = compiler.parse_latex_build_log(CLEAN_PDFLATEX_LOG, blg)
        self.assertFalse(parsed["ok"])
        self.assertEqual(parsed["bibtex_error_count"], 2)
        self.assertEqual(len(parsed["bibtex_errors"]), 2)

    def test_parse_latex_build_log_fatal_error(self) -> None:
        log = (
            "! Undefined control sequence.\n"
            "l.12 \\ShobdoNonExistentMacro\n"
            "!  ==> Fatal error occurred, no output PDF file produced!\n"
            "No pages of output.\n"
        )
        parsed = compiler.parse_latex_build_log(log, "")
        self.assertFalse(parsed["ok"])
        self.assertEqual(parsed["fatal_error_count"], 2)
        self.assertTrue(parsed["no_pages_of_output"])
        self.assertIsNone(parsed["page_count"])

    def test_parse_latex_build_log_overfull_hbox(self) -> None:
        log = (
            "Overfull \\hbox (3.42pt too wide) in paragraph at lines 10--15\n"
            "Overfull \\hbox (14.875pt too wide) in alignment at lines 2--14\n"
            "Output written on shobdo_paper.pdf (9 pages, 240000 bytes).\n"
        )
        parsed = compiler.parse_latex_build_log(log, CLEAN_BIBTEX_BLG)
        self.assertTrue(parsed["ok"])
        self.assertFalse(parsed["strict_warnings_ok"])
        self.assertEqual(parsed["overfull_hbox_count"], 2)
        self.assertAlmostEqual(parsed["max_overfull_hbox_pt"], 14.875, places=5)
        self.assertEqual(parsed["page_count"], 9)

    def test_cli_dry_run_end_to_end_writes_valid_finite_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "audit_out"
            before_paper_files = sorted(p.relative_to(PAPER_DIR).as_posix() for p in PAPER_DIR.rglob("*"))

            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--paper-dir",
                    str(PAPER_DIR),
                    "--out-dir",
                    str(out_dir),
                    "--tex-file",
                    "shobdo_paper.tex",
                    "--dry-run",
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"CLI --dry-run failed:\n{proc.stdout}\n{proc.stderr}")

            audit_path = out_dir / "paper_compile_audit_v1.json"
            self.assertTrue(audit_path.is_file(), f"Missing {audit_path}")
            payload = _strict_json_loads(audit_path.read_text(encoding="utf-8"))

            self.assertEqual(payload["schema_version"], 1)
            self.assertEqual(payload["mode"], "dry_run")
            self.assertTrue(payload["ok"])
            self.assertTrue(payload["preflight"]["ok"])
            self.assertTrue(payload["preflight"]["ascii_clean"])
            self.assertFalse(payload["compile"]["executed"])
            self.assertEqual(payload["compile"]["skipped_reason"], "dry_run")
            self.assertEqual(payload["errors"], [])

            after_paper_files = sorted(p.relative_to(PAPER_DIR).as_posix() for p in PAPER_DIR.rglob("*"))
            self.assertEqual(before_paper_files, after_paper_files, "paper/ source tree must remain untouched")

    def test_cli_dry_run_fails_closed_on_broken_paper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp) / "broken_paper"
            out_dir = Path(tmp) / "out"
            pdir.mkdir()
            (pdir / "shobdo_paper.tex").write_text(
                "\\documentclass{article}\n"
                "\\begin{document}\n"
                "Unresolved TODO and missing \\cite{missing_key}.\n"
                "\\end{document}\n",
                encoding="ascii",
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--paper-dir",
                    str(pdir),
                    "--out-dir",
                    str(out_dir),
                    "--dry-run",
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            payload = _strict_json_loads((out_dir / "paper_compile_audit_v1.json").read_text(encoding="utf-8"))
            self.assertFalse(payload["ok"])
            self.assertGreaterEqual(len(payload["errors"]), 2)

    def test_cli_flag_parsing(self) -> None:
        parser = compiler.build_arg_parser()
        default_args = parser.parse_args([])
        self.assertEqual(default_args.paper_dir, Path("paper"))
        self.assertEqual(default_args.out_dir, Path("/content/shobdo/out"))
        self.assertEqual(default_args.tex_file, "shobdo_paper.tex")
        self.assertIsNone(default_args.install_texlive)
        self.assertFalse(default_args.strict_warnings)
        self.assertFalse(default_args.dry_run)

        enabled = parser.parse_args(["--install-texlive", "--strict-warnings"])
        self.assertTrue(enabled.install_texlive)
        self.assertTrue(enabled.strict_warnings)

        disabled = parser.parse_args(["--no-install-texlive", "--dry-run"])
        self.assertFalse(disabled.install_texlive)
        self.assertTrue(disabled.dry_run)

    def test_compile_paper_pdf_mocked_four_pass_isolated_and_fail_closed(self) -> None:
        fake_pdf_bytes = b"%PDF-1.5\n% fake shobdo camera-ready pdf\n%%EOF\n"
        fake_png_1 = b"\x89PNG\r\n\x1a\npage1"
        fake_png_2 = b"\x89PNG\r\n\x1a\npage2"
        recorded_cmds: list[list[str]] = []

        def _fake_which(name: str) -> str | None:
            mapping = {
                "pdflatex": "/usr/bin/pdflatex",
                "bibtex": "/usr/bin/bibtex",
                "pdfinfo": "/usr/bin/pdfinfo",
                "pdftoppm": "/usr/bin/pdftoppm",
                "pdftotext": "/usr/bin/pdftotext",
            }
            return mapping.get(name)

        real_run = subprocess.run

        def _make_fake_run(log_content: str, blg_content: str = CLEAN_BIBTEX_BLG):
            def _fake_run(cmd, cwd=None, env=None, **kwargs):
                exe = Path(cmd[0]).name
                if exe == "uname":
                    return real_run(cmd, cwd=cwd, env=env, **kwargs)
                recorded_cmds.append(list(cmd))
                if exe == "pdflatex":
                    assert cwd is not None
                    wdir = Path(cwd)
                    (wdir / "shobdo_paper.log").write_text(log_content, encoding="utf-8")
                    (wdir / "shobdo_paper.pdf").write_bytes(fake_pdf_bytes)
                    return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")
                if exe == "bibtex":
                    assert cwd is not None
                    (Path(cwd) / "shobdo_paper.blg").write_text(blg_content, encoding="utf-8")
                    return subprocess.CompletedProcess(cmd, 0, stdout="bibtex ok", stderr="")
                if exe == "pdfinfo":
                    return subprocess.CompletedProcess(
                        cmd,
                        0,
                        stdout="Pages:          9\nPDF version:    1.5\nPage size:      595.276 x 841.89 pts (A4)\n",
                        stderr="",
                    )
                if exe == "pdftotext":
                    return subprocess.CompletedProcess(cmd, 0, stdout="Shobdo v1.0 camera ready text.", stderr="")
                if exe == "pdftoppm":
                    prefix = Path(cmd[-1])
                    Path(f"{prefix}-1.png").write_bytes(fake_png_1)
                    Path(f"{prefix}-2.png").write_bytes(fake_png_2)
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                raise AssertionError(f"Unexpected command: {cmd}")

            return _fake_run

        with tempfile.TemporaryDirectory() as tmp:
            paper_copy = Path(tmp) / "paper_src"
            shutil.copytree(PAPER_DIR, paper_copy)
            (paper_copy / "shobdo_paper.pdf").unlink(missing_ok=True)
            out_dir = Path(tmp) / "out_ok"

            with (
                mock.patch.object(compiler.shutil, "which", side_effect=_fake_which),
                mock.patch.object(compiler.subprocess, "run", side_effect=_make_fake_run(CLEAN_PDFLATEX_LOG)),
            ):
                audit = compiler.compile_paper_pdf(
                    paper_dir=paper_copy,
                    out_dir=out_dir,
                    tex_file="shobdo_paper.tex",
                    install_texlive=False,
                    dry_run=False,
                )

            self.assertTrue(audit["ok"], f"Expected mocked compile to pass: {audit['errors']}")
            self.assertEqual(audit["mode"], "compile")
            self.assertEqual([p["name"] for p in audit["compile"]["passes"]], [
                "pdflatex_pass_1",
                "bibtex_pass_2",
                "pdflatex_pass_3",
                "pdflatex_pass_4",
            ])
            # Verify isolated build kept paper_copy completely clean
            self.assertFalse((paper_copy / "shobdo_paper.pdf").exists())
            self.assertFalse((paper_copy / "shobdo_paper.log").exists())
            self.assertFalse((paper_copy / "shobdo_paper.aux").exists())

            # Verify published PDF, SHA-256, and deterministic page_01.png / page_02.png previews
            published_pdf = out_dir / "shobdo_paper.pdf"
            self.assertTrue(published_pdf.is_file())
            self.assertEqual(audit["pdf"]["published"], True)
            self.assertEqual(audit["pdf"]["bytes"], len(fake_pdf_bytes))
            self.assertEqual(audit["pdf"]["sha256"], hashlib.sha256(fake_pdf_bytes).hexdigest())
            self.assertEqual(audit["pdf"]["page_count"], 9)
            self.assertEqual([p["filename"] for p in audit["previews"]], ["page_01.png", "page_02.png"])
            self.assertTrue((out_dir / "page_01.png").is_file())
            self.assertTrue((out_dir / "page_02.png").is_file())

            # Fail closed on undefined reference in log (PDF must NOT be published)
            out_fail = Path(tmp) / "out_fail_ref"
            undef_log = (
                "LaTeX Warning: Reference `tab:missing' on page 2 undefined on input line 10.\n"
                "LaTeX Warning: There were undefined references.\n"
                "Output written on shobdo_paper.pdf (9 pages, 200000 bytes).\n"
            )
            with (
                mock.patch.object(compiler.shutil, "which", side_effect=_fake_which),
                mock.patch.object(compiler.subprocess, "run", side_effect=_make_fake_run(undef_log)),
            ):
                fail_audit = compiler.compile_paper_pdf(
                    paper_dir=paper_copy,
                    out_dir=out_fail,
                    install_texlive=False,
                    dry_run=False,
                )
            self.assertFalse(fail_audit["ok"])
            self.assertFalse(fail_audit["pdf"]["published"])
            self.assertFalse((out_fail / "shobdo_paper.pdf").exists())

            # Fail closed when --strict-warnings is set and overfull \hbox appears
            out_strict = Path(tmp) / "out_strict_warn"
            overfull_log = (
                "Overfull \\hbox (11.5pt too wide) in paragraph at lines 5--9\n"
                "Output written on shobdo_paper.pdf (9 pages, 200000 bytes).\n"
            )
            with (
                mock.patch.object(compiler.shutil, "which", side_effect=_fake_which),
                mock.patch.object(compiler.subprocess, "run", side_effect=_make_fake_run(overfull_log)),
            ):
                strict_audit = compiler.compile_paper_pdf(
                    paper_dir=paper_copy,
                    out_dir=out_strict,
                    install_texlive=False,
                    strict_warnings=True,
                    dry_run=False,
                )
            self.assertFalse(strict_audit["ok"])
            self.assertFalse(strict_audit["pdf"]["published"])

    def test_ensure_texlive_installed_uses_noninteractive_apt(self) -> None:
        calls: list[tuple[list[str], dict[str, str]]] = []
        which_state = {"installed": False}

        def _fake_which(name: str) -> str | None:
            if name == "apt-get":
                return "/usr/bin/apt-get"
            if name == "pdflatex":
                return "/usr/bin/pdflatex" if which_state["installed"] else None
            return None

        def _fake_run(cmd, env=None, capture_output=True, text=True, timeout=None, check=False):
            calls.append((list(cmd), dict(env or {})))
            if "install" in cmd:
                which_state["installed"] = True
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with (
            mock.patch.object(compiler.sys, "platform", "linux"),
            mock.patch.object(compiler.os, "geteuid", return_value=0),
            mock.patch.object(compiler.shutil, "which", side_effect=_fake_which),
            mock.patch.object(compiler.subprocess, "run", side_effect=_fake_run),
        ):
            res = compiler.ensure_texlive_installed()

        self.assertTrue(res["attempted"])
        self.assertTrue(res["installed"])
        self.assertEqual(res["returncode"], 0)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][1].get("DEBIAN_FRONTEND"), "noninteractive")
        self.assertEqual(calls[1][1].get("DEBIAN_FRONTEND"), "noninteractive")
        for pkg in (
            "texlive-latex-base",
            "texlive-latex-recommended",
            "texlive-latex-extra",
            "texlive-fonts-recommended",
            "poppler-utils",
        ):
            self.assertIn(pkg, calls[1][0])


if __name__ == "__main__":
    unittest.main()
