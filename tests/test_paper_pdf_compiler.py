"""Unit and end-to-end tests for scripts/colab_compile_paper_pdf.py."""
from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import colab_compile_paper_pdf as compiler
from tests._helpers import REPO_ROOT, strict_json_loads

PAPER_DIR, SCRIPT_PATH = REPO_ROOT / "paper", REPO_ROOT / "scripts" / "colab_compile_paper_pdf.py"
CLEAN_PDFLATEX_LOG = "This is pdfTeX, Version 3.141592653-2.6-1.40.25 (TeX Live 2023/Debian)\n(./shobdo_paper.tex (./generated/macros.tex) (./sections/01_intro.tex)\n(./shobdo_paper.bbl) [1] [2] [3] [4] [5] [6] [7] [8] [9]\n(./shobdo_paper.aux) )\nOutput written on shobdo_paper.pdf (9 pages, 248312 bytes).\n"
CLEAN_BIBTEX_BLG = "This is BibTeX, Version 0.99d (TeX Live 2023/Debian)\nDatabase file #1: references.bib\nYou've used 12 entries,\n"
_fake_which = lambda name: f"/usr/bin/{name}" if name in {"pdflatex", "bibtex", "pdfinfo", "pdftoppm", "pdftotext"} else None


class TestPaperPdfCompiler(unittest.TestCase):
    def test_real_paper_static_preflight_passes_cleanly(self) -> None:
        report = compiler.run_static_latex_preflight(PAPER_DIR, tex_file="shobdo_paper.tex")
        self.assertTrue(report["ok"] and report["errors"] == [] and all(report[k] for k in ("has_documentclass", "has_begin_document", "has_end_document", "document_order_ok", "has_bibliography", "ascii_clean")), f"Errors: {report['errors']}")
        counts = report["counts"]
        self.assertTrue(counts["tex_files_checked"] >= 16 and counts["bib_files_checked"] == 1 and counts["bib_entries"] >= 12 and counts["total_citations"] >= 12)
        for k in ("missing_inputs", "input_cycles", "missing_bib_files", "missing_citations", "duplicate_bib_keys", "duplicate_labels", "missing_refs", "unbalanced_braces", "unbalanced_environments", "non_ascii_issues", "em_dash_issues", "unresolved_markers", "undefined_shobdo_macros", "unused_bib_keys"):
            self.assertEqual(counts[k], 0, k)

    def test_static_preflight_catches_all_error_classes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp); (pdir / "sections").mkdir()
            (pdir / "references.bib").write_text("@misc{known2026,\n  author = {Test},\n  title = {Known},\n  year = {2026}\n}\n", encoding="utf-8")
            (pdir / "sections" / "bad.tex").write_text("\\section{Bad}\nSee \\cite{known2026,missing2099} and Table~\\ref{tab:ghost}.\nUnbalanced brace { here.\n\\begin{table}\nText with raw em-dash \u2014 and non-ASCII caf\u00e9.\nMarker TODO and TBD and ??? left behind.\n\\end{figure}\n", encoding="utf-8")
            (pdir / "main.tex").write_text("\\documentclass{article}\n\\begin{document}\n\\input{sections/bad}\n\\input{sections/does_not_exist}\n\\bibliography{references}\n\\end{document}\n", encoding="utf-8")
            report = compiler.run_static_latex_preflight(pdir, tex_file="main.tex"); c = report["counts"]
            self.assertTrue(not report["ok"] and not report["ascii_clean"] and (c["missing_inputs"], c["missing_citations"], c["missing_refs"], c["em_dash_issues"], c["unresolved_markers"]) == (1, 1, 1, 1, 3) and c["unbalanced_braces"] >= 1 and c["unbalanced_environments"] >= 1 and c["non_ascii_issues"] >= 2)

    def test_static_preflight_missing_structure_and_cycle_and_escapes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp)
            (pdir / "clean.tex").write_text("\\documentclass{article}\n\\begin{document}\nSet $\\mathcal{P} = \\{a, b\\}$ at 50\\% row \\\\% comment with unmatched { and \\end{foo}\nInline verbatim \\verb|{unclosed|\\ works cleanly.\n\\end{document}\n", encoding="ascii")
            clean_rep = compiler.run_static_latex_preflight(pdir, tex_file="clean.tex")
            self.assertTrue(clean_rep["ok"], f"Unexpected false-positive errors: {clean_rep['errors']}")
            (pdir / "a.tex").write_text("\\input{b}\n", encoding="ascii"); (pdir / "b.tex").write_text("\\input{a}\n", encoding="ascii")
            broken = compiler.run_static_latex_preflight(pdir, tex_file="a.tex")
            self.assertTrue(not broken["ok"] and not broken["has_documentclass"] and not broken["has_begin_document"] and not broken["has_end_document"] and broken["counts"]["input_cycles"] == 1)

    def test_parse_latex_build_log_clean(self) -> None:
        p = compiler.parse_latex_build_log(CLEAN_PDFLATEX_LOG, CLEAN_BIBTEX_BLG)
        self.assertEqual((p["ok"], p["strict_warnings_ok"], p["blocking_reasons"], p["fatal_error_count"], p["undefined_reference_count"], p["undefined_citation_count"], p["question_mark_placeholder_count"], p["overfull_hbox_count"], p["max_overfull_hbox_pt"], p["bibtex_error_count"], p["bibtex_warning_count"], p["bibtex_entries_used"], p["page_count"], p["output_bytes_from_log"], p["output_filename_from_log"]), (True, True, [], 0, 0, 0, 0, 0, 0.0, 0, 0, 12, 9, 248312, "shobdo_paper.pdf"))

    def test_parse_latex_build_log_undefined_references_and_placeholders(self) -> None:
        p = compiler.parse_latex_build_log("LaTeX Warning: Reference `tab:missing_one' on page 3 undefined on input line 42.\nLaTeX Warning: Reference `sec:wrapped_ref' on page 5\nundefined on input line 88.\nOverfull \\hbox (2.0pt too wide) in paragraph at lines 40--44\n[]\\T1/cmr/m/n/10.95 See Table ?? for details.\nLaTeX Warning: There were undefined references.\nOutput written on shobdo_paper.pdf (9 pages, 210000 bytes).\n", CLEAN_BIBTEX_BLG)
        self.assertEqual((p["ok"], p["strict_warnings_ok"], p["undefined_reference_count"], p["undefined_references"], p["question_mark_placeholder_count"], p["page_count"]), (False, False, 2, ["tab:missing_one", "sec:wrapped_ref"], 1, 9))

    def test_parse_latex_build_log_undefined_citations(self) -> None:
        p = compiler.parse_latex_build_log("LaTeX Warning: Citation `ghost2026' on page 2 undefined on input line 17.\nPackage natbib Warning: Citation `phantom2025' on page 4 undefined on input line 55.\nLaTeX Warning: There were undefined citations.\nOutput written on shobdo_paper.pdf (9 pages, 210500 bytes).\n", 'Warning--I didn\'t find a database entry for "ghost2026"\n(There was 1 warning)\n')
        self.assertEqual((p["ok"], p["undefined_citation_count"], p["undefined_citations"], p["bibtex_missing_entries"], p["bibtex_warning_count"]), (False, 2, ["ghost2026", "phantom2025"], ["ghost2026"], 1))

    def test_parse_latex_build_log_bibtex_errors(self) -> None:
        p = compiler.parse_latex_build_log(CLEAN_PDFLATEX_LOG, "This is BibTeX, Version 0.99d (TeX Live 2023/Debian)\nDatabase file #1: references.bib\nRepeated entry---line 42 of file references.bib\nI couldn't open database file missing.bib\n(There were 2 error messages)\n")
        self.assertEqual((p["ok"], p["bibtex_error_count"], len(p["bibtex_errors"])), (False, 2, 2))

    def test_parse_latex_build_log_fatal_error(self) -> None:
        p = compiler.parse_latex_build_log("! Undefined control sequence.\nl.12 \\ShobdoNonExistentMacro\n!  ==> Fatal error occurred, no output PDF file produced!\nNo pages of output.\n", "")
        self.assertEqual((p["ok"], p["fatal_error_count"], p["no_pages_of_output"], p["page_count"]), (False, 2, True, None))

    def test_parse_latex_build_log_overfull_hbox(self) -> None:
        p = compiler.parse_latex_build_log("Overfull \\hbox (3.42pt too wide) in paragraph at lines 10--15\nOverfull \\hbox (14.875pt too wide) in alignment at lines 2--14\nOutput written on shobdo_paper.pdf (9 pages, 240000 bytes).\n", CLEAN_BIBTEX_BLG)
        self.assertEqual((p["ok"], p["strict_warnings_ok"], p["overfull_hbox_count"], p["page_count"]), (True, False, 2, 9)); self.assertAlmostEqual(p["max_overfull_hbox_pt"], 14.875, places=5)

    def test_cli_dry_run_end_to_end_writes_valid_finite_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir, before = Path(tmp) / "audit_out", sorted(p.relative_to(PAPER_DIR).as_posix() for p in PAPER_DIR.rglob("*"))
            proc = subprocess.run([sys.executable, str(SCRIPT_PATH), "--paper-dir", str(PAPER_DIR), "--out-dir", str(out_dir), "--tex-file", "shobdo_paper.tex", "--dry-run"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=30, check=False)
            self.assertEqual(proc.returncode, 0, f"CLI --dry-run failed:\n{proc.stdout}\n{proc.stderr}")
            audit_path = out_dir / "paper_compile_audit_v1.json"; self.assertTrue(audit_path.is_file())
            payload = strict_json_loads(audit_path.read_text(encoding="utf-8"))
            self.assertEqual((payload["schema_version"], payload["mode"], payload["ok"], payload["preflight"]["ok"], payload["preflight"]["ascii_clean"], payload["compile"]["executed"], payload["compile"]["skipped_reason"], payload["errors"]), (1, "dry_run", True, True, True, False, "dry_run", []))
            self.assertEqual(before, sorted(p.relative_to(PAPER_DIR).as_posix() for p in PAPER_DIR.rglob("*")))

    def test_cli_dry_run_fails_closed_on_broken_paper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdir, out_dir = Path(tmp) / "broken_paper", Path(tmp) / "out"; pdir.mkdir()
            (pdir / "shobdo_paper.tex").write_text("\\documentclass{article}\n\\begin{document}\nUnresolved TODO and missing \\cite{missing_key}.\n\\end{document}\n", encoding="ascii")
            proc = subprocess.run([sys.executable, str(SCRIPT_PATH), "--paper-dir", str(pdir), "--out-dir", str(out_dir), "--dry-run"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=30, check=False)
            payload = strict_json_loads((out_dir / "paper_compile_audit_v1.json").read_text(encoding="utf-8"))
            self.assertTrue(proc.returncode != 0 and not payload["ok"] and len(payload["errors"]) >= 2)

    def test_cli_flag_parsing(self) -> None:
        parser = compiler.build_arg_parser(); d = parser.parse_args([])
        self.assertEqual((d.paper_dir, d.out_dir, d.tex_file, d.install_texlive, d.strict_warnings, d.dry_run), (Path("paper"), Path("/content/shobdo/out"), "shobdo_paper.tex", None, False, False))
        on, off = parser.parse_args(["--install-texlive", "--strict-warnings"]), parser.parse_args(["--no-install-texlive", "--dry-run"])
        self.assertEqual((on.install_texlive, on.strict_warnings, off.install_texlive, off.dry_run), (True, True, False, True))

    def test_compile_paper_pdf_mocked_four_pass_isolated_and_fail_closed(self) -> None:
        fake_pdf, fake_p1, fake_p2, real_run = b"%PDF-1.5\n% fake shobdo camera-ready pdf\n%%EOF\n", b"\x89PNG\r\n\x1a\npage1", b"\x89PNG\r\n\x1a\npage2", subprocess.run
        def _make_run(log_content: str, blg_content: str = CLEAN_BIBTEX_BLG):
            def _fake_run(cmd, cwd=None, env=None, **kw):
                exe = Path(cmd[0]).name
                if exe == "uname": return real_run(cmd, cwd=cwd, env=env, **kw)
                if exe == "pdflatex": assert cwd is not None; (Path(cwd) / "shobdo_paper.log").write_text(log_content, encoding="utf-8"); (Path(cwd) / "shobdo_paper.pdf").write_bytes(fake_pdf); return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")
                if exe == "bibtex": assert cwd is not None; (Path(cwd) / "shobdo_paper.blg").write_text(blg_content, encoding="utf-8"); return subprocess.CompletedProcess(cmd, 0, stdout="bibtex ok", stderr="")
                if exe == "pdfinfo": return subprocess.CompletedProcess(cmd, 0, stdout="Pages:          9\nPDF version:    1.5\n", stderr="")
                if exe == "pdftotext": return subprocess.CompletedProcess(cmd, 0, stdout="Shobdo v1.0 camera ready text.", stderr="")
                if exe == "pdftoppm": prefix = Path(cmd[-1]); Path(f"{prefix}-1.png").write_bytes(fake_p1); Path(f"{prefix}-2.png").write_bytes(fake_p2); return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                raise AssertionError(f"Unexpected command: {cmd}")
            return _fake_run

        with tempfile.TemporaryDirectory() as tmp:
            paper_copy = Path(tmp) / "paper_src"; shutil.copytree(PAPER_DIR, paper_copy); (paper_copy / "shobdo_paper.pdf").unlink(missing_ok=True); out_dir = Path(tmp) / "out_ok"
            with mock.patch.object(compiler.shutil, "which", side_effect=_fake_which), mock.patch.object(compiler.subprocess, "run", side_effect=_make_run(CLEAN_PDFLATEX_LOG)):
                audit = compiler.compile_paper_pdf(paper_dir=paper_copy, out_dir=out_dir, tex_file="shobdo_paper.tex", install_texlive=False, dry_run=False)
            self.assertTrue(audit["ok"] and (audit["mode"], [p["name"] for p in audit["compile"]["passes"]]) == ("compile", ["pdflatex_pass_1", "bibtex_pass_2", "pdflatex_pass_3", "pdflatex_pass_4"]))
            self.assertTrue(all(not (paper_copy / r).exists() for r in ("shobdo_paper.pdf", "shobdo_paper.log", "shobdo_paper.aux")) and (out_dir / "shobdo_paper.pdf").is_file() and (out_dir / "page_01.png").is_file() and (out_dir / "page_02.png").is_file())
            self.assertEqual((audit["pdf"]["published"], audit["pdf"]["bytes"], audit["pdf"]["sha256"], audit["pdf"]["page_count"], [p["filename"] for p in audit["previews"]]), (True, len(fake_pdf), hashlib.sha256(fake_pdf).hexdigest(), 9, ["page_01.png", "page_02.png"]))
            for sub, log_s, strict in (("out_fail_ref", "LaTeX Warning: Reference `tab:missing' on page 2 undefined on input line 10.\nLaTeX Warning: There were undefined references.\nOutput written on shobdo_paper.pdf (9 pages, 200000 bytes).\n", False), ("out_strict_warn", "Overfull \\hbox (11.5pt too wide) in paragraph at lines 5--9\nOutput written on shobdo_paper.pdf (9 pages, 200000 bytes).\n", True)):
                od = Path(tmp) / sub
                with mock.patch.object(compiler.shutil, "which", side_effect=_fake_which), mock.patch.object(compiler.subprocess, "run", side_effect=_make_run(log_s)):
                    res_a = compiler.compile_paper_pdf(paper_dir=paper_copy, out_dir=od, install_texlive=False, strict_warnings=strict, dry_run=False)
                self.assertFalse(res_a["ok"] or res_a["pdf"]["published"] or (od / "shobdo_paper.pdf").exists())

    def test_ensure_texlive_installed_uses_noninteractive_apt(self) -> None:
        calls, state = [], {"installed": False}
        _which = lambda name: "/usr/bin/apt-get" if name == "apt-get" else ("/usr/bin/pdflatex" if name == "pdflatex" and state["installed"] else None)
        def _run(cmd, env=None, capture_output=True, text=True, timeout=None, check=False):
            calls.append((list(cmd), dict(env or {}))); state["installed"] = state["installed"] or ("install" in cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        with mock.patch.object(compiler.sys, "platform", "linux"), mock.patch.object(compiler.os, "geteuid", return_value=0), mock.patch.object(compiler.shutil, "which", side_effect=_which), mock.patch.object(compiler.subprocess, "run", side_effect=_run):
            res = compiler.ensure_texlive_installed()
        self.assertEqual((res["attempted"], res["installed"], res["returncode"], len(calls), calls[0][1].get("DEBIAN_FRONTEND"), calls[1][1].get("DEBIAN_FRONTEND")), (True, True, 0, 2, "noninteractive", "noninteractive"))
        for pkg in ("texlive-latex-base", "texlive-latex-recommended", "texlive-latex-extra", "texlive-fonts-recommended", "poppler-utils"): self.assertIn(pkg, calls[1][0])


if __name__ == "__main__":
    unittest.main()
