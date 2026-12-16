#!/usr/bin/env python3
"""Colab Camera-Ready LaTeX PDF Compilation & Audit Script for Shobdo v1.0."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import importlib.util
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path("/content/shobdo/repo") if Path("/content/shobdo/repo").is_dir() else Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts._train_core import sha256_file, write_strict_json  # noqa: E402

SCHEMA_VERSION, DEFAULT_PAPER_DIR, DEFAULT_OUT_DIR = 1, Path("paper"), Path("/content/shobdo/out")
DEFAULT_TEX_FILE, AUDIT_JSON_FILENAME = "shobdo_paper.tex", "paper_compile_audit_v1.json"
TEXLIVE_APT_PACKAGES: tuple[str, ...] = ("texlive-latex-base", "texlive-latex-recommended", "texlive-latex-extra", "texlive-fonts-recommended", "poppler-utils")

_DOCUMENTCLASS_RE = re.compile(r"\\documentclass(?:\[[^\]]*\])?\{[^}]+\}")
_BEGIN_DOC_RE, _END_DOC_RE = re.compile(r"\\begin\{document\}"), re.compile(r"\\end\{document\}")
_INPUT_RE = re.compile(r"\\(?:input|include)\{([^}]+)\}")
_BIBLIOGRAPHY_RE = re.compile(r"\\bibliography\{([^}]+)\}")
_ADDBIBRESOURCE_RE = re.compile(r"\\addbibresource(?:\[[^\]]*\])?\{([^}]+)\}")
_BIB_ENTRY_RE = re.compile(r"@([A-Za-z]+)\s*[\{\(]\s*([^,\s]+)\s*,")
_CITE_RE = re.compile(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}")
_LABEL_RE = re.compile(r"\\label\{([^}]+)\}")
_REF_RE = re.compile(r"\\(?:page|eq|auto|c|C)?ref\{([^}]+)\}")
_ENV_RE = re.compile(r"\\(begin|end)\{([A-Za-z0-9*]+)\}")
_VERB_RE = re.compile(r"\\verb\*?([^\s])[^\n]*?\1")
_UNRESOLVED_MARKER_RE = re.compile(r"\b(?:TODO|TBD)\b|\?\?\?", re.IGNORECASE)
_MACRO_DEF_RE = re.compile(r"\\newcommand\{\\(Shobdo[A-Za-z0-9]+)\}\{([^}]*)\}")
_MACRO_USE_RE = re.compile(r"\\(Shobdo[A-Za-z0-9]+)\b")
_UNDEF_REF_RE = re.compile(r"(?:LaTeX|Package\s+\w+)\s+Warning:\s*Reference\s+[`']([^`']+)'\s+(?:on\s+page\s+\S+\s+)?undefined", re.MULTILINE)
_UNDEF_REF_SUMMARY_RE = re.compile(r"LaTeX\s+Warning:\s*There\s+were\s+undefined\s+references\.", re.MULTILINE)
_UNDEF_CITE_RE = re.compile(r"(?:LaTeX|Package\s+\w+)\s+Warning:\s*Citation\s+[`']([^`']+)'\s+(?:on\s+page\s+\S+\s+)?undefined", re.MULTILINE)
_UNDEF_CITE_SUMMARY_RE = re.compile(r"LaTeX\s+Warning:\s*There\s+were\s+undefined\s+citations\.", re.MULTILINE)
_MULTIPLY_DEF_LABEL_RE = re.compile(r"LaTeX\s+Warning:\s*Label\s+[`']([^`']+)'\s+multiply\s+defined\.", re.MULTILINE)
_RERUN_WARNING_RE = re.compile(r"LaTeX\s+Warning:\s*(?:Label\(s\)\s+may\s+have\s+changed|Rerun\s+to\s+get)", re.MULTILINE)
_OVERFULL_HBOX_RE = re.compile(r"Overfull\s+\\hbox\s+\(([0-9]+(?:\.[0-9]+)?)pt\s+too\s+wide\)(.*)")
_OVERFULL_VBOX_RE = re.compile(r"Overfull\s+\\vbox\s+\(([0-9]+(?:\.[0-9]+)?)pt\s+too\s+high\)(.*)")
_UNDERFULL_HBOX_RE = re.compile(r"Underfull\s+\\hbox\s+\(badness\s+(\d+)\)(.*)")
_MISSING_CHAR_RE = re.compile(r"Missing\s+character:\s*(.+)")
_OUTPUT_WRITTEN_RE = re.compile(r"Output\s+written\s+on\s+(.+?)\s*\((\d+)\s+pages?,\s*(\d+)\s+bytes\)\.", re.DOTALL)
_QUESTION_PLACEHOLDER_RE, _PDF_TEXT_PLACEHOLDER_RE = re.compile(r"\?\?+"), re.compile(r"\?\?+|\[\?\]")
_GENERIC_LATEX_WARN_RE = re.compile(r"^(?:LaTeX|Package\s+\S+|Class\s+\S+)\s+Warning:\s*(.+)$")
_BIBTEX_ERR_COUNT_RE = re.compile(r"\(There\s+(?:was|were)\s+(\d+)\s+error\s+messages?\)")
_BIBTEX_WARN_COUNT_RE = re.compile(r"\(There\s+(?:was|were)\s+(\d+)\s+warnings?\)")
_BIBTEX_USED_ENTRIES_RE = re.compile(r"You've\s+used\s+(\d+)\s+entr(?:y|ies)")
_BIBTEX_MISSING_ENTRY_RE = re.compile(r'Warning--I\s+didn\'t\s+find\s+a\s+database\s+entry\s+for\s+"([^"]+)"')
_BIBTEX_ERR_LINE_RE = re.compile(
    r"(?:---line\s+\d+\s+of\s+file|---while\s+reading\s+file|^I\s+couldn't\s+open\s+|^I\s+found\s+no\s+|"
    r"^Repeated\s+entry|^Illegal\s+|^Too\s+many\s+commas|^You're\s+missing\s+|^Database\s+entry\s+for\s+|"
    r"^White\s+space\s+in\s+argument|^Error:)"
)


def is_colab_environment() -> bool:
    """Return True when running inside a Google Colab Linux runtime."""
    if not sys.platform.startswith("linux"):
        return False
    if any(os.environ.get(v) for v in ("COLAB_RELEASE_TAG", "COLAB_GPU", "COLAB_BACKEND_VERSION", "COLAB_JUPYTER_IP")):
        return True
    try:
        if importlib.util.find_spec("google.colab") is not None:
            return True
    except (ModuleNotFoundError, ValueError):
        pass
    return Path("/content").is_dir() and Path("/datalab").is_dir()


def resolve_paper_dir(paper_dir: Path | str) -> Path:
    """Resolve --paper-dir against cwd first, then REPO_ROOT if relative."""
    p = Path(paper_dir)
    if p.is_dir():
        return p.resolve()
    if not p.is_absolute() and (cand := REPO_ROOT / p).is_dir():
        return cand.resolve()
    return p.resolve()


def _preceding_backslash_count(text: str, index: int) -> int:
    j = index - 1
    while j >= 0 and text[j] == "\\":
        j -= 1
    return index - 1 - j


def strip_latex_comments(text: str) -> str:
    """Remove unescaped LaTeX `%` comments while preserving line count and `\\%` escapes."""
    cleaned = []
    for line in text.splitlines():
        cut = next((i for i, ch in enumerate(line) if ch == "%" and _preceding_backslash_count(line, i) % 2 == 0), len(line))
        cleaned.append(line[:cut])
    return "\n".join(cleaned)


def _strip_verb_spans(text: str) -> str:
    return _VERB_RE.sub(lambda m: " " * len(m.group(0)), text)


def _line_number_at(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def _scan_ascii_and_em_dash(raw_bytes: bytes, rel_path: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    non_ascii, em_dashes = [], []
    if all(b < 0x80 for b in raw_bytes):
        return non_ascii, em_dashes
    try:
        for ln, line in enumerate(raw_bytes.decode("utf-8").splitlines(), start=1):
            for col, ch in enumerate(line, start=1):
                if (code := ord(ch)) >= 0x80:
                    snip = line[max(0, col - 21) : min(len(line), col + 20)].strip()
                    non_ascii.append({"file": rel_path, "line": ln, "col": col, "codepoint": f"U+{code:04X}", "char_repr": repr(ch), "snippet": snip})
                    if ch == "\u2014":
                        em_dashes.append({"file": rel_path, "line": ln, "col": col, "snippet": snip})
    except UnicodeDecodeError as exc:
        non_ascii.append({"file": rel_path, "line": 1, "col": exc.start + 1, "codepoint": f"BYTE:0x{raw_bytes[exc.start]:02X}", "char_repr": repr(raw_bytes[exc.start : exc.end]), "snippet": str(exc)})
    return non_ascii, em_dashes


def _check_balanced_braces(text: str, rel_path: str) -> list[dict[str, Any]]:
    san, errs, stack, ln = _strip_verb_spans(text), [], [], 1
    for i, ch in enumerate(san):
        if ch == "\n":
            ln += 1
        elif ch in "{}" and _preceding_backslash_count(san, i) % 2 == 0:
            if ch == "{":
                stack.append(ln)
            elif not stack:
                errs.append({"file": rel_path, "line": ln, "message": f"Unmatched '}}' in {rel_path}:{ln}"})
            else:
                stack.pop()
    return errs + [{"file": rel_path, "line": ol, "message": f"Unclosed '{{' opened at {rel_path}:{ol}"} for ol in stack]


def _check_balanced_environments(text: str, rel_path: str) -> list[dict[str, Any]]:
    san, errs, stack = _strip_verb_spans(text), [], []
    for m in _ENV_RE.finditer(san):
        kind, env, ln = m.group(1), m.group(2), _line_number_at(san, m.start())
        if kind == "begin":
            stack.append((env, ln))
        elif not stack:
            errs.append({"file": rel_path, "line": ln, "env": env, "message": f"Unexpected \\end{{{env}}} without matching \\begin in {rel_path}:{ln}"})
        else:
            top_e, top_l = stack.pop()
            if top_e != env:
                errs.append({"file": rel_path, "line": ln, "env": env, "message": f"Mismatched \\begin{{{top_e}}} (line {top_l}) closed by \\end{{{env}}} (line {ln}) in {rel_path}"})
    return errs + [{"file": rel_path, "line": ol, "env": oe, "message": f"Unclosed \\begin{{{oe}}} opened at {rel_path}:{ol}"} for oe, ol in stack]


def _scan_unresolved_markers(raw_text: str, rel_path: str) -> list[dict[str, Any]]:
    return [{"file": rel_path, "line": ln, "marker": m.group(0), "snippet": line.strip()[:160]} for ln, line in enumerate(raw_text.splitlines(), 1) for m in _UNRESOLVED_MARKER_RE.finditer(line)]


def run_static_latex_preflight(paper_dir: Path | str, tex_file: str = DEFAULT_TEX_FILE) -> dict[str, Any]:
    """Run pure-Python static LaTeX pre-flight audit on `tex_file` and all included files."""
    proot = Path(paper_dir).resolve()
    main_p = proot / tex_file
    struct_errs, miss_in, cycles, miss_bib, dup_bib = [], [], [], [], []
    miss_cite, dup_lbl, miss_ref, unbal_b, unbal_e = [], [], [], [], []
    non_asc, em_dash, unres, undef_mac, chk_tex, chk_bib = [], [], [], [], [], []
    bib_keys, cited_l, refs_l, bib_tgts, used_mac = [], [], [], [], []
    labels_m: dict[str, list[tuple[str, int]]] = {}
    def_mac: set[str] = set()
    has_dc = has_bd = has_ed = ord_ok = has_bib = False

    def _rel(p: Path) -> str:
        return p.relative_to(proot).as_posix() if p.is_relative_to(proot) else str(p)

    if not proot.is_dir():
        struct_errs.append(f"Paper directory does not exist: {proot}")
    elif not main_p.is_file():
        struct_errs.append(f"Main LaTeX file does not exist: {main_p}")
    else:
        visited: set[Path] = set()
        stack: list[Path] = []
        bodies: dict[str, str] = {}

        def _visit(path: Path) -> None:
            res = path.resolve()
            rel = _rel(res)
            if res in stack:
                cycles.append(" -> ".join(_rel(p) for p in [*stack, res]))
                return
            if res in visited:
                return
            visited.add(res)
            stack.append(res)
            chk_tex.append(rel)
            rb = res.read_bytes()
            na, ed = _scan_ascii_and_em_dash(rb, rel)
            non_asc.extend(na); em_dash.extend(ed)
            rt = rb.decode("utf-8", errors="replace")
            unres.extend(_scan_unresolved_markers(rt, rel))
            st = strip_latex_comments(rt)
            bodies[rel] = st
            unbal_b.extend(_check_balanced_braces(st, rel))
            unbal_e.extend(_check_balanced_environments(st, rel))
            def_mac.update(mn for mn, _ in _MACRO_DEF_RE.findall(st))
            for m in _MACRO_USE_RE.finditer(st):
                if "\\newcommand{" not in st[max(0, m.start() - 16) : m.start()]:
                    used_mac.append((rel, _line_number_at(st, m.start()), m.group(1)))
            for m in _LABEL_RE.finditer(st):
                if lbl := m.group(1).strip():
                    labels_m.setdefault(lbl, []).append((rel, _line_number_at(st, m.start())))
            for m in _REF_RE.finditer(st):
                if key := m.group(1).strip():
                    refs_l.append((rel, _line_number_at(st, m.start()), m.group(0), key))
            for m in _CITE_RE.finditer(st):
                ln = _line_number_at(st, m.start())
                cited_l.extend((rel, ln, k) for rk in m.group(1).split(",") if (k := rk.strip()) and k != "*")
            for m in _BIBLIOGRAPHY_RE.finditer(st):
                ln = _line_number_at(st, m.start())
                bib_tgts.extend((rel, ln, s) for rb_ in m.group(1).split(",") if (s := rb_.strip()))
            for m in _ADDBIBRESOURCE_RE.finditer(st):
                if s := m.group(1).strip():
                    bib_tgts.append((rel, _line_number_at(st, m.start()), s))
            for m in _INPUT_RE.finditer(st):
                tgt, ln = m.group(1).strip(), _line_number_at(st, m.start())
                tr = tgt if tgt.endswith(".tex") else f"{tgt}.tex"
                cand = proot / tr
                _visit(cand) if cand.is_file() else miss_in.append({"source": rel, "line": ln, "target": tgt, "expected_path": tr})
            stack.pop()

        _visit(main_p)
        mb = bodies.get(_rel(main_p.resolve()), "")
        mrel = _rel(main_p.resolve())
        dc_m, bd_m, ed_m = list(_DOCUMENTCLASS_RE.finditer(mb)), list(_BEGIN_DOC_RE.finditer(mb)), list(_END_DOC_RE.finditer(mb))
        has_dc, has_bd, has_ed = bool(dc_m), len(bd_m) == 1, len(ed_m) == 1
        if not has_dc:
            struct_errs.append(f"Missing \\documentclass in {mrel}")
        for tag_n, ms in (("\\begin{document}", bd_m), ("\\end{document}", ed_m)):
            if not ms:
                struct_errs.append(f"Missing {tag_n} in {mrel}")
            elif len(ms) > 1:
                struct_errs.append(f"Multiple {tag_n} declarations ({len(ms)}) in {mrel}")
        if has_dc and has_bd and has_ed:
            ord_ok = dc_m[0].start() < bd_m[0].start() < ed_m[0].start()
            if not ord_ok:
                struct_errs.append(f"Invalid document structure ordering in {mrel} (\\documentclass must precede \\begin{{document}} which must precede \\end{{document}})")

        has_bib = bool(bib_tgts)
        res_bibs, seen_b = [], set()
        for srel, ln, tgt in bib_tgts:
            brel = tgt if tgt.endswith(".bib") else f"{tgt}.bib"
            bp = (proot / brel).resolve()
            if not bp.is_file():
                miss_bib.append({"source": srel, "line": ln, "target": tgt, "expected_path": brel})
            elif bp not in seen_b:
                seen_b.add(bp); res_bibs.append(bp)
        if not bib_tgts and cited_l and (db := (proot / "references.bib").resolve()).is_file():
            res_bibs.append(db)

        all_bk: list[str] = []
        for bp in res_bibs:
            brel = _rel(bp)
            chk_bib.append(brel)
            rb = bp.read_bytes()
            na, ed = _scan_ascii_and_em_dash(rb, brel)
            non_asc.extend(na); em_dash.extend(ed)
            bt = rb.decode("utf-8", errors="replace")
            unres.extend(_scan_unresolved_markers(bt, brel))
            unbal_b.extend(_check_balanced_braces(bt, brel))
            all_bk.extend(k for et, k in _BIB_ENTRY_RE.findall(bt) if et.lower() not in {"comment", "preamble", "string"})

        dup_bib = sorted(k for k, cnt in Counter(all_bk).items() if cnt > 1)
        bset = set(all_bk)
        bib_keys = sorted(bset)
        miss_cite = [{"file": f, "line": ln, "key": k} for f, ln, k in cited_l if k not in bset]
        dup_lbl = [{"label": lbl, "locations": [f"{f}:{ln}" for f, ln in locs]} for lbl, locs in sorted(labels_m.items()) if len(locs) > 1]
        miss_ref = [{"file": f, "line": ln, "command": cmd, "key": k} for f, ln, cmd, k in refs_l if k not in labels_m]
        undef_mac = [{"file": f, "line": ln, "macro": f"\\{mn}"} for f, ln, mn in used_mac if mn not in def_mac]

    uniq_cites = sorted({k for _, _, k in cited_l})
    unused_bib = sorted(set(bib_keys) - set(uniq_cites))
    errors = [
        *struct_errs,
        *(f"Missing \\input target {x['target']!r} ({x['expected_path']}) in {x['source']}:{x['line']}" for x in miss_in),
        *(f"Circular \\input cycle detected: {c}" for c in cycles),
        *(f"Missing bibliography file {x['expected_path']!r} referenced in {x['source']}:{x['line']}" for x in miss_bib),
        *(f"Duplicate BibTeX key: {k!r}" for k in dup_bib),
        *(f"Undefined \\cite{{{x['key']}}} in {x['file']}:{x['line']}" for x in miss_cite),
        *(f"Duplicate \\label{{{x['label']}}} at {', '.join(x['locations'])}" for x in dup_lbl),
        *(f"Unresolved {x['command']} in {x['file']}:{x['line']}" for x in miss_ref),
        *(x["message"] for x in unbal_b), *(x["message"] for x in unbal_e),
        *(f"Forbidden U+2014 em-dash in {x['file']}:{x['line']}:{x['col']}" for x in em_dash),
        *(f"Non-ASCII character {x['codepoint']} in {x['file']}:{x['line']}:{x['col']}" for x in non_asc if x.get("codepoint") != "U+2014"),
        *(f"Unresolved marker {x['marker']!r} in {x['file']}:{x['line']}" for x in unres),
        *(f"Undefined macro {x['macro']} in {x['file']}:{x['line']}" for x in undef_mac),
    ]
    warnings = [f"Unused BibTeX entries in bibliography: {', '.join(unused_bib)}"] if unused_bib else []
    counts = {
        "tex_files_checked": len(chk_tex), "bib_files_checked": len(chk_bib), "bib_entries": len(bib_keys),
        "total_citations": len(cited_l), "unique_cited_keys": len(uniq_cites), "unused_bib_keys": len(unused_bib),
        "labels_defined": len(labels_m), "refs_checked": len(refs_l), "missing_inputs": len(miss_in),
        "input_cycles": len(cycles), "missing_bib_files": len(miss_bib), "duplicate_bib_keys": len(dup_bib),
        "missing_citations": len(miss_cite), "duplicate_labels": len(dup_lbl), "missing_refs": len(miss_ref),
        "unbalanced_braces": len(unbal_b), "unbalanced_environments": len(unbal_e), "non_ascii_issues": len(non_asc),
        "em_dash_issues": len(em_dash), "unresolved_markers": len(unres), "undefined_shobdo_macros": len(undef_mac),
        "error_count": len(errors), "warning_count": len(warnings),
    }
    return {
        "ok": not errors, "paper_dir": str(proot), "tex_file": tex_file, "has_documentclass": has_dc,
        "has_begin_document": has_bd, "has_end_document": has_ed, "document_order_ok": ord_ok,
        "has_bibliography": has_bib, "ascii_clean": not non_asc, "checked_tex_files": chk_tex,
        "checked_bib_files": chk_bib, "bib_keys": bib_keys, "cited_keys": uniq_cites, "unused_bib_keys": unused_bib,
        "labels_defined": sorted(labels_m), "missing_inputs": miss_in, "input_cycles": cycles,
        "missing_bib_files": miss_bib, "duplicate_bib_keys": dup_bib, "missing_citations": miss_cite,
        "duplicate_labels": dup_lbl, "missing_refs": miss_ref, "unbalanced_braces": unbal_b,
        "unbalanced_environments": unbal_e, "non_ascii_issues": non_asc, "em_dash_issues": em_dash,
        "unresolved_markers": unres, "undefined_shobdo_macros": undef_mac, "structure_errors": struct_errs,
        "counts": counts, "warnings": warnings, "errors": errors,
    }


def _unwrap_tex_79col_lines(log_text: str) -> str:
    lines = log_text.splitlines()
    merged, i = [], 0
    while i < len(lines):
        buf = lines[i]
        while len(lines[i]) == 79 and i + 1 < len(lines) and lines[i + 1] and not lines[i + 1].startswith("! "):
            i += 1
            buf += lines[i]
        merged.append(buf)
        i += 1
    return "\n".join(merged)


def parse_latex_build_log(log_text: str, blg_text: str = "") -> dict[str, Any]:
    """Deterministically parse pdflatex `.log` and BibTeX `.blg` output."""
    log_norm, blg_norm = log_text.replace("\r\n", "\n"), blg_text.replace("\r\n", "\n")
    unwrapped = _unwrap_tex_79col_lines(log_norm)
    fatal_errs, ohbox_w, miss_c, lwarns, q_ph = [], [], [], [], []
    ovbox_c = uhbox_c = 0
    no_pages = False
    for ln, raw in enumerate(log_norm.splitlines(), 1):
        if not (line := raw.strip()):
            continue
        if raw.startswith("! ") or ("LaTeX Error:" in line and not line.startswith("!")):
            fatal_errs.append(line)
        if "No pages of output." in line:
            no_pages = True
        if oh := _OVERFULL_HBOX_RE.search(line):
            ohbox_w.append({"line": ln, "overflow_pt": round(float(oh.group(1)), 5), "detail": oh.group(2).strip()})
        ovbox_c += bool(_OVERFULL_VBOX_RE.search(line))
        uhbox_c += bool(_UNDERFULL_HBOX_RE.search(line))
        if mc := _MISSING_CHAR_RE.search(line):
            miss_c.append(mc.group(1).strip())
        if _GENERIC_LATEX_WARN_RE.match(line):
            lwarns.append(line)
        if _QUESTION_PLACEHOLDER_RE.search(line):
            q_ph.append({"line": ln, "snippet": line[:160]})

    undef_refs = [m.group(1).strip() for m in _UNDEF_REF_RE.finditer(unwrapped)]
    undef_ref_c = max(len(undef_refs), int(bool(_UNDEF_REF_SUMMARY_RE.search(unwrapped))))
    undef_cites = [m.group(1).strip() for m in _UNDEF_CITE_RE.finditer(unwrapped)]
    undef_cite_c = max(len(undef_cites), int(bool(_UNDEF_CITE_SUMMARY_RE.search(unwrapped))))
    mult_lbls = [m.group(1).strip() for m in _MULTIPLY_DEF_LABEL_RE.finditer(unwrapped)]
    rerun = bool(_RERUN_WARNING_RE.search(unwrapped))
    pg_cnt = out_bytes = out_fn = None
    if outs := list(_OUTPUT_WRITTEN_RE.finditer(unwrapped)):
        lo = outs[-1]
        out_fn = re.sub(r"\s+", "", lo.group(1).strip())
        pg_cnt, out_bytes = int(lo.group(2)), int(lo.group(3))

    bib_errs, bib_warns, bib_miss, d_err, d_warn, bib_used = [], [], [], 0, 0, None
    if blg_norm.strip():
        if um := _BIBTEX_USED_ENTRIES_RE.search(blg_norm):
            bib_used = int(um.group(1))
        if em := _BIBTEX_ERR_COUNT_RE.search(blg_norm):
            d_err = int(em.group(1))
        if wm := _BIBTEX_WARN_COUNT_RE.search(blg_norm):
            d_warn = int(wm.group(1))
        for line in (l.strip() for l in blg_norm.splitlines() if l.strip()):
            if line.startswith("Warning--"):
                bib_warns.append(line)
                if mm := _BIBTEX_MISSING_ENTRY_RE.search(line):
                    bib_miss.append(mm.group(1))
            elif _BIBTEX_ERR_LINE_RE.search(line):
                bib_errs.append(line)

    berr_c, bwarn_c = max(len(bib_errs), d_err), max(len(bib_warns), d_warn)
    blocking = [msg for cond, msg in (
        (fatal_errs, f"{len(fatal_errs)} fatal LaTeX error(s)"), (no_pages, "pdflatex produced no pages of output"),
        (undef_ref_c > 0, f"{undef_ref_c} undefined reference(s)"), (undef_cite_c > 0, f"{undef_cite_c} undefined citation(s)"),
        (q_ph, f"{len(q_ph)} '??' placeholder(s) in log"), (berr_c > 0, f"{berr_c} BibTeX error(s)"),
        (bib_miss, f"{len(bib_miss)} missing BibTeX database entry warning(s)"),
    ) if cond]
    ok = not blocking
    return {
        "ok": ok, "strict_warnings_ok": ok and not ohbox_w and bwarn_c == 0 and not lwarns and not miss_c and not mult_lbls and not rerun,
        "blocking_reasons": blocking, "fatal_error_count": len(fatal_errs), "fatal_errors": fatal_errs, "no_pages_of_output": no_pages,
        "undefined_reference_count": undef_ref_c, "undefined_references": undef_refs, "undefined_citation_count": undef_cite_c,
        "undefined_citations": undef_cites, "multiply_defined_labels": mult_lbls, "rerun_needed": rerun,
        "question_mark_placeholder_count": len(q_ph), "question_mark_placeholders": q_ph, "overfull_hbox_count": len(ohbox_w),
        "max_overfull_hbox_pt": round(max((x["overflow_pt"] for x in ohbox_w), default=0.0), 5), "overfull_hbox_warnings": ohbox_w,
        "overfull_vbox_count": ovbox_c, "underfull_hbox_count": uhbox_c, "missing_character_count": len(miss_c),
        "missing_characters": miss_c, "latex_warning_count": len(lwarns), "latex_warnings": lwarns,
        "bibtex_entries_used": bib_used, "bibtex_error_count": berr_c, "bibtex_errors": bib_errs,
        "bibtex_warning_count": bwarn_c, "bibtex_warnings": bib_warns, "bibtex_missing_entries": bib_miss,
        "page_count": pg_cnt, "output_bytes_from_log": out_bytes, "output_filename_from_log": out_fn,
    }


def ensure_texlive_installed(*, packages: tuple[str, ...] = TEXLIVE_APT_PACKAGES, timeout_s: int = 600) -> dict[str, Any]:
    """Install TeX Live + poppler-utils non-interactively via apt-get on Linux."""
    res: dict[str, Any] = {"attempted": False, "installed": False, "packages": list(packages), "returncode": None, "elapsed_s": 0.0, "error": None}
    if shutil.which("pdflatex") is not None:
        return res | {"installed": True}
    if not sys.platform.startswith("linux") or shutil.which("apt-get") is None:
        return res | {"error": "apt-get is unavailable on this platform; install TeX Live manually."}
    prefix: list[str] = []
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        if shutil.which("sudo") is None:
            return res | {"error": "Non-root user without sudo cannot run apt-get install."}
        prefix = ["sudo", "-n"]
    env, t0, res["attempted"] = {**os.environ, "DEBIAN_FRONTEND": "noninteractive"}, time.monotonic(), True
    try:
        print(f"[paper-pdf] Installing TeX Live packages via apt-get: {' '.join(packages)}", flush=True)
        for step, cmd in (("update", [*prefix, "apt-get", "update", "-qq"]), ("install", [*prefix, "apt-get", "install", "-y", "-qq", "--no-install-recommends", *packages])):
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s, check=False)
            res["returncode"], res["elapsed_s"] = proc.returncode, round(time.monotonic() - t0, 3)
            if proc.returncode != 0:
                res["error"] = f"apt-get {step} failed (rc={proc.returncode}): {proc.stderr.strip()[-400:]}"
                return res
        res["installed"] = shutil.which("pdflatex") is not None
        if not res["installed"]:
            res["error"] = "apt-get install succeeded, but pdflatex is still not on PATH."
    except subprocess.TimeoutExpired:
        res["elapsed_s"], res["error"] = round(time.monotonic() - t0, 3), f"apt-get TeX Live installation timed out after {timeout_s}s."
    except OSError as exc:
        res["elapsed_s"], res["error"] = round(time.monotonic() - t0, 3), f"apt-get execution failed: {exc}"
    return res


def extract_pdf_info(pdf_path: Path) -> dict[str, Any]:
    """Inspect a PDF with `pdfinfo` when available."""
    info: dict[str, Any] = {"available": False, "pages": None, "pdf_version": None, "page_size": None, "title": None, "error": None}
    if (bin_p := shutil.which("pdfinfo")) is None or not pdf_path.is_file():
        return info
    info["available"] = True
    try:
        proc = subprocess.run([bin_p, str(pdf_path)], capture_output=True, text=True, timeout=30, check=False)
        if proc.returncode != 0:
            return info | {"error": proc.stderr.strip() or f"pdfinfo exited with rc={proc.returncode}"}
        for line in proc.stdout.splitlines():
            if ":" in line:
                k, v = (p.strip() for p in line.split(":", 1))
                kl = k.lower()
                if kl == "pages":
                    try:
                        info["pages"] = int(v)
                    except ValueError:
                        pass
                elif kl in ("pdf version", "page size") or (kl == "title" and v):
                    info[kl.replace(" ", "_")] = v
    except (OSError, subprocess.TimeoutExpired) as exc:
        info["error"] = str(exc)
    return info


def scan_pdf_text_placeholders(pdf_path: Path) -> int | None:
    """Use `pdftotext` (if installed) to count `??` / `[?]` placeholders in rendered PDF text."""
    if (bin_p := shutil.which("pdftotext")) is None or not pdf_path.is_file():
        return None
    try:
        proc = subprocess.run([bin_p, str(pdf_path), "-"], capture_output=True, text=True, timeout=30, check=False)
        return len(_PDF_TEXT_PLACEHOLDER_RE.findall(proc.stdout)) if proc.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def render_pdf_previews(pdf_path: Path, out_dir: Path, *, max_pages: int = 2, dpi: int = 150, total_pages: int | None = None) -> list[dict[str, Any]]:
    """Render deterministic `page_01.png`, `page_02.png` previews via `pdftoppm` if available."""
    if (bin_p := shutil.which("pdftoppm")) is None or not pdf_path.is_file() or max_pages <= 0:
        return []
    last_page = max_pages if total_pages is None else min(max_pages, max(1, total_pages))
    out_dir.mkdir(parents=True, exist_ok=True)
    previews: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="shobdo_pdf_preview_") as td:
        proc = subprocess.run([bin_p, "-png", "-r", str(dpi), "-f", "1", "-l", str(last_page), str(pdf_path), str(Path(td) / "preview")], capture_output=True, text=True, timeout=120, check=False)
        if proc.returncode != 0:
            return []
        rendered = sorted(Path(td).glob("preview-*.png"), key=lambda p: (int(m.group(1)) if (m := re.search(r"-(\d+)\.png$", p.name)) else 999999, p.name))
        for idx, src in enumerate(rendered, 1):
            dname = f"page_{idx:02d}.png"
            dp, tmp = out_dir / dname, out_dir / f".{dname}.tmp.{os.getpid()}"
            shutil.copy2(src, tmp); os.replace(tmp, dp)
            previews.append({"page": idx, "filename": dname, "path": str(dp), "bytes": dp.stat().st_size, "sha256": sha256_file(dp), "dpi": dpi})
    return previews


def _run_build_pass(name: str, cmd: list[str], cwd: Path, env: dict[str, str], timeout_s: int = 180) -> dict[str, Any]:
    t0 = time.monotonic()
    try:
        proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout_s, check=False)
        return {"name": name, "cmd": cmd, "returncode": proc.returncode, "elapsed_s": round(time.monotonic() - t0, 3), "stdout_tail": proc.stdout[-1200:] if proc.stdout else "", "stderr_tail": proc.stderr[-1200:] if proc.stderr else "", "timed_out": False}
    except subprocess.TimeoutExpired:
        return {"name": name, "cmd": cmd, "returncode": 124, "elapsed_s": round(time.monotonic() - t0, 3), "stdout_tail": "", "stderr_tail": f"Pass {name} timed out after {timeout_s}s.", "timed_out": True}
    except OSError as exc:
        return {"name": name, "cmd": cmd, "returncode": 127, "elapsed_s": round(time.monotonic() - t0, 3), "stdout_tail": "", "stderr_tail": str(exc), "timed_out": False}


def compile_paper_pdf(
    paper_dir: Path | str = DEFAULT_PAPER_DIR, out_dir: Path | str = DEFAULT_OUT_DIR, *,
    tex_file: str = DEFAULT_TEX_FILE, install_texlive: bool | None = None,
    strict_warnings: bool = False, dry_run: bool = False, preview_pages: int = 2,
    preview_dpi: int = 150, pass_timeout_s: int = 180,
) -> dict[str, Any]:
    """Run static pre-flight audit and (unless dry_run) full 4-pass LaTeX PDF compilation."""
    t0, r_paper, r_out = time.monotonic(), resolve_paper_dir(paper_dir), Path(out_dir).resolve()
    r_out.mkdir(parents=True, exist_ok=True)
    colab, preflight = is_colab_environment(), run_static_latex_preflight(r_paper, tex_file=tex_file)
    tl_inst: dict[str, Any] = {"attempted": False, "installed": shutil.which("pdflatex") is not None, "packages": list(TEXLIVE_APT_PACKAGES), "returncode": None, "elapsed_s": 0.0, "error": None}
    cinfo: dict[str, Any] = {"executed": False, "skipped_reason": None, "passes": [], "log_audit": None, "pdf_text_placeholder_count": None, "errors": []}
    pdf_info, previews, top_errs = None, [], []

    if dry_run or not preflight["ok"]:
        cinfo["skipped_reason"] = "dry_run" if dry_run else "preflight_failed"
        if not preflight["ok"]:
            top_errs.extend(preflight["errors"])
        if dry_run and strict_warnings and preflight["warnings"]:
            top_errs.extend(f"Strict warning: {w}" for w in preflight["warnings"])
        ok = not top_errs
    else:
        if shutil.which("pdflatex") is None and (colab if install_texlive is None else bool(install_texlive)):
            tl_inst = ensure_texlive_installed()
        pl_bin, bib_bin = shutil.which("pdflatex"), shutil.which("bibtex")
        if pl_bin is None or (preflight["has_bibliography"] and bib_bin is None):
            msg = (tl_inst.get("error") or "pdflatex not found on PATH (pass --install-texlive on Linux/Colab or --dry-run).") if pl_bin is None else "bibtex not found on PATH, required by \\bibliography declaration."
            cinfo["skipped_reason"] = "pdflatex_missing" if pl_bin is None else "bibtex_missing"
            cinfo["errors"].append(msg); top_errs.append(msg); ok = False
        else:
            cinfo["executed"] = True
            stem = Path(tex_file).stem
            tex_env = {**os.environ, "max_print_line": "10000", "error_line": "254", "half_error_line": "238"}
            ignore = shutil.ignore_patterns("*.aux", "*.bbl", "*.blg", "*.log", "*.out", "*.toc", "*.lof", "*.lot", "*.fls", "*.fdb_latexmk", "*.synctex.gz", "*.pdf", "__pycache__")
            with tempfile.TemporaryDirectory(prefix="shobdo_paper_build_") as tr:
                wdir = Path(tr) / "paper"
                shutil.copytree(r_paper, wdir, ignore=ignore, dirs_exist_ok=True)
                pl_cmd = [pl_bin, "-interaction=nonstopmode", "-halt-on-error", tex_file]
                passes: list[dict[str, Any]] = [_run_build_pass("pdflatex_pass_1", pl_cmd, wdir, tex_env, timeout_s=pass_timeout_s)]
                cont = passes[0]["returncode"] == 0
                if cont:
                    if preflight["has_bibliography"]:
                        assert bib_bin is not None
                        p2 = _run_build_pass("bibtex_pass_2", [bib_bin, stem], wdir, tex_env, timeout_s=pass_timeout_s)
                        passes.append(p2); cont = p2["returncode"] == 0
                    else:
                        passes.append({"name": "bibtex_pass_2", "cmd": [], "returncode": 0, "elapsed_s": 0.0, "skipped": True, "skipped_reason": "no_bibliography"})
                for pn in ("pdflatex_pass_3", "pdflatex_pass_4"):
                    if not cont:
                        break
                    pr = _run_build_pass(pn, pl_cmd, wdir, tex_env, timeout_s=pass_timeout_s)
                    passes.append(pr); cont = pr["returncode"] == 0
                cinfo["passes"] = passes
                lp, bp = wdir / f"{stem}.log", wdir / f"{stem}.blg"
                la = parse_latex_build_log(lp.read_text("utf-8", "replace") if lp.is_file() else "", bp.read_text("utf-8", "replace") if bp.is_file() else "")
                cinfo["log_audit"] = la
                cinfo["errors"].extend(f"Build pass {p['name']} failed with exit code {p['returncode']}" for p in passes if p["returncode"] != 0)
                if not la["ok"]:
                    cinfo["errors"].extend(la["blocking_reasons"])
                if strict_warnings and not la["strict_warnings_ok"]:
                    cinfo["errors"].append(f"Strict warnings gate failed (overfull_hbox={la['overfull_hbox_count']}, max_pt={la['max_overfull_hbox_pt']}, latex_warnings={la['latex_warning_count']}, bibtex_warnings={la['bibtex_warning_count']}, missing_chars={la['missing_character_count']}, rerun_needed={la['rerun_needed']})")
                bpdf = wdir / f"{stem}.pdf"
                pex = bpdf.is_file()
                pb = bpdf.stat().st_size if pex else 0
                if pex and pb >= 5:
                    with bpdf.open("rb") as fh:
                        vhdr = fh.read(5) == b"%PDF-"
                else:
                    vhdr = False
                if not pex or pb <= 0 or not vhdr:
                    cinfo["errors"].append(f"Compiled PDF missing or invalid: {bpdf.name} (exists={pex}, bytes={pb})")
                    pdf_info = {"filename": f"{stem}.pdf", "path": None, "published": False, "exists": pex, "valid_pdf_header": vhdr, "bytes": pb, "size_mb": round(pb / (1024 * 1024), 4), "sha256": None, "page_count": la["page_count"], "pdfinfo": None}
                else:
                    pmeta = extract_pdf_info(bpdf)
                    fpg = pmeta["pages"] if pmeta.get("pages") is not None else la["page_count"]
                    if fpg is None or fpg < 1:
                        cinfo["errors"].append("Compiled PDF reports zero or undetermined page count.")
                    phc = scan_pdf_text_placeholders(bpdf)
                    cinfo["pdf_text_placeholder_count"] = phc
                    if phc is not None and phc > 0:
                        cinfo["errors"].append(f"Rendered PDF text contains {phc} unresolved '??'/'[?]' placeholder(s).")
                    bsha, opdf = sha256_file(bpdf), r_out / f"{stem}.pdf"
                    pub = not cinfo["errors"]
                    if pub:
                        tpdf = r_out / f".{stem}.pdf.tmp.{os.getpid()}"
                        shutil.copy2(bpdf, tpdf); os.replace(tpdf, opdf)
                        previews = render_pdf_previews(opdf, r_out, max_pages=preview_pages, dpi=preview_dpi, total_pages=fpg)
                    pdf_info = {"filename": f"{stem}.pdf", "path": str(opdf) if pub else None, "published": pub, "exists": True, "valid_pdf_header": True, "bytes": pb, "size_mb": round(pb / (1024 * 1024), 4), "sha256": bsha, "page_count": fpg, "pdfinfo": pmeta}
            top_errs.extend(cinfo["errors"]); ok = not top_errs

    ap = r_out / AUDIT_JSON_FILENAME
    audit = {
        "schema_version": SCHEMA_VERSION, "tool": "colab_compile_paper_pdf", "mode": "dry_run" if dry_run else "compile",
        "ok": ok, "strict_warnings": bool(strict_warnings), "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_s": round(time.monotonic() - t0, 3), "paper_dir": str(r_paper), "tex_file": tex_file,
        "out_dir": str(r_out), "audit_json_path": str(ap),
        "environment": {"platform": platform.platform(), "python_version": platform.python_version(), "is_colab": colab, "tools": {n: shutil.which(n) for n in ("pdflatex", "bibtex", "pdfinfo", "pdftoppm", "pdftotext")}},
        "texlive_install": tl_inst, "preflight": preflight, "compile": cinfo, "pdf": pdf_info, "previews": previews, "errors": top_errs,
    }
    return write_strict_json(ap, audit)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Colab Camera-Ready LaTeX PDF Compilation & Static/Log Audit for Shobdo v1.0.")
    p.add_argument("--paper-dir", type=Path, default=DEFAULT_PAPER_DIR, help=f"Directory containing LaTeX manuscript sources (default: {DEFAULT_PAPER_DIR}).")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help=f"Output directory for PDF, previews, and {AUDIT_JSON_FILENAME} (default: {DEFAULT_OUT_DIR}).")
    p.add_argument("--tex-file", type=str, default=DEFAULT_TEX_FILE, help=f"Main .tex entry filename inside --paper-dir (default: {DEFAULT_TEX_FILE}).")
    grp = p.add_mutually_exclusive_group()
    grp.add_argument("--install-texlive", dest="install_texlive", action="store_true", default=None, help="Install TeX Live + poppler-utils via apt-get when pdflatex is missing (default: auto-enabled on Colab).")
    grp.add_argument("--no-install-texlive", dest="install_texlive", action="store_false", help="Disable automatic apt-get TeX Live installation even on Colab.")
    p.add_argument("--strict-warnings", action="store_true", default=False, help="Fail closed if any overfull \\hbox, LaTeX warning, BibTeX warning, or missing char occurs.")
    p.add_argument("--dry-run", action="store_true", default=False, help="Run pure-Python static LaTeX pre-flight audit and emit audit JSON without invoking pdflatex.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    audit = compile_paper_pdf(paper_dir=args.paper_dir, out_dir=args.out_dir, tex_file=args.tex_file, install_texlive=args.install_texlive, strict_warnings=args.strict_warnings, dry_run=args.dry_run)
    pf = audit["preflight"]["counts"]
    print(f"[paper-pdf] {'OK' if audit['ok'] else 'FAILED'} (mode={audit['mode']}) | tex={pf['tex_files_checked']} bib={pf['bib_files_checked']} cites={pf['total_citations']} labels={pf['labels_defined']} errors={len(audit['errors'])} | audit={audit['audit_json_path']}", flush=True)
    if audit["pdf"] and audit["pdf"].get("published"):
        pdf = audit["pdf"]
        print(f"[paper-pdf] PDF: {pdf['path']} ({pdf['page_count']} pages, {pdf['bytes']} bytes, sha256={pdf['sha256'][:16]}...)", flush=True)
    if audit["previews"]:
        print(f"[paper-pdf] Previews: {', '.join(p['filename'] for p in audit['previews'])}", flush=True)
    if not audit["ok"]:
        for err in audit["errors"]:
            print(f"[paper-pdf] ERROR: {err}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
