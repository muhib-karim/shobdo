#!/usr/bin/env python3
"""Colab Camera-Ready LaTeX PDF Compilation & Audit Script for Shobdo v1.0.

Performs:
  1. Pure-Python static LaTeX pre-flight audit (`run_static_latex_preflight`) across the
     main manuscript, every recursively included `\\input{...}` / `\\include{...}` file,
     and all referenced `.bib` databases (works with zero TeX installation in `--dry-run`).
  2. Optional non-interactive TeX Live + poppler-utils installation on Google Colab Linux
     when `pdflatex` is missing.
  3. Isolated 4-pass compilation (`pdflatex`, `bibtex`, `pdflatex`, `pdflatex`) in a clean
     temporary copy so the source tree remains spotless.
  4. Deterministic pure-Python log/BibTeX parser (`parse_latex_build_log`) that fails closed
     on any LaTeX fatal error, undefined reference, undefined citation, `??` placeholder,
     BibTeX error, or missing/corrupt PDF (and optionally on warnings via `--strict-warnings`).
  5. SHA-256 PDF publication, optional `pdftoppm` 150-DPI page previews (`page_01.png`,
     `page_02.png`), and strict finite JSON audit output (`paper_compile_audit_v1.json`).
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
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

REPO_ROOT = (
    Path("/content/shobdo/repo")
    if Path("/content/shobdo/repo").is_dir()
    else Path(__file__).resolve().parents[1]
)

SCHEMA_VERSION = 1
DEFAULT_PAPER_DIR = Path("paper")
DEFAULT_OUT_DIR = Path("/content/shobdo/out")
DEFAULT_TEX_FILE = "shobdo_paper.tex"
AUDIT_JSON_FILENAME = "paper_compile_audit_v1.json"

TEXLIVE_APT_PACKAGES: tuple[str, ...] = (
    "texlive-latex-base",
    "texlive-latex-recommended",
    "texlive-latex-extra",
    "texlive-fonts-recommended",
    "poppler-utils",
)

# Static pre-flight regexes
_DOCUMENTCLASS_RE = re.compile(r"\\documentclass(?:\[[^\]]*\])?\{[^}]+\}")
_BEGIN_DOC_RE = re.compile(r"\\begin\{document\}")
_END_DOC_RE = re.compile(r"\\end\{document\}")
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

# Build log / BibTeX log regexes
_UNDEF_REF_RE = re.compile(
    r"(?:LaTeX|Package\s+\w+)\s+Warning:\s*Reference\s+[`']([^`']+)'\s+(?:on\s+page\s+\S+\s+)?undefined",
    re.MULTILINE,
)
_UNDEF_REF_SUMMARY_RE = re.compile(
    r"LaTeX\s+Warning:\s*There\s+were\s+undefined\s+references\.",
    re.MULTILINE,
)
_UNDEF_CITE_RE = re.compile(
    r"(?:LaTeX|Package\s+\w+)\s+Warning:\s*Citation\s+[`']([^`']+)'\s+(?:on\s+page\s+\S+\s+)?undefined",
    re.MULTILINE,
)
_UNDEF_CITE_SUMMARY_RE = re.compile(
    r"(?:LaTeX|Package\s+\w+)\s+Warning:\s*There\s+were\s+undefined\s+citations\.",
    re.MULTILINE,
)
_MULTIPLY_DEF_LABEL_RE = re.compile(
    r"LaTeX\s+Warning:\s*Label\s+[`']([^`']+)'\s+multiply\s+defined\.",
    re.MULTILINE,
)
_RERUN_WARNING_RE = re.compile(
    r"LaTeX\s+Warning:\s*(?:Label\(s\)\s+may\s+have\s+changed|Rerun\s+to\s+get)",
    re.MULTILINE,
)
_OVERFULL_HBOX_RE = re.compile(
    r"Overfull\s+\\hbox\s+\(([0-9]+(?:\.[0-9]+)?)pt\s+too\s+wide\)(.*)"
)
_OVERFULL_VBOX_RE = re.compile(
    r"Overfull\s+\\vbox\s+\(([0-9]+(?:\.[0-9]+)?)pt\s+too\s+high\)(.*)"
)
_UNDERFULL_HBOX_RE = re.compile(r"Underfull\s+\\hbox\s+\(badness\s+(\d+)\)(.*)")
_MISSING_CHAR_RE = re.compile(r"Missing\s+character:\s*(.+)")
_OUTPUT_WRITTEN_RE = re.compile(
    r"Output\s+written\s+on\s+(.+?)\s*\((\d+)\s+pages?,\s*(\d+)\s+bytes\)\.",
    re.DOTALL,
)
_QUESTION_PLACEHOLDER_RE = re.compile(r"\?\?+")
_PDF_TEXT_PLACEHOLDER_RE = re.compile(r"\?\?+|\[\?\]")
_GENERIC_LATEX_WARN_RE = re.compile(
    r"^(?:LaTeX|Package\s+\S+|Class\s+\S+)\s+Warning:\s*(.+)$"
)

_BIBTEX_ERR_COUNT_RE = re.compile(r"\(There\s+(?:was|were)\s+(\d+)\s+error\s+messages?\)")
_BIBTEX_WARN_COUNT_RE = re.compile(r"\(There\s+(?:was|were)\s+(\d+)\s+warnings?\)")
_BIBTEX_USED_ENTRIES_RE = re.compile(r"You've\s+used\s+(\d+)\s+entr(?:y|ies)")
_BIBTEX_MISSING_ENTRY_RE = re.compile(
    r'Warning--I\s+didn\'t\s+find\s+a\s+database\s+entry\s+for\s+"([^"]+)"'
)
_BIBTEX_ERR_LINE_RE = re.compile(
    r"(?:---line\s+\d+\s+of\s+file|---while\s+reading\s+file|"
    r"^I\s+couldn't\s+open\s+|^I\s+found\s+no\s+|"
    r"^Repeated\s+entry|^Illegal\s+|^Too\s+many\s+commas|"
    r"^You're\s+missing\s+|^Database\s+entry\s+for\s+|^White\s+space\s+in\s+argument|"
    r"^Error:)",
)


def sanitize_json_value(value: Any) -> Any:
    """Recursively replace non-finite floats with None so strict JSON never fails."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, int):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json_value(v) for v in value]
    return value


def write_strict_json(path: Path, payload: Any) -> Any:
    """Sanitize non-finite values and atomically write strict JSON (allow_nan=False)."""
    clean = sanitize_json_value(payload)
    text = json.dumps(clean, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return clean


def sha256_file(path: Path) -> str:
    """Return lowercase SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def is_colab_environment() -> bool:
    """Return True when running inside a Google Colab Linux runtime."""
    if not sys.platform.startswith("linux"):
        return False
    if any(
        os.environ.get(var)
        for var in ("COLAB_RELEASE_TAG", "COLAB_GPU", "COLAB_BACKEND_VERSION", "COLAB_JUPYTER_IP")
    ):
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
    if not p.is_absolute():
        candidate = REPO_ROOT / p
        if candidate.is_dir():
            return candidate.resolve()
    return p.resolve()


def _preceding_backslash_count(text: str, index: int) -> int:
    count = 0
    j = index - 1
    while j >= 0 and text[j] == "\\":
        count += 1
        j -= 1
    return count


def strip_latex_comments(text: str) -> str:
    """Remove unescaped LaTeX `%` comments while preserving line count and `\\%` escapes."""
    cleaned: list[str] = []
    for line in text.splitlines():
        cut = len(line)
        i = 0
        while i < len(line):
            if line[i] == "%" and _preceding_backslash_count(line, i) % 2 == 0:
                cut = i
                break
            i += 1
        cleaned.append(line[:cut])
    return "\n".join(cleaned)


def _strip_verb_spans(text: str) -> str:
    """Replace inline \\verb|...| spans with equal-length spaces so braces inside them are ignored."""
    return _VERB_RE.sub(lambda m: " " * len(m.group(0)), text)


def _line_number_at(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def _scan_ascii_and_em_dash(raw_bytes: bytes, rel_path: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Check raw bytes for any non-ASCII byte (>= 0x80) and specifically U+2014 em-dashes."""
    non_ascii: list[dict[str, Any]] = []
    em_dashes: list[dict[str, Any]] = []
    if all(b < 0x80 for b in raw_bytes):
        return non_ascii, em_dashes

    try:
        decoded = raw_bytes.decode("utf-8")
        for lineno, line in enumerate(decoded.splitlines(), start=1):
            for col, ch in enumerate(line, start=1):
                code = ord(ch)
                if code >= 0x80:
                    snippet = line[max(0, col - 21) : min(len(line), col + 20)].strip()
                    item = {
                        "file": rel_path,
                        "line": lineno,
                        "col": col,
                        "codepoint": f"U+{code:04X}",
                        "char_repr": repr(ch),
                        "snippet": snippet,
                    }
                    non_ascii.append(item)
                    if ch == "\u2014":
                        em_dashes.append(
                            {
                                "file": rel_path,
                                "line": lineno,
                                "col": col,
                                "snippet": snippet,
                            }
                        )
    except UnicodeDecodeError as exc:
        non_ascii.append(
            {
                "file": rel_path,
                "line": 1,
                "col": exc.start + 1,
                "codepoint": f"BYTE:0x{raw_bytes[exc.start]:02X}",
                "char_repr": repr(raw_bytes[exc.start : exc.end]),
                "snippet": str(exc),
            }
        )
    return non_ascii, em_dashes


def _check_balanced_braces(text: str, rel_path: str) -> list[dict[str, Any]]:
    """Verify balanced `{` / `}` accounting for escaped `\\{` / `\\}` and `\\verb` spans."""
    sanitized = _strip_verb_spans(text)
    errors: list[dict[str, Any]] = []
    stack: list[int] = []
    lineno = 1
    for i, ch in enumerate(sanitized):
        if ch == "\n":
            lineno += 1
            continue
        if ch == "{" and _preceding_backslash_count(sanitized, i) % 2 == 0:
            stack.append(lineno)
        elif ch == "}" and _preceding_backslash_count(sanitized, i) % 2 == 0:
            if not stack:
                errors.append(
                    {
                        "file": rel_path,
                        "line": lineno,
                        "message": f"Unmatched '}}' in {rel_path}:{lineno}",
                    }
                )
            else:
                stack.pop()
    for open_line in stack:
        errors.append(
            {
                "file": rel_path,
                "line": open_line,
                "message": f"Unclosed '{{' opened at {rel_path}:{open_line}",
            }
        )
    return errors


def _check_balanced_environments(text: str, rel_path: str) -> list[dict[str, Any]]:
    """Verify balanced `\\begin{env}...\\end{env}` pairs inside a comment-stripped TeX file."""
    sanitized = _strip_verb_spans(text)
    errors: list[dict[str, Any]] = []
    stack: list[tuple[str, int]] = []
    for match in _ENV_RE.finditer(sanitized):
        kind, env = match.group(1), match.group(2)
        lineno = _line_number_at(sanitized, match.start())
        if kind == "begin":
            stack.append((env, lineno))
        else:
            if not stack:
                errors.append(
                    {
                        "file": rel_path,
                        "line": lineno,
                        "env": env,
                        "message": f"Unexpected \\end{{{env}}} without matching \\begin in {rel_path}:{lineno}",
                    }
                )
            else:
                top_env, top_line = stack.pop()
                if top_env != env:
                    errors.append(
                        {
                            "file": rel_path,
                            "line": lineno,
                            "env": env,
                            "message": (
                                f"Mismatched \\begin{{{top_env}}} (line {top_line}) "
                                f"closed by \\end{{{env}}} (line {lineno}) in {rel_path}"
                            ),
                        }
                    )
    for open_env, open_line in stack:
        errors.append(
            {
                "file": rel_path,
                "line": open_line,
                "env": open_env,
                "message": f"Unclosed \\begin{{{open_env}}} opened at {rel_path}:{open_line}",
            }
        )
    return errors


def _scan_unresolved_markers(raw_text: str, rel_path: str) -> list[dict[str, Any]]:
    """Scan lines for unresolved TODO, TBD, or ??? markers."""
    found: list[dict[str, Any]] = []
    for lineno, line in enumerate(raw_text.splitlines(), start=1):
        for match in _UNRESOLVED_MARKER_RE.finditer(line):
            found.append(
                {
                    "file": rel_path,
                    "line": lineno,
                    "marker": match.group(0),
                    "snippet": line.strip()[:160],
                }
            )
    return found


def run_static_latex_preflight(
    paper_dir: Path | str,
    tex_file: str = DEFAULT_TEX_FILE,
) -> dict[str, Any]:
    """Run pure-Python static LaTeX pre-flight audit on `tex_file` and all included files."""
    paper_root = Path(paper_dir).resolve()
    main_path = paper_root / tex_file

    structure_errors: list[str] = []
    missing_inputs: list[dict[str, Any]] = []
    input_cycles: list[str] = []
    missing_bib_files: list[dict[str, Any]] = []
    duplicate_bib_keys: list[str] = []
    missing_citations: list[dict[str, Any]] = []
    duplicate_labels: list[dict[str, Any]] = []
    missing_refs: list[dict[str, Any]] = []
    unbalanced_braces: list[dict[str, Any]] = []
    unbalanced_environments: list[dict[str, Any]] = []
    non_ascii_issues: list[dict[str, Any]] = []
    em_dash_issues: list[dict[str, Any]] = []
    unresolved_markers: list[dict[str, Any]] = []
    undefined_shobdo_macros: list[dict[str, Any]] = []

    checked_tex_files: list[str] = []
    checked_bib_files: list[str] = []
    bib_keys: list[str] = []
    cited_keys_list: list[tuple[str, int, str]] = []
    labels_map: dict[str, list[tuple[str, int]]] = {}
    refs_list: list[tuple[str, int, str, str]] = []
    bib_targets: list[tuple[str, int, str]] = []
    defined_shobdo_macros: set[str] = set()
    used_shobdo_macros: list[tuple[str, int, str]] = []

    has_documentclass = False
    has_begin_document = False
    has_end_document = False
    document_order_ok = False
    has_bibliography = False

    if not paper_root.is_dir():
        structure_errors.append(f"Paper directory does not exist: {paper_root}")
    elif not main_path.is_file():
        structure_errors.append(f"Main LaTeX file does not exist: {main_path}")
    else:
        visited: set[Path] = set()
        active_stack: list[Path] = []
        tex_bodies: dict[str, str] = {}

        def _visit_tex(path: Path) -> None:
            resolved = path.resolve()
            try:
                rel = resolved.relative_to(paper_root).as_posix()
            except ValueError:
                rel = str(resolved)
            if resolved in active_stack:
                cycle_str = " -> ".join(
                    p.relative_to(paper_root).as_posix() if p.is_relative_to(paper_root) else str(p)
                    for p in [*active_stack, resolved]
                )
                input_cycles.append(cycle_str)
                return
            if resolved in visited:
                return
            visited.add(resolved)
            active_stack.append(resolved)
            checked_tex_files.append(rel)

            raw_bytes = resolved.read_bytes()
            na_issues, ed_issues = _scan_ascii_and_em_dash(raw_bytes, rel)
            non_ascii_issues.extend(na_issues)
            em_dash_issues.extend(ed_issues)

            raw_text = raw_bytes.decode("utf-8", errors="replace")
            unresolved_markers.extend(_scan_unresolved_markers(raw_text, rel))

            stripped = strip_latex_comments(raw_text)
            tex_bodies[rel] = stripped

            unbalanced_braces.extend(_check_balanced_braces(stripped, rel))
            unbalanced_environments.extend(_check_balanced_environments(stripped, rel))

            # Macros
            for macro_name, _macro_val in _MACRO_DEF_RE.findall(stripped):
                defined_shobdo_macros.add(macro_name)
            for m in _MACRO_USE_RE.finditer(stripped):
                # Skip the definition site `\newcommand{\Shobdo...}`
                prefix = stripped[max(0, m.start() - 16) : m.start()]
                if "\\newcommand{" in prefix:
                    continue
                used_shobdo_macros.append((rel, _line_number_at(stripped, m.start()), m.group(1)))

            # Labels, refs, citations, bibliographies
            for m in _LABEL_RE.finditer(stripped):
                lbl = m.group(1).strip()
                if lbl:
                    labels_map.setdefault(lbl, []).append((rel, _line_number_at(stripped, m.start())))
            for m in _REF_RE.finditer(stripped):
                key = m.group(1).strip()
                if key:
                    refs_list.append((rel, _line_number_at(stripped, m.start()), m.group(0), key))
            for m in _CITE_RE.finditer(stripped):
                lineno = _line_number_at(stripped, m.start())
                for raw_key in m.group(1).split(","):
                    key = raw_key.strip()
                    if key and key != "*":
                        cited_keys_list.append((rel, lineno, key))
            for m in _BIBLIOGRAPHY_RE.finditer(stripped):
                lineno = _line_number_at(stripped, m.start())
                for raw_bib in m.group(1).split(","):
                    stem = raw_bib.strip()
                    if stem:
                        bib_targets.append((rel, lineno, stem))
            for m in _ADDBIBRESOURCE_RE.finditer(stripped):
                lineno = _line_number_at(stripped, m.start())
                stem = m.group(1).strip()
                if stem:
                    bib_targets.append((rel, lineno, stem))

            # Recurse into \input{...} / \include{...}
            for m in _INPUT_RE.finditer(stripped):
                target = m.group(1).strip()
                lineno = _line_number_at(stripped, m.start())
                target_rel = target if target.endswith(".tex") else f"{target}.tex"
                candidate = paper_root / target_rel
                if not candidate.is_file():
                    missing_inputs.append(
                        {
                            "source": rel,
                            "line": lineno,
                            "target": target,
                            "expected_path": target_rel,
                        }
                    )
                else:
                    _visit_tex(candidate)

            active_stack.pop()

        _visit_tex(main_path)

        # Document structure validation on main tex file
        main_rel = main_path.resolve().relative_to(paper_root).as_posix()
        main_body = tex_bodies.get(main_rel, "")
        docclass_matches = list(_DOCUMENTCLASS_RE.finditer(main_body))
        begin_doc_matches = list(_BEGIN_DOC_RE.finditer(main_body))
        end_doc_matches = list(_END_DOC_RE.finditer(main_body))

        has_documentclass = len(docclass_matches) >= 1
        has_begin_document = len(begin_doc_matches) == 1
        has_end_document = len(end_doc_matches) == 1

        if not has_documentclass:
            structure_errors.append(f"Missing \\documentclass in {main_rel}")
        if len(begin_doc_matches) == 0:
            structure_errors.append(f"Missing \\begin{{document}} in {main_rel}")
        elif len(begin_doc_matches) > 1:
            structure_errors.append(f"Multiple \\begin{{document}} declarations ({len(begin_doc_matches)}) in {main_rel}")
        if len(end_doc_matches) == 0:
            structure_errors.append(f"Missing \\end{{document}} in {main_rel}")
        elif len(end_doc_matches) > 1:
            structure_errors.append(f"Multiple \\end{{document}} declarations ({len(end_doc_matches)}) in {main_rel}")

        if has_documentclass and has_begin_document and has_end_document:
            dc_pos = docclass_matches[0].start()
            bd_pos = begin_doc_matches[0].start()
            ed_pos = end_doc_matches[0].start()
            document_order_ok = dc_pos < bd_pos < ed_pos
            if not document_order_ok:
                structure_errors.append(
                    f"Invalid document structure ordering in {main_rel} "
                    "(\\documentclass must precede \\begin{document} which must precede \\end{document})"
                )

        # Bibliography discovery & parsing
        has_bibliography = len(bib_targets) > 0
        resolved_bib_paths: list[Path] = []
        seen_bib: set[Path] = set()
        for src_rel, lineno, target in bib_targets:
            bib_rel = target if target.endswith(".bib") else f"{target}.bib"
            bib_path = (paper_root / bib_rel).resolve()
            if not bib_path.is_file():
                missing_bib_files.append(
                    {
                        "source": src_rel,
                        "line": lineno,
                        "target": target,
                        "expected_path": bib_rel,
                    }
                )
            elif bib_path not in seen_bib:
                seen_bib.add(bib_path)
                resolved_bib_paths.append(bib_path)

        # Fallback: if citations exist without \bibliography, check default references.bib
        if not bib_targets and cited_keys_list:
            default_bib = (paper_root / "references.bib").resolve()
            if default_bib.is_file():
                resolved_bib_paths.append(default_bib)

        all_bib_keys_ordered: list[str] = []
        for bib_path in resolved_bib_paths:
            try:
                bib_rel = bib_path.relative_to(paper_root).as_posix()
            except ValueError:
                bib_rel = str(bib_path)
            checked_bib_files.append(bib_rel)
            bib_raw_bytes = bib_path.read_bytes()
            na_issues, ed_issues = _scan_ascii_and_em_dash(bib_raw_bytes, bib_rel)
            non_ascii_issues.extend(na_issues)
            em_dash_issues.extend(ed_issues)
            bib_text = bib_raw_bytes.decode("utf-8", errors="replace")
            unresolved_markers.extend(_scan_unresolved_markers(bib_text, bib_rel))
            unbalanced_braces.extend(_check_balanced_braces(bib_text, bib_rel))
            for entry_type, key in _BIB_ENTRY_RE.findall(bib_text):
                if entry_type.lower() in {"comment", "preamble", "string"}:
                    continue
                all_bib_keys_ordered.append(key)

        duplicate_bib_keys = sorted(k for k, cnt in Counter(all_bib_keys_ordered).items() if cnt > 1)
        bib_key_set = set(all_bib_keys_ordered)
        bib_keys = sorted(bib_key_set)

        for src_rel, lineno, key in cited_keys_list:
            if key not in bib_key_set:
                missing_citations.append({"file": src_rel, "line": lineno, "key": key})

        # Label / ref cross-checks
        for lbl, locs in sorted(labels_map.items()):
            if len(locs) > 1:
                duplicate_labels.append(
                    {
                        "label": lbl,
                        "locations": [f"{f}:{ln}" for f, ln in locs],
                    }
                )
        for src_rel, lineno, cmd, key in refs_list:
            if key not in labels_map:
                missing_refs.append({"file": src_rel, "line": lineno, "command": cmd, "key": key})

        # Custom \Shobdo* macro resolution check (only active if \Shobdo* macros are referenced)
        if used_shobdo_macros:
            for src_rel, lineno, macro_name in used_shobdo_macros:
                if macro_name not in defined_shobdo_macros:
                    undefined_shobdo_macros.append(
                        {"file": src_rel, "line": lineno, "macro": f"\\{macro_name}"}
                    )

    unique_cited_keys = sorted({k for _, _, k in cited_keys_list})
    unused_bib_keys = sorted(set(bib_keys) - set(unique_cited_keys))

    errors: list[str] = []
    errors.extend(structure_errors)
    for item in missing_inputs:
        errors.append(f"Missing \\input target {item['target']!r} ({item['expected_path']}) in {item['source']}:{item['line']}")
    for cycle in input_cycles:
        errors.append(f"Circular \\input cycle detected: {cycle}")
    for item in missing_bib_files:
        errors.append(f"Missing bibliography file {item['expected_path']!r} referenced in {item['source']}:{item['line']}")
    for key in duplicate_bib_keys:
        errors.append(f"Duplicate BibTeX key: {key!r}")
    for item in missing_citations:
        errors.append(f"Undefined \\cite{{{item['key']}}} in {item['file']}:{item['line']}")
    for item in duplicate_labels:
        errors.append(f"Duplicate \\label{{{item['label']}}} at {', '.join(item['locations'])}")
    for item in missing_refs:
        errors.append(f"Unresolved {item['command']} in {item['file']}:{item['line']}")
    for item in unbalanced_braces:
        errors.append(item["message"])
    for item in unbalanced_environments:
        errors.append(item["message"])
    for item in em_dash_issues:
        errors.append(f"Forbidden U+2014 em-dash in {item['file']}:{item['line']}:{item['col']}")
    for item in non_ascii_issues:
        if item.get("codepoint") == "U+2014":
            continue
        errors.append(f"Non-ASCII character {item['codepoint']} in {item['file']}:{item['line']}:{item['col']}")
    for item in unresolved_markers:
        errors.append(f"Unresolved marker {item['marker']!r} in {item['file']}:{item['line']}")
    for item in undefined_shobdo_macros:
        errors.append(f"Undefined macro {item['macro']} in {item['file']}:{item['line']}")

    warnings: list[str] = []
    if unused_bib_keys:
        warnings.append(f"Unused BibTeX entries in bibliography: {', '.join(unused_bib_keys)}")

    counts = {
        "tex_files_checked": len(checked_tex_files),
        "bib_files_checked": len(checked_bib_files),
        "bib_entries": len(bib_keys),
        "total_citations": len(cited_keys_list),
        "unique_cited_keys": len(unique_cited_keys),
        "unused_bib_keys": len(unused_bib_keys),
        "labels_defined": len(labels_map),
        "refs_checked": len(refs_list),
        "missing_inputs": len(missing_inputs),
        "input_cycles": len(input_cycles),
        "missing_bib_files": len(missing_bib_files),
        "duplicate_bib_keys": len(duplicate_bib_keys),
        "missing_citations": len(missing_citations),
        "duplicate_labels": len(duplicate_labels),
        "missing_refs": len(missing_refs),
        "unbalanced_braces": len(unbalanced_braces),
        "unbalanced_environments": len(unbalanced_environments),
        "non_ascii_issues": len(non_ascii_issues),
        "em_dash_issues": len(em_dash_issues),
        "unresolved_markers": len(unresolved_markers),
        "undefined_shobdo_macros": len(undefined_shobdo_macros),
        "error_count": len(errors),
        "warning_count": len(warnings),
    }

    return {
        "ok": len(errors) == 0,
        "paper_dir": str(paper_root),
        "tex_file": tex_file,
        "has_documentclass": has_documentclass,
        "has_begin_document": has_begin_document,
        "has_end_document": has_end_document,
        "document_order_ok": document_order_ok,
        "has_bibliography": has_bibliography,
        "ascii_clean": len(non_ascii_issues) == 0,
        "checked_tex_files": checked_tex_files,
        "checked_bib_files": checked_bib_files,
        "bib_keys": bib_keys,
        "cited_keys": unique_cited_keys,
        "unused_bib_keys": unused_bib_keys,
        "labels_defined": sorted(labels_map.keys()),
        "missing_inputs": missing_inputs,
        "input_cycles": input_cycles,
        "missing_bib_files": missing_bib_files,
        "duplicate_bib_keys": duplicate_bib_keys,
        "missing_citations": missing_citations,
        "duplicate_labels": duplicate_labels,
        "missing_refs": missing_refs,
        "unbalanced_braces": unbalanced_braces,
        "unbalanced_environments": unbalanced_environments,
        "non_ascii_issues": non_ascii_issues,
        "em_dash_issues": em_dash_issues,
        "unresolved_markers": unresolved_markers,
        "undefined_shobdo_macros": undefined_shobdo_macros,
        "structure_errors": structure_errors,
        "counts": counts,
        "warnings": warnings,
        "errors": errors,
    }


def _unwrap_tex_79col_lines(log_text: str) -> str:
    """Rejoin lines wrapped by TeX's classic 79-column line breaker for pattern matching."""
    lines = log_text.splitlines()
    if not lines:
        return ""
    merged: list[str] = []
    i = 0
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
    log_norm = log_text.replace("\r\n", "\n")
    blg_norm = blg_text.replace("\r\n", "\n")
    unwrapped_log = _unwrap_tex_79col_lines(log_norm)

    fatal_errors: list[str] = []
    overfull_hbox_warnings: list[dict[str, Any]] = []
    overfull_vbox_count = 0
    underfull_hbox_count = 0
    missing_characters: list[str] = []
    latex_warnings: list[str] = []
    question_mark_placeholders: list[dict[str, Any]] = []
    no_pages_of_output = False

    for lineno, raw_line in enumerate(log_norm.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if raw_line.startswith("! "):
            fatal_errors.append(line)
        elif "LaTeX Error:" in line and not line.startswith("!"):
            fatal_errors.append(line)
        if "No pages of output." in line:
            no_pages_of_output = True

        oh_match = _OVERFULL_HBOX_RE.search(line)
        if oh_match:
            overflow_pt = float(oh_match.group(1))
            overfull_hbox_warnings.append(
                {
                    "line": lineno,
                    "overflow_pt": round(overflow_pt, 5),
                    "detail": oh_match.group(2).strip(),
                }
            )
        if _OVERFULL_VBOX_RE.search(line):
            overfull_vbox_count += 1
        if _UNDERFULL_HBOX_RE.search(line):
            underfull_hbox_count += 1

        mc_match = _MISSING_CHAR_RE.search(line)
        if mc_match:
            missing_characters.append(mc_match.group(1).strip())

        gw_match = _GENERIC_LATEX_WARN_RE.match(line)
        if gw_match:
            latex_warnings.append(line)

        if _QUESTION_PLACEHOLDER_RE.search(line):
            question_mark_placeholders.append({"line": lineno, "snippet": line[:160]})

    # Cross-reference / citation warnings (handle line wraps via unwrapped_log)
    undefined_references = [m.group(1).strip() for m in _UNDEF_REF_RE.finditer(unwrapped_log)]
    has_undef_ref_summary = bool(_UNDEF_REF_SUMMARY_RE.search(unwrapped_log))
    undefined_reference_count = max(len(undefined_references), 1 if has_undef_ref_summary else 0)

    undefined_citations = [m.group(1).strip() for m in _UNDEF_CITE_RE.finditer(unwrapped_log)]
    has_undef_cite_summary = bool(_UNDEF_CITE_SUMMARY_RE.search(unwrapped_log))
    undefined_citation_count = max(len(undefined_citations), 1 if has_undef_cite_summary else 0)

    multiply_defined_labels = [m.group(1).strip() for m in _MULTIPLY_DEF_LABEL_RE.finditer(unwrapped_log)]
    rerun_needed = bool(_RERUN_WARNING_RE.search(unwrapped_log))

    # Extract Output written on <file> (N pages, M bytes).
    page_count: int | None = None
    output_bytes: int | None = None
    output_filename: str | None = None
    out_matches = list(_OUTPUT_WRITTEN_RE.finditer(unwrapped_log))
    if out_matches:
        last_out = out_matches[-1]
        output_filename = re.sub(r"\s+", "", last_out.group(1).strip())
        page_count = int(last_out.group(2))
        output_bytes = int(last_out.group(3))

    max_overfull_hbox_pt = (
        max(item["overflow_pt"] for item in overfull_hbox_warnings)
        if overfull_hbox_warnings
        else 0.0
    )

    # BibTeX .blg parsing
    bibtex_errors: list[str] = []
    bibtex_warnings: list[str] = []
    bibtex_missing_entries: list[str] = []
    declared_bibtex_errors = 0
    declared_bibtex_warnings = 0
    bibtex_entries_used: int | None = None

    if blg_norm.strip():
        used_m = _BIBTEX_USED_ENTRIES_RE.search(blg_norm)
        if used_m:
            bibtex_entries_used = int(used_m.group(1))
        err_cnt_m = _BIBTEX_ERR_COUNT_RE.search(blg_norm)
        if err_cnt_m:
            declared_bibtex_errors = int(err_cnt_m.group(1))
        warn_cnt_m = _BIBTEX_WARN_COUNT_RE.search(blg_norm)
        if warn_cnt_m:
            declared_bibtex_warnings = int(warn_cnt_m.group(1))

        for raw_line in blg_norm.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("Warning--"):
                bibtex_warnings.append(line)
                miss_m = _BIBTEX_MISSING_ENTRY_RE.search(line)
                if miss_m:
                    bibtex_missing_entries.append(miss_m.group(1))
            elif _BIBTEX_ERR_LINE_RE.search(line):
                bibtex_errors.append(line)

    bibtex_error_count = max(len(bibtex_errors), declared_bibtex_errors)
    bibtex_warning_count = max(len(bibtex_warnings), declared_bibtex_warnings)

    # Hard fail-closed checks
    blocking_reasons: list[str] = []
    if fatal_errors:
        blocking_reasons.append(f"{len(fatal_errors)} fatal LaTeX error(s)")
    if no_pages_of_output:
        blocking_reasons.append("pdflatex produced no pages of output")
    if undefined_reference_count > 0:
        blocking_reasons.append(f"{undefined_reference_count} undefined reference(s)")
    if undefined_citation_count > 0:
        blocking_reasons.append(f"{undefined_citation_count} undefined citation(s)")
    if question_mark_placeholders:
        blocking_reasons.append(f"{len(question_mark_placeholders)} '??' placeholder(s) in log")
    if bibtex_error_count > 0:
        blocking_reasons.append(f"{bibtex_error_count} BibTeX error(s)")
    if bibtex_missing_entries:
        blocking_reasons.append(f"{len(bibtex_missing_entries)} missing BibTeX database entry warning(s)")

    ok = len(blocking_reasons) == 0
    strict_warnings_ok = (
        ok
        and len(overfull_hbox_warnings) == 0
        and bibtex_warning_count == 0
        and len(latex_warnings) == 0
        and len(missing_characters) == 0
        and len(multiply_defined_labels) == 0
        and not rerun_needed
    )

    return {
        "ok": ok,
        "strict_warnings_ok": strict_warnings_ok,
        "blocking_reasons": blocking_reasons,
        "fatal_error_count": len(fatal_errors),
        "fatal_errors": fatal_errors,
        "no_pages_of_output": no_pages_of_output,
        "undefined_reference_count": undefined_reference_count,
        "undefined_references": undefined_references,
        "undefined_citation_count": undefined_citation_count,
        "undefined_citations": undefined_citations,
        "multiply_defined_labels": multiply_defined_labels,
        "rerun_needed": rerun_needed,
        "question_mark_placeholder_count": len(question_mark_placeholders),
        "question_mark_placeholders": question_mark_placeholders,
        "overfull_hbox_count": len(overfull_hbox_warnings),
        "max_overfull_hbox_pt": round(float(max_overfull_hbox_pt), 5),
        "overfull_hbox_warnings": overfull_hbox_warnings,
        "overfull_vbox_count": overfull_vbox_count,
        "underfull_hbox_count": underfull_hbox_count,
        "missing_character_count": len(missing_characters),
        "missing_characters": missing_characters,
        "latex_warning_count": len(latex_warnings),
        "latex_warnings": latex_warnings,
        "bibtex_entries_used": bibtex_entries_used,
        "bibtex_error_count": bibtex_error_count,
        "bibtex_errors": bibtex_errors,
        "bibtex_warning_count": bibtex_warning_count,
        "bibtex_warnings": bibtex_warnings,
        "bibtex_missing_entries": bibtex_missing_entries,
        "page_count": page_count,
        "output_bytes_from_log": output_bytes,
        "output_filename_from_log": output_filename,
    }


def ensure_texlive_installed(
    *,
    packages: tuple[str, ...] = TEXLIVE_APT_PACKAGES,
    timeout_s: int = 600,
) -> dict[str, Any]:
    """Install TeX Live + poppler-utils non-interactively via apt-get on Linux."""
    result: dict[str, Any] = {
        "attempted": False,
        "installed": False,
        "packages": list(packages),
        "returncode": None,
        "elapsed_s": 0.0,
        "error": None,
    }
    if shutil.which("pdflatex") is not None:
        result["installed"] = True
        return result
    if not sys.platform.startswith("linux") or shutil.which("apt-get") is None:
        result["error"] = "apt-get is unavailable on this platform; install TeX Live manually."
        return result

    prefix: list[str] = []
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        if shutil.which("sudo") is not None:
            prefix = ["sudo", "-n"]
        else:
            result["error"] = "Non-root user without sudo cannot run apt-get install."
            return result

    env = {**os.environ, "DEBIAN_FRONTEND": "noninteractive"}
    t0 = time.monotonic()
    result["attempted"] = True
    try:
        print(f"[paper-pdf] Installing TeX Live packages via apt-get: {' '.join(packages)}", flush=True)
        upd = subprocess.run(
            [*prefix, "apt-get", "update", "-qq"],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if upd.returncode != 0:
            result["returncode"] = upd.returncode
            result["elapsed_s"] = round(time.monotonic() - t0, 3)
            result["error"] = f"apt-get update failed (rc={upd.returncode}): {upd.stderr.strip()[-400:]}"
            return result

        inst = subprocess.run(
            [*prefix, "apt-get", "install", "-y", "-qq", "--no-install-recommends", *packages],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        result["returncode"] = inst.returncode
        result["elapsed_s"] = round(time.monotonic() - t0, 3)
        if inst.returncode != 0:
            result["error"] = f"apt-get install failed (rc={inst.returncode}): {inst.stderr.strip()[-400:]}"
            return result
        result["installed"] = shutil.which("pdflatex") is not None
        if not result["installed"]:
            result["error"] = "apt-get install succeeded, but pdflatex is still not on PATH."
        return result
    except subprocess.TimeoutExpired:
        result["elapsed_s"] = round(time.monotonic() - t0, 3)
        result["error"] = f"apt-get TeX Live installation timed out after {timeout_s}s."
        return result
    except OSError as exc:
        result["elapsed_s"] = round(time.monotonic() - t0, 3)
        result["error"] = f"apt-get execution failed: {exc}"
        return result


def extract_pdf_info(pdf_path: Path) -> dict[str, Any]:
    """Inspect a PDF with `pdfinfo` when available."""
    info: dict[str, Any] = {
        "available": False,
        "pages": None,
        "pdf_version": None,
        "page_size": None,
        "title": None,
        "error": None,
    }
    pdfinfo_bin = shutil.which("pdfinfo")
    if pdfinfo_bin is None or not pdf_path.is_file():
        return info
    info["available"] = True
    try:
        proc = subprocess.run(
            [pdfinfo_bin, str(pdf_path)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode != 0:
            info["error"] = proc.stderr.strip() or f"pdfinfo exited with rc={proc.returncode}"
            return info
        for line in proc.stdout.splitlines():
            if ":" not in line:
                continue
            key, val = line.split(":", 1)
            k = key.strip().lower()
            v = val.strip()
            if k == "pages":
                try:
                    info["pages"] = int(v)
                except ValueError:
                    pass
            elif k == "pdf version":
                info["pdf_version"] = v
            elif k == "page size":
                info["page_size"] = v
            elif k == "title" and v:
                info["title"] = v
    except (OSError, subprocess.TimeoutExpired) as exc:
        info["error"] = str(exc)
    return info


def scan_pdf_text_placeholders(pdf_path: Path) -> int | None:
    """Use `pdftotext` (if installed) to count `??` / `[?]` placeholders in rendered PDF text."""
    pdftotext_bin = shutil.which("pdftotext")
    if pdftotext_bin is None or not pdf_path.is_file():
        return None
    try:
        proc = subprocess.run(
            [pdftotext_bin, str(pdf_path), "-"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode != 0:
            return None
        return len(_PDF_TEXT_PLACEHOLDER_RE.findall(proc.stdout))
    except (OSError, subprocess.TimeoutExpired):
        return None


def render_pdf_previews(
    pdf_path: Path,
    out_dir: Path,
    *,
    max_pages: int = 2,
    dpi: int = 150,
    total_pages: int | None = None,
) -> list[dict[str, Any]]:
    """Render deterministic `page_01.png`, `page_02.png` previews via `pdftoppm` if available."""
    pdftoppm_bin = shutil.which("pdftoppm")
    if pdftoppm_bin is None or not pdf_path.is_file() or max_pages <= 0:
        return []

    last_page = max_pages if total_pages is None else min(max_pages, max(1, total_pages))
    out_dir.mkdir(parents=True, exist_ok=True)
    previews: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="shobdo_pdf_preview_") as tmp_dir:
        prefix = Path(tmp_dir) / "preview"
        proc = subprocess.run(
            [
                pdftoppm_bin,
                "-png",
                "-r",
                str(dpi),
                "-f",
                "1",
                "-l",
                str(last_page),
                str(pdf_path),
                str(prefix),
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode != 0:
            return []

        def _page_sort_key(p: Path) -> tuple[int, str]:
            m = re.search(r"-(\d+)\.png$", p.name)
            return (int(m.group(1)) if m else 999999, p.name)

        rendered = sorted(Path(tmp_dir).glob("preview-*.png"), key=_page_sort_key)
        for idx, src_png in enumerate(rendered, start=1):
            dest_name = f"page_{idx:02d}.png"
            dest_path = out_dir / dest_name
            tmp_dest = out_dir / f".{dest_name}.tmp.{os.getpid()}"
            shutil.copy2(src_png, tmp_dest)
            os.replace(tmp_dest, dest_path)
            previews.append(
                {
                    "page": idx,
                    "filename": dest_name,
                    "path": str(dest_path),
                    "bytes": dest_path.stat().st_size,
                    "sha256": sha256_file(dest_path),
                    "dpi": dpi,
                }
            )
    return previews


def _tool_versions_snapshot() -> dict[str, str | None]:
    return {
        name: shutil.which(name)
        for name in ("pdflatex", "bibtex", "pdfinfo", "pdftoppm", "pdftotext")
    }


def _copy_paper_to_isolated_workdir(paper_dir: Path, work_dir: Path) -> None:
    """Copy paper source tree into an isolated build directory, excluding build artifacts."""
    ignore_patterns = shutil.ignore_patterns(
        "*.aux",
        "*.bbl",
        "*.blg",
        "*.log",
        "*.out",
        "*.toc",
        "*.lof",
        "*.lot",
        "*.fls",
        "*.fdb_latexmk",
        "*.synctex.gz",
        "*.pdf",
        "__pycache__",
    )
    shutil.copytree(paper_dir, work_dir, ignore=ignore_patterns, dirs_exist_ok=True)


def _run_build_pass(
    name: str,
    cmd: list[str],
    cwd: Path,
    env: dict[str, str],
    timeout_s: int = 180,
) -> dict[str, Any]:
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return {
            "name": name,
            "cmd": cmd,
            "returncode": proc.returncode,
            "elapsed_s": round(time.monotonic() - t0, 3),
            "stdout_tail": proc.stdout[-1200:] if proc.stdout else "",
            "stderr_tail": proc.stderr[-1200:] if proc.stderr else "",
            "timed_out": False,
        }
    except subprocess.TimeoutExpired:
        return {
            "name": name,
            "cmd": cmd,
            "returncode": 124,
            "elapsed_s": round(time.monotonic() - t0, 3),
            "stdout_tail": "",
            "stderr_tail": f"Pass {name} timed out after {timeout_s}s.",
            "timed_out": True,
        }
    except OSError as exc:
        return {
            "name": name,
            "cmd": cmd,
            "returncode": 127,
            "elapsed_s": round(time.monotonic() - t0, 3),
            "stdout_tail": "",
            "stderr_tail": str(exc),
            "timed_out": False,
        }


def compile_paper_pdf(
    paper_dir: Path | str = DEFAULT_PAPER_DIR,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    *,
    tex_file: str = DEFAULT_TEX_FILE,
    install_texlive: bool | None = None,
    strict_warnings: bool = False,
    dry_run: bool = False,
    preview_pages: int = 2,
    preview_dpi: int = 150,
    pass_timeout_s: int = 180,
) -> dict[str, Any]:
    """Run static pre-flight audit and (unless dry_run) full 4-pass LaTeX PDF compilation."""
    t_start = time.monotonic()
    resolved_paper_dir = resolve_paper_dir(paper_dir)
    resolved_out_dir = Path(out_dir).resolve()
    resolved_out_dir.mkdir(parents=True, exist_ok=True)
    colab_detected = is_colab_environment()

    preflight = run_static_latex_preflight(resolved_paper_dir, tex_file=tex_file)

    texlive_install: dict[str, Any] = {
        "attempted": False,
        "installed": shutil.which("pdflatex") is not None,
        "packages": list(TEXLIVE_APT_PACKAGES),
        "returncode": None,
        "elapsed_s": 0.0,
        "error": None,
    }
    compile_info: dict[str, Any] = {
        "executed": False,
        "skipped_reason": None,
        "passes": [],
        "log_audit": None,
        "pdf_text_placeholder_count": None,
        "errors": [],
    }
    pdf_info: dict[str, Any] | None = None
    previews: list[dict[str, Any]] = []
    top_errors: list[str] = []

    if dry_run:
        compile_info["skipped_reason"] = "dry_run"
        if not preflight["ok"]:
            top_errors.extend(preflight["errors"])
        if strict_warnings and preflight["warnings"]:
            top_errors.extend(f"Strict warning: {w}" for w in preflight["warnings"])
        ok = len(top_errors) == 0
    else:
        if not preflight["ok"]:
            compile_info["skipped_reason"] = "preflight_failed"
            top_errors.extend(preflight["errors"])
            ok = False
        else:
            should_install = colab_detected if install_texlive is None else bool(install_texlive)
            if shutil.which("pdflatex") is None and should_install:
                texlive_install = ensure_texlive_installed()

            pdflatex_bin = shutil.which("pdflatex")
            bibtex_bin = shutil.which("bibtex")
            if pdflatex_bin is None:
                msg = texlive_install.get("error") or (
                    "pdflatex not found on PATH (pass --install-texlive on Linux/Colab or --dry-run)."
                )
                compile_info["skipped_reason"] = "pdflatex_missing"
                compile_info["errors"].append(msg)
                top_errors.append(msg)
                ok = False
            elif preflight["has_bibliography"] and bibtex_bin is None:
                msg = "bibtex not found on PATH, required by \\bibliography declaration."
                compile_info["skipped_reason"] = "bibtex_missing"
                compile_info["errors"].append(msg)
                top_errors.append(msg)
                ok = False
            else:
                compile_info["executed"] = True
                stem = Path(tex_file).stem
                tex_env = {
                    **os.environ,
                    "max_print_line": "10000",
                    "error_line": "254",
                    "half_error_line": "238",
                }
                with tempfile.TemporaryDirectory(prefix="shobdo_paper_build_") as tmp_root:
                    work_dir = Path(tmp_root) / "paper"
                    _copy_paper_to_isolated_workdir(resolved_paper_dir, work_dir)

                    passes: list[dict[str, Any]] = []
                    p1 = _run_build_pass(
                        "pdflatex_pass_1",
                        [pdflatex_bin, "-interaction=nonstopmode", "-halt-on-error", tex_file],
                        work_dir,
                        tex_env,
                        timeout_s=pass_timeout_s,
                    )
                    passes.append(p1)

                    can_continue = p1["returncode"] == 0
                    if can_continue:
                        if preflight["has_bibliography"]:
                            assert bibtex_bin is not None
                            p2 = _run_build_pass(
                                "bibtex_pass_2",
                                [bibtex_bin, stem],
                                work_dir,
                                tex_env,
                                timeout_s=pass_timeout_s,
                            )
                            passes.append(p2)
                            can_continue = p2["returncode"] == 0
                        else:
                            passes.append(
                                {
                                    "name": "bibtex_pass_2",
                                    "cmd": [],
                                    "returncode": 0,
                                    "elapsed_s": 0.0,
                                    "skipped": True,
                                    "skipped_reason": "no_bibliography",
                                }
                            )

                    if can_continue:
                        p3 = _run_build_pass(
                            "pdflatex_pass_3",
                            [pdflatex_bin, "-interaction=nonstopmode", "-halt-on-error", tex_file],
                            work_dir,
                            tex_env,
                            timeout_s=pass_timeout_s,
                        )
                        passes.append(p3)
                        can_continue = p3["returncode"] == 0

                    if can_continue:
                        p4 = _run_build_pass(
                            "pdflatex_pass_4",
                            [pdflatex_bin, "-interaction=nonstopmode", "-halt-on-error", tex_file],
                            work_dir,
                            tex_env,
                            timeout_s=pass_timeout_s,
                        )
                        passes.append(p4)

                    compile_info["passes"] = passes

                    log_path = work_dir / f"{stem}.log"
                    blg_path = work_dir / f"{stem}.blg"
                    log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
                    blg_text = blg_path.read_text(encoding="utf-8", errors="replace") if blg_path.is_file() else ""

                    log_audit = parse_latex_build_log(log_text, blg_text)
                    compile_info["log_audit"] = log_audit

                    for p in passes:
                        if p["returncode"] != 0:
                            compile_info["errors"].append(
                                f"Build pass {p['name']} failed with exit code {p['returncode']}"
                            )
                    if not log_audit["ok"]:
                        compile_info["errors"].extend(log_audit["blocking_reasons"])
                    if strict_warnings and not log_audit["strict_warnings_ok"]:
                        compile_info["errors"].append(
                            "Strict warnings gate failed "
                            f"(overfull_hbox={log_audit['overfull_hbox_count']}, "
                            f"max_pt={log_audit['max_overfull_hbox_pt']}, "
                            f"latex_warnings={log_audit['latex_warning_count']}, "
                            f"bibtex_warnings={log_audit['bibtex_warning_count']}, "
                            f"missing_chars={log_audit['missing_character_count']}, "
                            f"rerun_needed={log_audit['rerun_needed']})"
                        )

                    built_pdf = work_dir / f"{stem}.pdf"
                    pdf_exists = built_pdf.is_file()
                    pdf_bytes = built_pdf.stat().st_size if pdf_exists else 0
                    valid_pdf_header = False
                    if pdf_exists and pdf_bytes >= 5:
                        with built_pdf.open("rb") as fh:
                            valid_pdf_header = fh.read(5) == b"%PDF-"

                    if not pdf_exists or pdf_bytes <= 0 or not valid_pdf_header:
                        compile_info["errors"].append(
                            f"Compiled PDF missing or invalid: {built_pdf.name} (exists={pdf_exists}, bytes={pdf_bytes})"
                        )
                        pdf_info = {
                            "filename": f"{stem}.pdf",
                            "path": None,
                            "published": False,
                            "exists": pdf_exists,
                            "valid_pdf_header": valid_pdf_header,
                            "bytes": pdf_bytes,
                            "size_mb": round(pdf_bytes / (1024 * 1024), 4),
                            "sha256": None,
                            "page_count": log_audit["page_count"],
                            "pdfinfo": None,
                        }
                    else:
                        pdfinfo_meta = extract_pdf_info(built_pdf)
                        final_pages = (
                            pdfinfo_meta["pages"]
                            if pdfinfo_meta.get("pages") is not None
                            else log_audit["page_count"]
                        )
                        if final_pages is None or final_pages < 1:
                            compile_info["errors"].append("Compiled PDF reports zero or undetermined page count.")

                        pdf_placeholder_count = scan_pdf_text_placeholders(built_pdf)
                        compile_info["pdf_text_placeholder_count"] = pdf_placeholder_count
                        if pdf_placeholder_count is not None and pdf_placeholder_count > 0:
                            compile_info["errors"].append(
                                f"Rendered PDF text contains {pdf_placeholder_count} unresolved '??'/'[?]' placeholder(s)."
                            )

                        built_sha = sha256_file(built_pdf)
                        out_pdf_path = resolved_out_dir / f"{stem}.pdf"
                        will_publish = len(compile_info["errors"]) == 0
                        if will_publish:
                            tmp_pdf = resolved_out_dir / f".{stem}.pdf.tmp.{os.getpid()}"
                            shutil.copy2(built_pdf, tmp_pdf)
                            os.replace(tmp_pdf, out_pdf_path)
                            previews = render_pdf_previews(
                                out_pdf_path,
                                resolved_out_dir,
                                max_pages=preview_pages,
                                dpi=preview_dpi,
                                total_pages=final_pages,
                            )

                        pdf_info = {
                            "filename": f"{stem}.pdf",
                            "path": str(out_pdf_path) if will_publish else None,
                            "published": will_publish,
                            "exists": True,
                            "valid_pdf_header": True,
                            "bytes": pdf_bytes,
                            "size_mb": round(pdf_bytes / (1024 * 1024), 4),
                            "sha256": built_sha,
                            "page_count": final_pages,
                            "pdfinfo": pdfinfo_meta,
                        }

                top_errors.extend(compile_info["errors"])
                ok = len(top_errors) == 0

    audit_path = resolved_out_dir / AUDIT_JSON_FILENAME
    audit: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tool": "colab_compile_paper_pdf",
        "mode": "dry_run" if dry_run else "compile",
        "ok": ok,
        "strict_warnings": bool(strict_warnings),
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_s": round(time.monotonic() - t_start, 3),
        "paper_dir": str(resolved_paper_dir),
        "tex_file": tex_file,
        "out_dir": str(resolved_out_dir),
        "audit_json_path": str(audit_path),
        "environment": {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "is_colab": colab_detected,
            "tools": _tool_versions_snapshot(),
        },
        "texlive_install": texlive_install,
        "preflight": preflight,
        "compile": compile_info,
        "pdf": pdf_info,
        "previews": previews,
        "errors": top_errors,
    }

    written = write_strict_json(audit_path, audit)
    return written


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Colab Camera-Ready LaTeX PDF Compilation & Static/Log Audit for Shobdo v1.0.",
    )
    parser.add_argument(
        "--paper-dir",
        type=Path,
        default=DEFAULT_PAPER_DIR,
        help=f"Directory containing LaTeX manuscript sources (default: {DEFAULT_PAPER_DIR}).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory for PDF, previews, and {AUDIT_JSON_FILENAME} (default: {DEFAULT_OUT_DIR}).",
    )
    parser.add_argument(
        "--tex-file",
        type=str,
        default=DEFAULT_TEX_FILE,
        help=f"Main .tex entry filename inside --paper-dir (default: {DEFAULT_TEX_FILE}).",
    )
    install_group = parser.add_mutually_exclusive_group()
    install_group.add_argument(
        "--install-texlive",
        dest="install_texlive",
        action="store_true",
        default=None,
        help="Install TeX Live + poppler-utils via apt-get when pdflatex is missing (default: auto-enabled on Colab).",
    )
    install_group.add_argument(
        "--no-install-texlive",
        dest="install_texlive",
        action="store_false",
        help="Disable automatic apt-get TeX Live installation even on Colab.",
    )
    parser.add_argument(
        "--strict-warnings",
        action="store_true",
        default=False,
        help="Fail closed if any overfull \\hbox, LaTeX warning, BibTeX warning, or missing char occurs.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Run pure-Python static LaTeX pre-flight audit and emit audit JSON without invoking pdflatex.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    audit = compile_paper_pdf(
        paper_dir=args.paper_dir,
        out_dir=args.out_dir,
        tex_file=args.tex_file,
        install_texlive=args.install_texlive,
        strict_warnings=args.strict_warnings,
        dry_run=args.dry_run,
    )
    pf = audit["preflight"]["counts"]
    status = "OK" if audit["ok"] else "FAILED"
    print(
        f"[paper-pdf] {status} (mode={audit['mode']}) | "
        f"tex={pf['tex_files_checked']} bib={pf['bib_files_checked']} "
        f"cites={pf['total_citations']} labels={pf['labels_defined']} "
        f"errors={len(audit['errors'])} | audit={audit['audit_json_path']}",
        flush=True,
    )
    if audit["pdf"] and audit["pdf"].get("published"):
        pdf = audit["pdf"]
        print(
            f"[paper-pdf] PDF: {pdf['path']} "
            f"({pdf['page_count']} pages, {pdf['bytes']} bytes, sha256={pdf['sha256'][:16]}...)",
            flush=True,
        )
    if audit["previews"]:
        names = ", ".join(p["filename"] for p in audit["previews"])
        print(f"[paper-pdf] Previews: {names}", flush=True)
    if not audit["ok"]:
        for err in audit["errors"]:
            print(f"[paper-pdf] ERROR: {err}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
