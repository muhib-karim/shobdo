"""Audit and contract tests for notebooks, model cards, benchmark/iOS docs, CITATION.cff, and examples."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import py_compile
import re
import subprocess
import sys
import unittest

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"
DOCS_DIR = REPO_ROOT / "docs"
EXAMPLES_DIR = REPO_ROOT / "examples"

MODEL_CARDS = (
    "MODEL_CARD_VOICE.md",
    "MODEL_CARD_SENSE.md",
    "MODEL_CARD_EAR.md",
    "MODEL_CARD_READ.md",
)

FORBIDDEN_LOCAL_PATHS = (
    "/home/ubuntu",
    "/Users/",
    "C:\\Users\\",
    "/root/",
)

_PLACEHOLDER_RE = re.compile(r"\b(?:TODO|TBD|pending)\b", flags=re.IGNORECASE)


def _cell_source(cell: dict) -> str:
    src = cell.get("source", "")
    return "".join(src) if isinstance(src, list) else str(src)


def _strip_ipython_magics(src: str) -> str:
    lines = src.splitlines()
    if lines and lines[0].lstrip().startswith("%%"):
        return ""
    cleaned: list[str] = []
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith("%") or stripped.startswith("!"):
            cleaned.append("pass")
        else:
            cleaned.append(line)
    return "\n".join(cleaned)


class TestNotebooksAndDocs(unittest.TestCase):
    def test_all_notebooks_valid_json_syntax_and_clean_provenance(self) -> None:
        notebooks = sorted(NOTEBOOKS_DIR.glob("*.ipynb"))
        self.assertGreaterEqual(len(notebooks), 6, f"Expected >= 6 notebooks under notebooks/, found {len(notebooks)}")

        reg = json.loads((REPO_ROOT / "data" / "provenance_registry.json").read_text(encoding="utf-8"))
        blocked = [b.lower() for b in reg["blocked_sources"]]

        combined_nb_text: list[str] = []
        for nb_path in notebooks:
            raw = nb_path.read_text(encoding="utf-8")
            combined_nb_text.append(raw)
            self.assertNotIn("\u2014", raw, f"Found em-dash in {nb_path.name}")
            for bad_path in FORBIDDEN_LOCAL_PATHS:
                self.assertNotIn(bad_path, raw, f"Found local path {bad_path!r} in {nb_path.name}")

            low = raw.lower()
            for blk in blocked:
                self.assertNotIn(blk, low, f"Blocked corpus/source {blk!r} found in {nb_path.name}")

            nb = json.loads(raw)
            self.assertGreaterEqual(int(nb.get("nbformat", 0)), 4, f"{nb_path.name}: expected nbformat >= 4")
            cells = nb.get("cells")
            self.assertIsInstance(cells, list)
            self.assertGreaterEqual(len(cells), 3, f"{nb_path.name}: expected >= 3 cells")

            md_count = 0
            code_count = 0
            seen_ids: set[str] = set()
            for idx, cell in enumerate(cells):
                cid = cell.get("id")
                self.assertTrue(isinstance(cid, str) and cid and cid not in seen_ids, f"{nb_path.name} cell {idx}: invalid id {cid!r}")
                seen_ids.add(cid)

                ctype = cell.get("cell_type")
                src = _cell_source(cell)
                self.assertTrue(src.strip(), f"{nb_path.name} cell {cid}: empty cell source")
                if ctype == "markdown":
                    md_count += 1
                elif ctype == "code":
                    code_count += 1
                    if nb_path.name == "07_shobdo_research_atlas_and_pareto.ipynb":
                        # Live-executed visual research atlas notebook: allow error-free rendered outputs
                        for out in cell.get("outputs", []):
                            self.assertNotEqual(
                                out.get("output_type"),
                                "error",
                                f"{nb_path.name} cell {cid}: error output {out.get('ename')}",
                            )
                    else:
                        self.assertIsNone(cell.get("execution_count"), f"{nb_path.name} cell {cid}: execution_count must be null")
                        self.assertEqual(cell.get("outputs"), [], f"{nb_path.name} cell {cid}: outputs must be empty")
                    py_src = _strip_ipython_magics(src)
                    ast.parse(py_src, filename=f"{nb_path.name}:{cid}")
                else:
                    self.fail(f"{nb_path.name} cell {cid}: unexpected cell_type {ctype!r}")

            self.assertGreaterEqual(md_count, 1, f"{nb_path.name}: expected at least 1 markdown cell")
            self.assertGreaterEqual(code_count, 2, f"{nb_path.name}: expected at least 2 code cells")

        all_text = "\n".join(combined_nb_text)
        for required_api in (
            "shobdo-voice-v2-lite-int8.onnx",
            "shobdo-ear-fc22-int8.onnx",
            "shobdo-read-det-int8.onnx",
            "shobdo-read-rec-int8.onnx",
            "VoiceONNX",
            "SenseONNX",
            "EarONNX",
            "ReadONNX",
            "ShobdoPipeline",
        ):
            self.assertIn(required_api, all_text, f"Notebooks missing v1.0.0 API/artifact reference {required_api!r}")

    def test_citation_cff_version_matches_sdk_and_valid_yaml(self) -> None:
        from shobdo import __version__

        cff_path = REPO_ROOT / "CITATION.cff"
        self.assertTrue(cff_path.is_file(), "Missing CITATION.cff")
        raw = cff_path.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", raw, "Found em-dash in CITATION.cff")

        m = re.search(r'^version:\s*"([^"]+)"\s*$', raw, flags=re.MULTILINE)
        self.assertIsNotNone(m, "CITATION.cff missing quoted version field")
        self.assertEqual(m.group(1), __version__)

        if yaml is not None:
            parsed = yaml.safe_load(raw)
            self.assertIsInstance(parsed, dict)
            self.assertEqual(str(parsed.get("version")), __version__)
            self.assertEqual(parsed.get("license"), "Apache-2.0")
            self.assertTrue(parsed.get("cff-version"))
            self.assertTrue(parsed.get("title"))
            self.assertTrue(isinstance(parsed.get("authors"), list) and len(parsed["authors"]) >= 1)

    def test_model_cards_and_docs_present_no_placeholders_and_shipped_metrics(self) -> None:
        for card_name in MODEL_CARDS:
            p = DOCS_DIR / card_name
            self.assertTrue(p.is_file(), f"Missing {p}")
            txt = p.read_text(encoding="utf-8")
            self.assertGreater(len(txt.strip()), 200, f"{card_name} unexpectedly short")
            self.assertNotIn("\u2014", txt, f"Found em-dash in {card_name}")
            self.assertIsNone(_PLACEHOLDER_RE.search(txt), f"Placeholder found in {card_name}: {_PLACEHOLDER_RE.findall(txt)}")

        for doc_name in ("SHOBDO_BENCH.md", "IOS_COREML_ORT_GUIDE.md"):
            p = DOCS_DIR / doc_name
            self.assertTrue(p.is_file(), f"Missing {p}")
            txt = p.read_text(encoding="utf-8")
            self.assertGreater(len(txt.strip()), 200, f"{doc_name} unexpectedly short")
            self.assertNotIn("\u2014", txt, f"Found em-dash in {doc_name}")
            self.assertIsNone(_PLACEHOLDER_RE.search(txt), f"Placeholder found in {doc_name}: {_PLACEHOLDER_RE.findall(txt)}")

        voice_txt = (DOCS_DIR / "MODEL_CARD_VOICE.md").read_text(encoding="utf-8")
        for needle in ("5.00%", "6.02%", "shobdo-voice-v2-lite-int8.onnx"):
            self.assertIn(needle, voice_txt, f"MODEL_CARD_VOICE.md missing {needle!r}")

        sense_txt = (DOCS_DIR / "MODEL_CARD_SENSE.md").read_text(encoding="utf-8")
        for needle in ("48.13 MB", "86.00%"):
            self.assertIn(needle, sense_txt, f"MODEL_CARD_SENSE.md missing {needle!r}")

        ear_txt = (DOCS_DIR / "MODEL_CARD_EAR.md").read_text(encoding="utf-8")
        for needle in ("23.31 MB", "16.59%", "shobdo-ear-fc22-int8.onnx"):
            self.assertIn(needle, ear_txt, f"MODEL_CARD_EAR.md missing {needle!r}")

        read_txt = (DOCS_DIR / "MODEL_CARD_READ.md").read_text(encoding="utf-8")
        for needle in ("EXP-READ-004", "6.19 MB", "2.02%", "7.33%", "19.89%", "shobdo-read-det-int8.onnx", "shobdo-read-rec-int8.onnx"):
            self.assertIn(needle, read_txt, f"MODEL_CARD_READ.md missing {needle!r}")

        bench_txt = (DOCS_DIR / "SHOBDO_BENCH.md").read_text(encoding="utf-8")
        for needle in ("5.00%", "6.02%", "48.13 MB", "86.00%", "23.31 MB", "16.59%", "EXP-READ-004", "6.19 MB", "2.02%", "19.89%"):
            self.assertIn(needle, bench_txt, f"SHOBDO_BENCH.md missing {needle!r}")

    def test_all_examples_compile_cleanly_and_cli_help_smoke(self) -> None:
        examples = sorted(EXAMPLES_DIR.glob("*.py"))
        self.assertGreaterEqual(len(examples), 11, f"Expected >= 11 example scripts, found {len(examples)}")
        for py_path in examples:
            raw = py_path.read_text(encoding="utf-8")
            for bad_path in FORBIDDEN_LOCAL_PATHS:
                self.assertNotIn(bad_path, raw, f"Found local path {bad_path!r} in {py_path.name}")
            py_compile.compile(str(py_path), doraise=True)

        cli_examples = (
            "autoresearch_quickstart.py",
            "desktop_a11y_clipboard_tts.py",
            "live_dialect_translator.py",
            "ocr_to_speech_offline.py",
            "pdf_to_audiobook.py",
            "speech_to_speech_offline.py",
            "voice_typing_dictation.py",
        )
        for name in cli_examples:
            res = subprocess.run(
                [sys.executable, str(EXAMPLES_DIR / name), "--help"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, f"{name} --help failed: {res.stderr + res.stdout}")


if __name__ == "__main__":
    unittest.main()
