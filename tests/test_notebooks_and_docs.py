"""Audit and contract tests for notebooks, model cards, benchmark/iOS docs, CITATION.cff, and examples."""
from __future__ import annotations

import ast
import json
import py_compile
import re
import subprocess
import sys
import unittest

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore[assignment]

from tests._helpers import EM_DASH, REPO_ROOT

NOTEBOOKS_DIR, DOCS_DIR, EXAMPLES_DIR = REPO_ROOT / "notebooks", REPO_ROOT / "docs", REPO_ROOT / "examples"
MODEL_CARDS = ("MODEL_CARD_VOICE.md", "MODEL_CARD_SENSE.md", "MODEL_CARD_EAR.md", "MODEL_CARD_READ.md")
FORBIDDEN_LOCAL_PATHS = ("/home/ubuntu", "/Users/", "C:\\Users\\", "/root/")
_PLACEHOLDER_RE = re.compile(r"\b(?:TODO|TBD|pending)\b", flags=re.IGNORECASE)


def _cell_source(cell: dict) -> str:
    src = cell.get("source", "")
    return "".join(src) if isinstance(src, list) else str(src)


def _strip_ipython_magics(src: str) -> str:
    lines = src.splitlines()
    if lines and lines[0].lstrip().startswith("%%"):
        return ""
    return "\n".join("pass" if line.lstrip().startswith(("%", "!")) else line for line in lines)


class TestNotebooksAndDocs(unittest.TestCase):
    def test_all_notebooks_valid_json_syntax_and_clean_provenance(self) -> None:
        notebooks = sorted(NOTEBOOKS_DIR.glob("*.ipynb"))
        self.assertGreaterEqual(len(notebooks), 6)
        blocked = [b.lower() for b in json.loads((REPO_ROOT / "data" / "provenance_registry.json").read_text(encoding="utf-8"))["blocked_sources"]]
        combined = []
        for nb_p in notebooks:
            raw = nb_p.read_text(encoding="utf-8")
            combined.append(raw)
            self.assertTrue(EM_DASH not in raw and all(bp not in raw for bp in FORBIDDEN_LOCAL_PATHS) and all(b not in raw.lower() for b in blocked))
            nb = json.loads(raw)
            cells = nb.get("cells")
            self.assertTrue(int(nb.get("nbformat", 0)) >= 4 and isinstance(cells, list) and len(cells) >= 3)
            md_c, code_c, seen = 0, 0, set()
            for cell in cells:
                cid, ctype, src = cell.get("id"), cell.get("cell_type"), _cell_source(cell)
                self.assertTrue(isinstance(cid, str) and cid and cid not in seen and src.strip())
                seen.add(cid)
                if ctype == "markdown":
                    md_c += 1
                elif ctype == "code":
                    code_c += 1
                    if nb_p.name == "07_shobdo_research_atlas_and_pareto.ipynb":
                        for out in cell.get("outputs", []):
                            self.assertNotEqual(out.get("output_type"), "error")
                    else:
                        self.assertTrue(cell.get("execution_count") is None and cell.get("outputs") == [])
                    ast.parse(_strip_ipython_magics(src), filename=f"{nb_p.name}:{cid}")
                else:
                    self.fail(f"{nb_p.name}: unexpected cell_type {ctype!r}")
            self.assertTrue(md_c >= 1 and code_c >= 2)
        all_txt = "\n".join(combined)
        for req in ("shobdo-voice-v2-lite-int8.onnx", "shobdo-ear-fc22-int8.onnx", "shobdo-read-det-int8.onnx",
                    "shobdo-read-rec-int8.onnx", "VoiceONNX", "SenseONNX", "EarONNX", "ReadONNX", "ShobdoPipeline"):
            self.assertIn(req, all_txt)

    def test_citation_cff_version_matches_sdk_and_valid_yaml(self) -> None:
        from shobdo import __version__
        raw = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
        self.assertNotIn(EM_DASH, raw)
        m = re.search(r'^version:\s*"([^"]+)"\s*$', raw, flags=re.MULTILINE)
        self.assertTrue(m is not None and m.group(1) == __version__)
        if yaml is not None:
            parsed = yaml.safe_load(raw)
            self.assertTrue(isinstance(parsed, dict) and str(parsed.get("version")) == __version__ and parsed.get("license") == "Apache-2.0"
                            and parsed.get("cff-version") and parsed.get("title") and isinstance(parsed.get("authors"), list) and len(parsed["authors"]) >= 1)

    def test_model_cards_and_docs_present_no_placeholders_and_shipped_metrics(self) -> None:
        for name in (*MODEL_CARDS, "SHOBDO_BENCH.md", "IOS_COREML_ORT_GUIDE.md"):
            txt = (DOCS_DIR / name).read_text(encoding="utf-8")
            self.assertTrue(len(txt.strip()) > 200 and EM_DASH not in txt and _PLACEHOLDER_RE.search(txt) is None, name)
        for name, needles in (
            ("MODEL_CARD_VOICE.md", ("5.00%", "6.02%", "shobdo-voice-v2-lite-int8.onnx")),
            ("MODEL_CARD_SENSE.md", ("48.13 MB", "86.00%")),
            ("MODEL_CARD_EAR.md", ("23.31 MB", "16.59%", "shobdo-ear-fc22-int8.onnx")),
            ("MODEL_CARD_READ.md", ("EXP-READ-006", "7.01 MB", "1.81%", "3.23%", "6.86%", "shobdo-read-det-int8.onnx", "shobdo-read-rec-int8.onnx")),
            ("SHOBDO_BENCH.md", ("5.00%", "6.02%", "48.13 MB", "86.00%", "23.31 MB", "16.59%", "EXP-READ-004", "6.19 MB", "2.02%", "19.89%")),
        ):
            txt = (DOCS_DIR / name).read_text(encoding="utf-8")
            for needle in needles:
                self.assertIn(needle, txt, f"{name} missing {needle!r}")

    def test_all_examples_compile_cleanly_and_cli_help_smoke(self) -> None:
        examples = sorted(EXAMPLES_DIR.glob("*.py"))
        self.assertGreaterEqual(len(examples), 11)
        for p in examples:
            raw = p.read_text(encoding="utf-8")
            self.assertFalse(any(bp in raw for bp in FORBIDDEN_LOCAL_PATHS), p.name)
            py_compile.compile(str(p), doraise=True)
        for name in ("autoresearch_quickstart.py", "desktop_a11y_clipboard_tts.py", "live_dialect_translator.py",
                     "ocr_to_speech_offline.py", "pdf_to_audiobook.py", "speech_to_speech_offline.py", "voice_typing_dictation.py"):
            res = subprocess.run([sys.executable, str(EXAMPLES_DIR / name), "--help"], cwd=REPO_ROOT, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)


if __name__ == "__main__":
    unittest.main()
