"""Validate Jupyter/Colab notebooks under notebooks/ for nbformat 4.5 structure,
clean Python AST syntax on every code cell, zero fabricated outputs, zero em-dashes,
zero machine-local paths, and README Colab links.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"

EXPECTED_NOTEBOOKS = (
    "01_shobdo_quickstart_inference.ipynb",
    "02_shobdo_mechanistic_interpretability.ipynb",
)

FORBIDDEN_LOCAL_PATHS = (
    "/home/ubuntu",
    "/Users/",
    "C:\\Users\\",
    "/root/",
)


def _cell_source(cell: dict) -> str:
    src = cell.get("source", "")
    return "".join(src) if isinstance(src, list) else str(src)


def test_notebooks_valid_nbformat4_clean_ast_and_hygiene():
    for name in EXPECTED_NOTEBOOKS:
        path = NOTEBOOKS_DIR / name
        assert path.is_file(), f"Missing notebook: {path}"
        raw_text = path.read_text(encoding="utf-8")
        assert "\u2014" not in raw_text, f"Found em-dash in {path}"
        for bad in FORBIDDEN_LOCAL_PATHS:
            assert bad not in raw_text, f"Found machine-local path {bad!r} in {path}"

        nb = json.loads(raw_text)
        assert nb.get("nbformat") == 4, f"{name}: expected nbformat == 4"
        assert int(nb.get("nbformat_minor", 0)) >= 5, f"{name}: expected nbformat_minor >= 5"
        meta = nb.get("metadata") or {}
        assert "kernelspec" in meta and meta["kernelspec"].get("language") == "python", f"{name}: invalid kernelspec"

        cells = nb.get("cells")
        assert isinstance(cells, list) and len(cells) >= 4, f"{name}: expected >= 4 cells"
        seen_ids: set[str] = set()
        code_cells = 0

        for idx, cell in enumerate(cells):
            cid = cell.get("id")
            assert isinstance(cid, str) and cid and cid not in seen_ids, f"{name} cell {idx}: missing or duplicate id {cid!r}"
            seen_ids.add(cid)

            ctype = cell.get("cell_type")
            assert ctype in ("markdown", "code"), f"{name} cell {idx}: unexpected cell_type {ctype!r}"
            src = _cell_source(cell)
            assert src.strip(), f"{name} cell {idx} ({cid}): empty source"

            if ctype == "code":
                code_cells += 1
                assert cell.get("execution_count") is None, f"{name} cell {cid}: execution_count must be null"
                assert cell.get("outputs") == [], f"{name} cell {cid}: outputs must be empty (zero fabricated outputs)"
                ast.parse(src, filename=f"{name}:{cid}")

        assert code_cells >= 3, f"{name}: expected >= 3 executable code cells"


def test_notebooks_cover_required_shobdo_workflows_and_readme_links():
    nb1 = (NOTEBOOKS_DIR / "01_shobdo_quickstart_inference.ipynb").read_text(encoding="utf-8")
    for token in (
        "muhib-karim/shobdo",
        ".[onnx]",
        "Phonology",
        "SenseONNX",
        "VoiceONNX",
        "<bn>",
        "<mix>",
        "<dialect>",
        "<fix>",
        "Audio",
        "shobdo-voice-lite",
    ):
        assert token in nb1, f"01_shobdo_quickstart_inference.ipynb missing {token!r}"

    nb2 = (NOTEBOOKS_DIR / "02_shobdo_mechanistic_interpretability.ipynb").read_text(encoding="utf-8")
    for token in (
        "metrics.json",
        "inside_data.json",
        "matplotlib",
        "phoneme_pca",
        "articulatory_distances",
        "lesion_paradox",
        "layer_lesion_sweep",
        "weight_anatomy",
        "loop_depth_ablation",
    ):
        assert token in nb2, f"02_shobdo_mechanistic_interpretability.ipynb missing {token!r}"

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for name in EXPECTED_NOTEBOOKS:
        colab_url = f"https://colab.research.google.com/github/muhib-karim/shobdo/blob/main/notebooks/{name}"
        assert colab_url in readme, f"README.md missing Colab link {colab_url}"
