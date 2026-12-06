"""Build deterministic client-side search index (`web/assets/docs_index.json`) for Shobdo Docs Portal v2."""

from __future__ import annotations

import json
from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[1]


def _extract_title(text: str, fallback: str) -> str:
    m = re.search(r"^#\s+(.+)$", text, flags=re.MULTILINE)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"<title>([^<]+)</title>", text, flags=re.IGNORECASE)
    if m2:
        return m2.group(1).strip()
    return fallback


def build_index(repo_root: Path = REPO_ROOT) -> dict:
    entries: list[dict] = []
    # 1. Markdown docs
    for md in sorted((repo_root / "docs").glob("*.md")):
        raw = md.read_text(encoding="utf-8")
        snippet = " ".join(re.sub(r"[#`*_\[\]()]", " ", raw).split())[:220]
        entries.append({
            "kind": "doc",
            "title": _extract_title(raw, md.stem),
            "path": f"docs/{md.name}",
            "url": f"https://github.com/muhib-karim/shobdo/blob/main/docs/{md.name}",
            "snippet": snippet,
        })
    # 2. Offline web apps
    apps_dir = repo_root / "web" / "apps"
    if apps_dir.is_dir():
        for html in sorted(apps_dir.glob("*.html")):
            raw = html.read_text(encoding="utf-8")
            entries.append({
                "kind": "app",
                "title": _extract_title(raw, html.stem),
                "path": f"web/apps/{html.name}",
                "url": f"./apps/{html.name}",
                "snippet": f"Turnkey offline browser app: {html.stem.replace('-', ' ')}",
            })
    # 3. Notebooks
    for nb in sorted((repo_root / "notebooks").glob("*.ipynb")):
        entries.append({
            "kind": "notebook",
            "title": nb.stem.replace("_", " "),
            "path": f"notebooks/{nb.name}",
            "url": f"https://colab.research.google.com/github/muhib-karim/shobdo/blob/main/notebooks/{nb.name}",
            "snippet": f"Interactive Colab/Jupyter notebook: {nb.name}",
        })
    # 4. Turnkey Python examples
    for py in sorted((repo_root / "examples").glob("*.py")):
        first_line = py.read_text(encoding="utf-8").splitlines()[0].strip(' "\'')
        entries.append({
            "kind": "example",
            "title": py.stem.replace("_", " "),
            "path": f"examples/{py.name}",
            "url": f"https://github.com/muhib-karim/shobdo/blob/main/examples/{py.name}",
            "snippet": first_line[:220],
        })
    # 5. CLI & Local Server quick entries
    entries.append({
        "kind": "cli",
        "title": "shobdo serve (OpenAI-compatible local HTTP daemon)",
        "path": "shobdo/server.py",
        "url": "#local-server",
        "snippet": "Run shobdo serve --host 127.0.0.1 --port 8080 for /v1/audio/speech, /v1/audio/transcriptions, /v1/sense, /v1/ocr.",
    })
    return {"schema_version": 2, "count": len(entries), "entries": entries}


def main() -> None:
    idx = build_index(REPO_ROOT)
    out = REPO_ROOT / "web" / "assets" / "docs_index.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(idx, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out} ({idx['count']} entries)")


if __name__ == "__main__":
    main()
