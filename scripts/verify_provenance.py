"""Verify clean-room Apache-2.0 dataset/model provenance registry and AST-scan source fetches."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import sys

FETCH_FUNCS = {"snapshot_download", "hf_hub_download", "load_dataset", "from_pretrained", "urlretrieve"}


def _func_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def verify_registry_and_ast(repo_root: Path) -> dict:
    reg_path = repo_root / "data" / "provenance_registry.json"
    if not reg_path.is_file():
        raise FileNotFoundError(f"Missing provenance registry: {reg_path}")
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    allowed = set(reg["allowed_spdx"])
    blocked = [b.lower() for b in reg["blocked_sources"]]
    violations: list[str] = []

    registered_ids: set[str] = set()
    registered_urls: set[str] = set()
    for e in reg["entries"]:
        eid, spdx, kind = e["id"], e["spdx"], e["kind"]
        if kind != "eval_only" and spdx not in allowed:
            violations.append(f"Disallowed SPDX {spdx!r} on entry {eid!r}")
        for blk in blocked:
            if blk in eid.lower() or blk in e.get("canonical_url", "").lower():
                violations.append(f"Blocked source {blk!r} matched entry {eid!r}")
        registered_ids.add(eid)
        if url := e.get("canonical_url"):
            registered_urls.add(url)

    # AST-scan all Python files under shobdo*/ and scripts/ for literal fetch targets
    scan_dirs = [p for p in repo_root.iterdir() if p.is_dir() and (p.name.startswith("shobdo") or p.name == "scripts")]
    for d in scan_dirs:
        for py in sorted(d.rglob("*.py")):
            tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                fn = _func_name(node.func)
                if fn not in FETCH_FUNCS or not node.args:
                    continue
                arg0 = node.args[0]
                if not (isinstance(arg0, ast.Constant) and isinstance(arg0.value, str)):
                    continue
                val = arg0.value.strip()
                if not val or val.startswith(("/", "./", "../")):
                    continue
                for blk in blocked:
                    if blk in val.lower():
                        violations.append(f"Blocked source literal {val!r} in {py.relative_to(repo_root)}:{node.lineno}")
                if val not in registered_ids and val not in registered_urls:
                    violations.append(f"Unregistered fetch literal {val!r} in {py.relative_to(repo_root)}:{node.lineno}")

    return {"entries": len(reg["entries"]), "blocked_count": len(blocked), "violations": violations}


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    res = verify_registry_and_ast(root)
    if res["violations"]:
        for v in res["violations"]:
            print("PROVENANCE VIOLATION:", v, file=sys.stderr)
        raise SystemExit(1)
    print(f"PROVENANCE OK: {res['entries']} registered clean-room entries, {res['blocked_count']} blocked, 0 violations.")


if __name__ == "__main__":
    main()
