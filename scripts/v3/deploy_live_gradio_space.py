#!/usr/bin/env python3
"""Validate and deploy the interactive hf_space_live/ Gradio Space to Hugging Face Hub."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import re
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.v3.deploy_static_space import _parse_frontmatter, resolve_hf_token

DEFAULT_SOURCE_DIR = REPO_ROOT / "hf_space_live"
DEFAULT_REPO_ID = "muhib-karim/shobdo-live"
REQUIRED_FILES: tuple[str, ...] = ("README.md", "app.py", "requirements.txt")


def validate_gradio_bundle(source_dir: Path) -> dict[str, Any]:
    """Validate Gradio Space metadata, Python syntax, and zero Unicode em-dashes."""
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Gradio Space directory does not exist: {source_dir}")

    missing = [name for name in REQUIRED_FILES if not (source_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required Gradio Space files in {source_dir}: {missing}")

    em_dash = "\u2014"
    files_info: list[dict[str, Any]] = []
    for p in sorted(source_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(source_dir).as_posix()
        if "__pycache__" in p.parts or p.suffix == ".pyc" or p.name == ".DS_Store":
            continue
        txt = p.read_text(encoding="utf-8")
        if em_dash in txt:
            raise ValueError(f"Forbidden Unicode em-dash found in {rel}")
        files_info.append({"path": rel, "bytes": p.stat().st_size})

    readme_txt = (source_dir / "README.md").read_text(encoding="utf-8")
    fm = _parse_frontmatter(readme_txt)
    if fm.get("sdk") != "gradio":
        raise ValueError(f"README.md frontmatter sdk must be 'gradio', got {fm.get('sdk')!r}")
    if fm.get("app_file") != "app.py":
        raise ValueError(f"README.md frontmatter app_file must be 'app.py', got {fm.get('app_file')!r}")
    if fm.get("license") != "apache-2.0":
        raise ValueError(f"README.md frontmatter license must be 'apache-2.0', got {fm.get('license')!r}")

    app_src = (source_dir / "app.py").read_text(encoding="utf-8")
    ast.parse(app_src, filename="app.py")

    if not re.search(r"faster-whisper", (source_dir / "requirements.txt").read_text(encoding="utf-8")):
        raise ValueError("requirements.txt must declare faster-whisper")

    return {
        "source_dir": str(source_dir),
        "frontmatter": fm,
        "files": files_info,
        "total_bytes": sum(f["bytes"] for f in files_info),
    }


def deploy_gradio_space(
    *,
    repo_id: str,
    source_dir: Path,
    push: bool,
    dry_run: bool,
    token_file: Path | None,
    commit_message: str,
) -> dict[str, Any]:
    bundle = validate_gradio_bundle(source_dir)
    tok, tok_source = resolve_hf_token(token_file)
    will_push = bool(push and not dry_run)

    plan: dict[str, Any] = {
        "status": "ok",
        "mode": "push" if will_push else "dry_run",
        "repo_id": repo_id,
        "repo_type": "space",
        "space_sdk": "gradio",
        "space_url": f"https://huggingface.co/spaces/{repo_id}",
        "token_found": bool(tok),
        "token_source": tok_source,
        "commit_message": commit_message,
        "bundle": bundle,
    }
    if not will_push:
        return plan

    if not tok:
        raise SystemExit("Missing Hugging Face write token for Gradio Space deploy.")

    from huggingface_hub import HfApi

    api = HfApi(token=tok)
    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="gradio",
        exist_ok=True,
    )
    commit_info = api.upload_folder(
        folder_path=str(source_dir),
        repo_id=repo_id,
        repo_type="space",
        commit_message=commit_message,
        ignore_patterns=["*.pyc", "__pycache__/**", ".DS_Store"],
    )
    plan["commit_url"] = str(getattr(commit_info, "commit_url", "") or getattr(commit_info, "oid", "") or "")
    return plan


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    p.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    p.add_argument("--token-file", type=Path, default=None)
    p.add_argument("--commit-message", default="Deploy Shobdo Live Bangla ASR Gradio Space")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--push", action="store_true")
    p.add_argument("--json", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    res = deploy_gradio_space(
        repo_id=args.repo_id,
        source_dir=args.source_dir,
        push=bool(args.push),
        dry_run=bool(args.dry_run or not args.push),
        token_file=args.token_file,
        commit_message=args.commit_message,
    )
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print(f"[{res['mode']}] {res['repo_id']} ({res['space_url']}) files={len(res['bundle']['files'])} bytes={res['bundle']['total_bytes']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
