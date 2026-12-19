#!/usr/bin/env python3
"""Validate and deploy the standalone hf_space_static/ app to a free Hugging Face Static Space."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE_DIR = REPO_ROOT / "hf_space_static"
DEFAULT_REPO_ID = "muhib-karim/shobdo-v3-studio"
DEFAULT_TOKEN_FILE = Path("/home/ubuntu/.cache/huggingface/token")

REQUIRED_FILES: tuple[str, ...] = ("README.md", "index.html", "style.css", "app.js")
FORBIDDEN_JS_TOKENS: tuple[str, ...] = (
    "innerHTML",
    "outerHTML",
    "insertAdjacentHTML",
    "document.write",
    "eval(",
    "new Function",
    "Function(",
)


def resolve_hf_token(token_file: Path | None = None) -> tuple[str | None, str | None]:
    """Read HF write token from explicit file, SHOBDO_HF_TOKEN_FILE, default cache file, or HF_TOKEN."""
    candidates: list[tuple[str, Path]] = []
    if token_file is not None:
        candidates.append((f"--token-file:{token_file}", token_file))
    if env_fp := os.environ.get("SHOBDO_HF_TOKEN_FILE", "").strip():
        candidates.append(("SHOBDO_HF_TOKEN_FILE", Path(env_fp)))
    candidates.append((str(DEFAULT_TOKEN_FILE), DEFAULT_TOKEN_FILE))
    home_tok = Path.home() / ".cache" / "huggingface" / "token"
    if home_tok != DEFAULT_TOKEN_FILE:
        candidates.append((str(home_tok), home_tok))

    for label, fp in candidates:
        if fp.is_file():
            tok = fp.read_text(encoding="utf-8").strip()
            if tok:
                return tok, label

    for env_name in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        tok = os.environ.get(env_name, "").strip()
        if tok:
            return tok, env_name
    return None, None


def _parse_frontmatter(readme_text: str) -> dict[str, str]:
    m = re.match(r"^---\s*\n(.*?)\n---\s*(?:\n|$)", readme_text, flags=re.S)
    if not m:
        raise ValueError("README.md is missing YAML frontmatter delimited by '---'")
    parsed: dict[str, str] = {}
    for line in m.group(1).splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        k, v = stripped.split(":", 1)
        parsed[k.strip()] = v.strip().strip('"').strip("'")
    return parsed


def validate_static_bundle(source_dir: Path) -> dict[str, Any]:
    """Verify static Space files, YAML frontmatter, zero em-dashes, and strict CSP/DOM hygiene."""
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Static Space directory does not exist: {source_dir}")

    missing = [name for name in REQUIRED_FILES if not (source_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required static Space files in {source_dir}: {missing}")

    em_dash = "\u2014"
    files_info: list[dict[str, Any]] = []
    for p in sorted(source_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(source_dir).as_posix()
        txt = p.read_text(encoding="utf-8")
        if em_dash in txt:
            raise ValueError(f"Forbidden Unicode em-dash found in {rel}")
        files_info.append({"path": rel, "bytes": p.stat().st_size})

    readme_txt = (source_dir / "README.md").read_text(encoding="utf-8")
    fm = _parse_frontmatter(readme_txt)
    if fm.get("sdk") != "static":
        raise ValueError(f"README.md frontmatter sdk must be 'static', got {fm.get('sdk')!r}")
    if fm.get("app_file") != "index.html":
        raise ValueError(f"README.md frontmatter app_file must be 'index.html', got {fm.get('app_file')!r}")
    if fm.get("license") != "apache-2.0":
        raise ValueError(f"README.md frontmatter license must be 'apache-2.0', got {fm.get('license')!r}")
    for req_key in ("title", "short_description"):
        if not fm.get(req_key):
            raise ValueError(f"README.md frontmatter is missing non-empty {req_key!r}")

    html_txt = (source_dir / "index.html").read_text(encoding="utf-8")
    if 'http-equiv="Content-Security-Policy"' not in html_txt:
        raise ValueError("index.html is missing Content-Security-Policy meta tag")
    if "style=" in html_txt:
        raise ValueError("index.html contains forbidden inline style= attribute")
    if re.search(r"\son[a-z]+\s*=", html_txt, flags=re.IGNORECASE):
        raise ValueError("index.html contains forbidden inline on*= event handler")
    if re.search(r"<script\b(?![^>]*\bsrc=)[^>]*>", html_txt, flags=re.IGNORECASE):
        raise ValueError("index.html contains forbidden inline <script> tag")

    js_txt = (source_dir / "app.js").read_text(encoding="utf-8")
    for bad in FORBIDDEN_JS_TOKENS:
        if bad in js_txt:
            raise ValueError(f"app.js contains forbidden DOM/eval token: {bad}")

    css_txt = (source_dir / "style.css").read_text(encoding="utf-8")
    if "transition: all" in css_txt or "transition:all" in css_txt:
        raise ValueError("style.css contains forbidden 'transition: all'")

    return {
        "source_dir": str(source_dir),
        "frontmatter": fm,
        "files": files_info,
        "total_bytes": sum(f["bytes"] for f in files_info),
    }


def deploy_static_space(
    *,
    repo_id: str,
    source_dir: Path,
    push: bool,
    dry_run: bool,
    token_file: Path | None,
    commit_message: str,
) -> dict[str, Any]:
    """Validate static bundle and optionally create/upload to Hugging Face Static Space."""
    bundle = validate_static_bundle(source_dir)
    tok, tok_source = resolve_hf_token(token_file)
    will_push = bool(push and not dry_run)

    plan: dict[str, Any] = {
        "status": "ok",
        "mode": "push" if will_push else "dry_run",
        "repo_id": repo_id,
        "repo_type": "space",
        "space_sdk": "static",
        "space_url": f"https://huggingface.co/spaces/{repo_id}",
        "token_found": bool(tok),
        "token_source": tok_source,
        "commit_message": commit_message,
        "bundle": bundle,
    }

    if not will_push:
        return plan

    if not tok:
        raise SystemExit(
            f"Missing Hugging Face write token (checked --token-file, SHOBDO_HF_TOKEN_FILE, {DEFAULT_TOKEN_FILE}, HF_TOKEN)."
        )

    from huggingface_hub import HfApi

    api = HfApi(token=tok)
    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="static",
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
    p.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="Target HF Space repository ID")
    p.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR, help="Path to hf_space_static directory")
    p.add_argument("--token-file", type=Path, default=None, help="Optional HF token file path override")
    p.add_argument("--commit-message", default="Deploy Shobdo v3 Bangla Studio static Space", help="HF commit message")
    p.add_argument("--dry-run", action="store_true", help="Validate bundle and print deployment plan without uploading")
    p.add_argument("--push", action="store_true", help="Create static Space if needed and upload hf_space_static/")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON summary")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    effective_dry_run = bool(args.dry_run or not args.push)
    res = deploy_static_space(
        repo_id=args.repo_id,
        source_dir=args.source_dir,
        push=bool(args.push),
        dry_run=effective_dry_run,
        token_file=args.token_file,
        commit_message=args.commit_message,
    )
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print(
            f"[deploy-static-space] mode={res['mode']} repo={res['repo_id']} sdk={res['space_sdk']} "
            f"files={len(res['bundle']['files'])} bytes={res['bundle']['total_bytes']} "
            f"token_found={res['token_found']} ({res['token_source'] or 'none'})"
        )
        for f in res["bundle"]["files"]:
            print(f"  - {f['path']} ({f['bytes']} B)")
        print(f"[deploy-static-space] Space URL: {res['space_url']}")
        if res.get("commit_url"):
            print(f"[deploy-static-space] Commit: {res['commit_url']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
