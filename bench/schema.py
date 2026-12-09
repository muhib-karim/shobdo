"""Fail-closed SHA-256 lockfile verifier & typed telemetry schema for Shobdo-Bench v1.0."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_lockfile(lockfile_path: Path, repo_root: Path) -> dict:
    meta = json.loads(Path(lockfile_path).read_text(encoding="utf-8"))
    files = meta.get("files") or {}
    if not files:
        raise ValueError("Empty bench/lockfile.json")
    for rel, exp_sha in files.items():
        target = Path(repo_root) / rel
        if not target.is_file():
            raise FileNotFoundError(f"Locked benchmark asset missing: {rel}")
        got = sha256_path(target)
        if got != exp_sha:
            raise ValueError(f"Lockfile SHA-256 mismatch on {rel}: expected {exp_sha}, got {got}")
    return {"ok": True, "checked": len(files), "schema_version": meta.get("schema_version", 1)}
