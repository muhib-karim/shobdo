"""Resilient 3-tier checkpoint banking & download helper (HF Hub -> GitHub Draft Release -> local manifest)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.request

DEFAULT_GH_REPO = os.environ.get("SHOBDO_GH_REPO", "muhib-karim/shobdo")
DEFAULT_STAGING_TAG = os.environ.get("SHOBDO_STAGING_TAG", "ckpt-staging")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def retry_backoff(fn, attempts: int = 8, base_sleep: float = 2.0):
    last_err = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:
            last_err = exc
            if i + 1 == attempts:
                raise
            time.sleep(min(60.0, base_sleep * (2 ** i)))
    raise last_err


def _gh_api(url: str, token: str, method: str = "GET", data: bytes | None = None, content_type: str = "application/json") -> dict:
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", f"Bearer {token}")
    req.add_header("Accept", "application/vnd.github+json")
    req.add_header("User-Agent", "shobdo-colab-fleet")
    if data is not None:
        req.add_header("Content-Type", content_type)
    with urllib.request.urlopen(req, timeout=120) as resp:
        raw = resp.read()
        return json.loads(raw.decode("utf-8")) if raw else {}


def _ensure_gh_draft_release(repo: str, tag: str, token: str) -> dict:
    releases = _gh_api(f"https://api.github.com/repos/{repo}/releases?per_page=30", token)
    for rel in releases:
        if rel.get("tag_name") == tag:
            return rel
    payload = json.dumps({"tag_name": tag, "name": f"Shobdo {tag}", "draft": True, "prerelease": True}).encode("utf-8")
    return _gh_api(f"https://api.github.com/repos/{repo}/releases", token, method="POST", data=payload)


def bank_checkpoint(local_path: Path, job_id: str, step: int, *, hf_repo: str | None = None, keep_last: int = 2) -> dict:
    """Upload checkpoint atomically to Tier-1 HF Hub (if HF_TOKEN set) or Tier-2 GitHub Draft Release (if GITHUB_TOKEN set)."""
    local_path = Path(local_path)
    if not local_path.is_file():
        raise FileNotFoundError(local_path)
    digest = sha256_file(local_path)
    meta = {
        "job_id": job_id,
        "step": int(step),
        "filename": local_path.name,
        "bytes": local_path.stat().st_size,
        "sha256": digest,
        "timestamp": time.time(),
        "tier": "local-only",
    }
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    gh_token = os.environ.get("GITHUB_TOKEN")

    if hf_token and hf_repo:
        from huggingface_hub import HfApi

        api = HfApi(token=hf_token)
        remote_name = f"{job_id}/step-{step:08d}-{local_path.name}"
        retry_backoff(lambda: api.upload_file(path_or_fileobj=str(local_path), path_in_repo=remote_name, repo_id=hf_repo, repo_type="model"))
        meta["tier"] = "hf_hub"
        meta["remote_path"] = remote_name
        latest_bytes = json.dumps(meta, indent=2).encode("utf-8")
        retry_backoff(lambda: api.upload_file(path_or_fileobj=latest_bytes, path_in_repo=f"{job_id}/latest.json", repo_id=hf_repo, repo_type="model"))
        return meta

    if gh_token:
        rel = retry_backoff(lambda: _ensure_gh_draft_release(DEFAULT_GH_REPO, DEFAULT_STAGING_TAG, gh_token))
        upload_base = rel["upload_url"].split("{", 1)[0]
        asset_name = f"{job_id}__step-{step:08d}__{local_path.name}"
        # Prune older checkpoints beyond keep_last for this job_id
        existing = sorted(
            [a for a in rel.get("assets", []) if a.get("name", "").startswith(f"{job_id}__step-")],
            key=lambda a: a.get("name", ""),
        )
        while len(existing) >= keep_last:
            old = existing.pop(0)
            try:
                _gh_api(f"https://api.github.com/repos/{DEFAULT_GH_REPO}/releases/assets/{old['id']}", gh_token, method="DELETE")
            except urllib.error.HTTPError:
                pass
        raw = local_path.read_bytes()
        retry_backoff(lambda: _gh_api(f"{upload_base}?name={asset_name}", gh_token, method="POST", data=raw, content_type="application/octet-stream"))
        meta["tier"] = "github_draft_release"
        meta["remote_path"] = f"{DEFAULT_STAGING_TAG}/{asset_name}"
        return meta

    return meta
