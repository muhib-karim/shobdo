"""Fail-closed Shobdo ModelHub: HTTPS host allowlist, atomic .part writes, and SHA-256 verification."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
from typing import Callable
from urllib.parse import urljoin, urlparse
import urllib.request

ALLOWED_HOSTS = frozenset({"huggingface.co", "github.com", "objects.githubusercontent.com", "raw.githubusercontent.com", "release-assets.githubusercontent.com"})
ALLOWED_HOST_SUFFIXES, MAX_FILE_BYTES, MAX_REDIRECTS = (".hf.co",), 30_000_000, 5
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
DEFAULT_REGISTRY_PATH = Path(__file__).resolve().parent / "registry.v2.json"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "shobdo" / "models"


def is_allowed_host(host: str) -> bool:
    norm = (host or "").strip().lower().rstrip(".")
    if not norm or norm.startswith(".") or ".." in norm: return False
    return norm in ALLOWED_HOSTS or any(norm.endswith(s) and len(norm) > len(s) for s in ALLOWED_HOST_SUFFIXES)


def validate_mirror_url(url: str) -> str:
    if not isinstance(url, str) or not url or any(ch.isspace() or ord(ch) < 32 for ch in url):
        raise ValueError(f"Invalid mirror URL {url!r}")
    p = urlparse(url); host = (p.hostname or "").lower()
    if p.scheme != "https" or p.username is not None or p.password is not None or not is_allowed_host(host):
        raise ValueError(f"Mirror URL host {host!r} (scheme={p.scheme!r}) is not in HTTPS allowlist {sorted(ALLOWED_HOSTS)} or *{ALLOWED_HOST_SUFFIXES}")
    return url


class _ValidatedRedirectHandler(urllib.request.HTTPRedirectHandler):
    max_redirections = MAX_REDIRECTS
    http_error_308 = urllib.request.HTTPRedirectHandler.http_error_302

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urljoin(req.full_url, newurl)
        validate_mirror_url(target)
        return super().redirect_request(req, fp, code, msg, headers, target)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()


def _build_https_opener() -> urllib.request.OpenerDirector:
    opener = urllib.request.OpenerDirector()
    for h in (urllib.request.ProxyHandler(), urllib.request.HTTPSHandler(), _ValidatedRedirectHandler(), urllib.request.HTTPDefaultErrorHandler(), urllib.request.HTTPErrorProcessor()):
        opener.add_handler(h)
    return opener


def _default_download(url: str, max_bytes: int = MAX_FILE_BYTES) -> bytes:
    validate_mirror_url(url)
    req = urllib.request.Request(url, headers={"User-Agent": "shobdo-model-hub/2.0.0"})
    with _build_https_opener().open(req, timeout=60) as resp:
        if final_url := resp.geturl(): validate_mirror_url(final_url)
        chunks, total = [], 0
        while buf := resp.read(65536):
            total += len(buf)
            if total >= max_bytes: raise ValueError(f"Artifact from {url} exceeds {max_bytes:,} byte edge cap")
            chunks.append(buf)
        return b"".join(chunks)


class ModelHub:
    """Zero-dependency fail-closed model downloader and local cache verifier."""

    def __init__(self, cache_dir: str | Path | None = None, registry_path: str | Path | None = None, downloader: Callable[[str], bytes] | None = None):
        self.cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
        self.registry_path = Path(registry_path) if registry_path is not None else DEFAULT_REGISTRY_PATH
        self.downloader = downloader or _default_download
        self.registry = json.loads(self.registry_path.read_text(encoding="utf-8"))

    def list_models(self) -> dict[str, list[str]]:
        return {fam: sorted(v.keys()) for fam, v in self.registry.get("families", {}).items()}

    def _entry(self, family: str, variant: str) -> dict:
        fams = self.registry.get("families", {})
        if family not in fams: raise KeyError(f"Unknown model family {family!r}; expected one of {sorted(fams)}")
        if variant not in fams[family]: raise KeyError(f"Unknown variant {variant!r} for family {family!r}; expected one of {sorted(fams[family])}")
        return fams[family][variant]

    def _ensure_single(self, filename: str, expected_sha256: str, mirrors: list[str], verify_cached: bool = True) -> Path:
        if not filename or Path(filename).name != filename or "/" in filename or "\\" in filename or filename in (".", ".."):
            raise ValueError(f"Unsafe artifact filename: {filename!r}")
        exp_sha = (expected_sha256 or "").strip().lower()
        if not _SHA256_RE.fullmatch(exp_sha): raise ValueError(f"Fail-closed SHA-256 required for {filename}; registry sha256={expected_sha256!r}")
        if not mirrors: raise ValueError(f"No mirrors configured for {filename}")
        for url in mirrors: validate_mirror_url(url)
        max_bytes = int(self.registry.get("max_file_bytes", MAX_FILE_BYTES))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        dest = self.cache_dir / filename
        if dest.is_file():
            if not verify_cached or sha256_file(dest) == exp_sha: return dest
            dest.unlink(missing_ok=True)
        last_err: Exception | None = None
        for url in mirrors:
            part = self.cache_dir / f"{filename}.part.{os.getpid()}"
            try:
                data = self.downloader(url)
                if len(data) >= max_bytes: raise ValueError(f"Artifact {filename} ({len(data):,} bytes) exceeds {max_bytes:,} byte edge cap")
                part.write_bytes(data)
                if (actual := sha256_file(part)) != exp_sha:
                    part.unlink(missing_ok=True)
                    raise ValueError(f"SHA-256 mismatch for {filename} from {url}: expected {exp_sha}, got {actual}")
                os.replace(part, dest)
                return dest
            except ValueError:
                part.unlink(missing_ok=True); raise
            except Exception as exc:
                part.unlink(missing_ok=True); last_err = exc
        raise RuntimeError(f"All mirrors failed for {filename}: {last_err}") from last_err

    def ensure(self, family: str, variant: str = "default", verify_cached: bool = True) -> Path:
        e = self._entry(family, variant)
        return self._ensure_single(e["file"], e.get("sha256", ""), e.get("mirrors", []), verify_cached=verify_cached)

    def ensure_bundle(self, family: str, variant: str = "default", verify_cached: bool = True) -> list[Path]:
        e = self._entry(family, variant)
        if not (files := e.get("files")): return [self.ensure(family, variant, verify_cached=verify_cached)]
        return [self._ensure_single(f["file"], f.get("sha256", ""), f.get("mirrors", []), verify_cached=verify_cached) for f in files]


__all__ = ["ALLOWED_HOSTS", "ALLOWED_HOST_SUFFIXES", "DEFAULT_CACHE_DIR", "DEFAULT_REGISTRY_PATH", "MAX_FILE_BYTES", "MAX_REDIRECTS", "ModelHub", "is_allowed_host", "sha256_bytes", "sha256_file", "validate_mirror_url"]
