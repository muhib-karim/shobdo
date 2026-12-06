"""Fail-closed Shobdo ModelHub: HTTPS host allowlist, atomic .part writes, and SHA-256 verification."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Callable
from urllib.parse import urljoin, urlparse
import urllib.request

ALLOWED_HOSTS = frozenset({
    "huggingface.co",
    "github.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
})

ALLOWED_HOST_SUFFIXES = (".hf.co",)

DEFAULT_REGISTRY_PATH = Path(__file__).resolve().parent / "registry.v2.json"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "shobdo" / "models"


def is_allowed_host(host: str) -> bool:
    """Return True iff host is in ALLOWED_HOSTS or a strict valid subdomain of ALLOWED_HOST_SUFFIXES."""
    norm = (host or "").strip().lower().rstrip(".")
    if not norm:
        return False
    if norm in ALLOWED_HOSTS:
        return True
    if norm.startswith(".") or ".." in norm:
        return False
    return any(norm.endswith(sfx) and len(norm) > len(sfx) for sfx in ALLOWED_HOST_SUFFIXES)


def validate_mirror_url(url: str) -> str:
    """Enforce HTTPS and strict mirror host allowlist (including *.hf.co LFS/Xet CDN redirects)."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not is_allowed_host(host):
        raise ValueError(
            f"Mirror URL host {host!r} (scheme={parsed.scheme!r}) is not in HTTPS allowlist "
            f"{sorted(ALLOWED_HOSTS)} or *{ALLOWED_HOST_SUFFIXES}"
        )
    return url


class _ValidatedRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Validate every HTTP redirect hop against the HTTPS allowlist before opening it."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urljoin(req.full_url, newurl)
        validate_mirror_url(target)
        return super().redirect_request(req, fp, code, msg, headers, target)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _default_download(url: str) -> bytes:
    validate_mirror_url(url)
    opener = urllib.request.build_opener(_ValidatedRedirectHandler)
    req = urllib.request.Request(url, headers={"User-Agent": "shobdo-model-hub/1.0.0"})
    with opener.open(req, timeout=60) as resp:
        final_url = resp.geturl()
        if final_url:
            validate_mirror_url(final_url)
        return resp.read()


class ModelHub:
    """Zero-dependency fail-closed model downloader and local cache verifier."""

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        registry_path: str | Path | None = None,
        downloader: Callable[[str], bytes] | None = None,
    ):
        self.cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
        self.registry_path = Path(registry_path) if registry_path is not None else DEFAULT_REGISTRY_PATH
        self.downloader = downloader or _default_download
        self.registry = json.loads(self.registry_path.read_text(encoding="utf-8"))

    def list_models(self) -> dict[str, list[str]]:
        fams = self.registry.get("families", {})
        return {fam: sorted(variants.keys()) for fam, variants in fams.items()}

    def _entry(self, family: str, variant: str) -> dict:
        fams = self.registry.get("families", {})
        if family not in fams:
            raise KeyError(f"Unknown model family {family!r}; expected one of {sorted(fams)}")
        variants = fams[family]
        if variant not in variants:
            raise KeyError(f"Unknown variant {variant!r} for family {family!r}; expected one of {sorted(variants)}")
        return variants[variant]

    def _ensure_single(self, filename: str, expected_sha256: str, mirrors: list[str], verify_cached: bool = True) -> Path:
        if not expected_sha256 or len(expected_sha256) != 64:
            raise ValueError(f"Fail-closed SHA-256 required for {filename}; registry sha256={expected_sha256!r}")
        if not mirrors:
            raise ValueError(f"No mirrors configured for {filename}")
        for url in mirrors:
            validate_mirror_url(url)

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        dest = self.cache_dir / filename
        if dest.is_file():
            if not verify_cached or sha256_file(dest) == expected_sha256:
                return dest
            dest.unlink(missing_ok=True)

        last_err: Exception | None = None
        for url in mirrors:
            part = self.cache_dir / f"{filename}.part.{os.getpid()}"
            try:
                data = self.downloader(url)
                part.write_bytes(data)
                actual = sha256_file(part)
                if actual != expected_sha256:
                    part.unlink(missing_ok=True)
                    raise ValueError(f"SHA-256 mismatch for {filename} from {url}: expected {expected_sha256}, got {actual}")
                os.replace(part, dest)
                return dest
            except ValueError:
                part.unlink(missing_ok=True)
                raise
            except Exception as exc:
                part.unlink(missing_ok=True)
                last_err = exc
                continue
        raise RuntimeError(f"All mirrors failed for {filename}: {last_err}") from last_err

    def ensure(self, family: str, variant: str = "default", verify_cached: bool = True) -> Path:
        entry = self._entry(family, variant)
        return self._ensure_single(
            filename=entry["file"],
            expected_sha256=entry.get("sha256", ""),
            mirrors=entry.get("mirrors", []),
            verify_cached=verify_cached,
        )

    def ensure_bundle(self, family: str, variant: str = "default", verify_cached: bool = True) -> list[Path]:
        entry = self._entry(family, variant)
        files = entry.get("files")
        if not files:
            return [self.ensure(family, variant, verify_cached=verify_cached)]
        return [
            self._ensure_single(
                filename=f["file"],
                expected_sha256=f.get("sha256", ""),
                mirrors=f.get("mirrors", []),
                verify_cached=verify_cached,
            )
            for f in files
        ]
