"""Tier-3 20 MB chunked transfer helper with SHA-256 verification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

CHUNK_BYTES = 20 * 1024 * 1024  # 20 MB


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def split_file(src: Path, out_dir: Path, chunk_bytes: int = CHUNK_BYTES) -> Path:
    src, out_dir = Path(src), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    full_hash = hashlib.sha256()
    parts = []
    idx = 0
    with src.open("rb") as fh:
        while True:
            buf = fh.read(chunk_bytes)
            if not buf:
                break
            full_hash.update(buf)
            pname = f"{src.name}.part{idx:04d}"
            (out_dir / pname).write_bytes(buf)
            parts.append({"file": pname, "bytes": len(buf), "sha256": _sha256(buf)})
            idx += 1
    manifest = out_dir / f"{src.name}.chunks.json"
    manifest.write_text(json.dumps({
        "filename": src.name,
        "total_bytes": src.stat().st_size,
        "sha256": full_hash.hexdigest(),
        "parts": parts,
    }, indent=2) + "\n", encoding="utf-8")
    return manifest


def reassemble_file(manifest_path: Path, dst: Path) -> Path:
    manifest_path, dst = Path(manifest_path), Path(dst)
    meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    full_hash = hashlib.sha256()
    with tmp.open("wb") as out:
        for p in meta["parts"]:
            buf = (manifest_path.parent / p["file"]).read_bytes()
            if _sha256(buf) != p["sha256"]:
                tmp.unlink(missing_ok=True)
                raise ValueError(f"Chunk SHA-256 mismatch on {p['file']}")
            full_hash.update(buf)
            out.write(buf)
    if full_hash.hexdigest() != meta["sha256"]:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"Reassembled SHA-256 mismatch for {meta['filename']}")
    tmp.replace(dst)
    return dst
