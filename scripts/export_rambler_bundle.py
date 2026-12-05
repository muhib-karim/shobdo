"""Package Shobdo Sense INT8 ONNX artifacts into a SHA-256-verified Android/Edge bundle
compatible with muhib-karim/Rambler-Bangla's fail-closed model verification contract.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

REQUIRED_FILES = (
    "shobdo-sense-encoder-int8.onnx",
    "shobdo-sense-decoder-int8.onnx",
    "shobdo-sense-tokenizer.json",
    "shobdo-sense-meta.json",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_bundle(models_dir: Path, out_dir: Path, release_tag: str = "v0.1.0") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    missing = [name for name in REQUIRED_FILES if not (models_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing Shobdo Sense model files in {models_dir}: {missing}")

    meta = json.loads((models_dir / "shobdo-sense-meta.json").read_text(encoding="utf-8"))
    files_entry = []
    sha_lines = []
    total_bytes = 0

    for name in REQUIRED_FILES:
        src = models_dir / name
        dst = out_dir / name
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
        digest = sha256_file(dst)
        size = dst.stat().st_size
        total_bytes += size
        sha_lines.append(f"{digest}  {name}")
        files_entry.append({
            "filename": name,
            "bytes": size,
            "sha256": digest,
            "release_url": f"https://github.com/muhib-karim/shobdo/releases/download/{release_tag}/{name}",
        })

    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "bundle": "shobdo-sense-rambler-edge",
        "release_tag": release_tag,
        "license": "Apache-2.0",
        "runtime": "onnxruntime-android >= 1.19 (CPUExecutionProvider / NNAPI)",
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / 1e6, 2),
        "modes": {
            "ALL_BANGLA": "<bn>",
            "MIXED_BN_EN": "<mix>",
            "REGIONAL_DIALECT": "<dialect>",
            "ASR_REPAIR": "<fix>",
        },
        "frontend_fingerprint": meta.get("frontend", {}).get("fingerprint"),
        "files": files_entry,
    }
    (out_dir / "rambler_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--release-tag", default="v0.1.0")
    args = parser.parse_args()
    manifest = export_bundle(args.models_dir, args.output, args.release_tag)
    print(json.dumps({"output": str(args.output), "total_mb": manifest["total_mb"], "files": len(manifest["files"])}))


if __name__ == "__main__":
    main()
