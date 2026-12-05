"""Package Shobdo Sense (and optional Shobdo Voice Full/Lite) ONNX artifacts into a
SHA-256-verified Android/Edge bundle compatible with muhib-karim/Rambler-Bangla's
fail-closed model verification contract.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shobdo._version import __version__  # noqa: E402

REQUIRED_SENSE_FILES = (
    "shobdo-sense-encoder-int8.onnx",
    "shobdo-sense-decoder-int8.onnx",
    "shobdo-sense-tokenizer.json",
    "shobdo-sense-meta.json",
)
REQUIRED_FILES = REQUIRED_SENSE_FILES

VOICE_FULL_FILES = (
    "shobdo-voice-v0.1.onnx",
    "shobdo-voice-v0.1.json",
)

VOICE_LITE_FILES = (
    "shobdo-voice-lite-v0.1.onnx",
    "shobdo-voice-lite-v0.1.json",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_bundle(
    models_dir: Path,
    out_dir: Path,
    release_tag: str = "v0.1.0",
    include_voice: bool = False,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    missing = [name for name in REQUIRED_SENSE_FILES if not (models_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing Shobdo Sense model files in {models_dir}: {missing}")

    selected_files: list[str] = list(REQUIRED_SENSE_FILES)
    voice_variants: list[str] = []
    voice_frontend_fp: str | None = None

    if include_voice:
        missing_voice = [name for name in VOICE_FULL_FILES if not (models_dir / name).is_file()]
        if missing_voice:
            raise FileNotFoundError(f"Missing Shobdo Voice Full files in {models_dir}: {missing_voice}")
        selected_files.extend(VOICE_FULL_FILES)
        voice_variants.append("full")
        v_meta = json.loads((models_dir / "shobdo-voice-v0.1.json").read_text(encoding="utf-8"))
        voice_frontend_fp = v_meta.get("frontend_fingerprint")

        lite_present = [name for name in VOICE_LITE_FILES if (models_dir / name).is_file()]
        if len(lite_present) == len(VOICE_LITE_FILES):
            selected_files.extend(VOICE_LITE_FILES)
            voice_variants.append("lite")
        elif lite_present:
            missing_lite = [name for name in VOICE_LITE_FILES if name not in lite_present]
            raise FileNotFoundError(f"Incomplete Shobdo Voice Lite pair in {models_dir}; missing: {missing_lite}")

    meta = json.loads((models_dir / "shobdo-sense-meta.json").read_text(encoding="utf-8"))
    files_entry = []
    sha_lines = []
    total_bytes = 0

    for name in selected_files:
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
    manifest: dict = {
        "schema_version": 1,
        "bundle": "shobdo-sense-rambler-edge" if not include_voice else "shobdo-full-rambler-edge",
        "package_version": __version__,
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
    if include_voice:
        manifest["voice_variants"] = voice_variants
        if voice_frontend_fp is not None:
            manifest["voice_frontend_fingerprint"] = voice_frontend_fp

    (out_dir / "rambler_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--release-tag", default="v0.1.0")
    parser.add_argument(
        "--include-voice",
        action="store_true",
        help="Also bundle Shobdo Voice Full (and optional Pruned Lite) ONNX + JSON sidecars with SHA-256 digests",
    )
    args = parser.parse_args()
    manifest = export_bundle(args.models_dir, args.output, args.release_tag, include_voice=args.include_voice)
    print(json.dumps({
        "output": str(args.output),
        "package_version": manifest["package_version"],
        "total_mb": manifest["total_mb"],
        "files": len(manifest["files"]),
        "voice_variants": manifest.get("voice_variants", []),
    }))


if __name__ == "__main__":
    main()
