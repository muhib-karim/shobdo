"""Package Shobdo Sense (and optional Voice Full/Lite) ONNX artifacts into a SHA-256-verified Android/Edge bundle."""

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

MAX_EDGE_FILE_BYTES = 30_000_000
REQUIRED_SENSE_FILES = ("shobdo-sense-encoder-int8.onnx", "shobdo-sense-decoder-int8.onnx", "shobdo-sense-tokenizer.json", "shobdo-sense-meta.json")
REQUIRED_FILES = REQUIRED_SENSE_FILES
VOICE_FULL_FILES = ("shobdo-voice-v0.1.onnx", "shobdo-voice-v0.1.json")
VOICE_LITE_FILES = ("shobdo-voice-lite-v0.1.onnx", "shobdo-voice-lite-v0.1.json")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_bundle(models_dir: Path, out_dir: Path, release_tag: str = "v0.1.0", include_voice: bool = False) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    if missing := [n for n in REQUIRED_SENSE_FILES if not (models_dir / n).is_file()]:
        raise FileNotFoundError(f"Missing Shobdo Sense model files in {models_dir}: {missing}")

    selected, voice_variants, voice_fp = list(REQUIRED_SENSE_FILES), [], None
    if include_voice:
        if missing_v := [n for n in VOICE_FULL_FILES if not (models_dir / n).is_file()]:
            raise FileNotFoundError(f"Missing Shobdo Voice Full files in {models_dir}: {missing_v}")
        selected.extend(VOICE_FULL_FILES)
        voice_variants.append("full")
        voice_fp = json.loads((models_dir / "shobdo-voice-v0.1.json").read_text(encoding="utf-8")).get("frontend_fingerprint")
        lite = [n for n in VOICE_LITE_FILES if (models_dir / n).is_file()]
        if len(lite) == len(VOICE_LITE_FILES):
            selected.extend(VOICE_LITE_FILES)
            voice_variants.append("lite")
        elif lite:
            raise FileNotFoundError(f"Incomplete Shobdo Voice Lite pair in {models_dir}; missing: {[n for n in VOICE_LITE_FILES if n not in lite]}")

    meta = json.loads((models_dir / "shobdo-sense-meta.json").read_text(encoding="utf-8"))
    files_entry, sha_lines, total_bytes = [], [], 0
    for name in selected:
        src, dst = models_dir / name, out_dir / name
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
        digest, size = sha256_file(dst), dst.stat().st_size
        if size >= MAX_EDGE_FILE_BYTES:
            raise ValueError(f"Artifact {name} is {size:,} bytes, exceeding the strict <30,000,000-byte (30 MB) edge cap")
        total_bytes += size
        sha_lines.append(f"{digest}  {name}")
        files_entry.append({"filename": name, "bytes": size, "sha256": digest,
                            "release_url": f"https://github.com/muhib-karim/shobdo/releases/download/{release_tag}/{name}"})

    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    manifest: dict = {
        "schema_version": 1,
        "bundle": "shobdo-full-rambler-edge" if include_voice else "shobdo-sense-rambler-edge",
        "package_version": __version__, "release_tag": release_tag, "license": "Apache-2.0",
        "runtime": "onnxruntime-android >= 1.19 (CPUExecutionProvider / NNAPI)",
        "total_bytes": total_bytes, "total_mb": round(total_bytes / 1e6, 2),
        "modes": {"ALL_BANGLA": "<bn>", "MIXED_BN_EN": "<mix>", "REGIONAL_DIALECT": "<dialect>", "ASR_REPAIR": "<fix>"},
        "frontend_fingerprint": meta.get("frontend", {}).get("fingerprint"),
        "files": files_entry,
    }
    if include_voice:
        manifest["voice_variants"] = voice_variants
        if voice_fp is not None:
            manifest["voice_frontend_fingerprint"] = voice_fp

    (out_dir / "rambler_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--release-tag", default="v0.1.0")
    p.add_argument("--include-voice", action="store_true", help="Also bundle Shobdo Voice Full (and optional Pruned Lite) ONNX + JSON sidecars with SHA-256 digests")
    args = p.parse_args()
    m = export_bundle(args.models_dir, args.output, args.release_tag, include_voice=args.include_voice)
    print(json.dumps({"output": str(args.output), "package_version": m["package_version"],
                      "total_mb": m["total_mb"], "files": len(m["files"]), "voice_variants": m.get("voice_variants", [])}))


if __name__ == "__main__":
    main()
