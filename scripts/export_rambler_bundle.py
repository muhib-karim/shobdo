"""Package Shobdo 12-modality ONNX artifacts into a SHA-256-verified Android/Edge bundle."""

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
VOICE_V2_LITE_FILES = ("shobdo-voice-v2-lite-int8.onnx", "shobdo-voice-v2-lite-int8.json")
VOICE_V2_PRO_FILES = ("shobdo-voice-v2-pro-int8.onnx", "shobdo-voice-v2-pro-int8.json")
EAR_FILES = ("shobdo-ear-fc22-int8.onnx", "shobdo-ear-meta.json")
EAR_FILES_ALT = ("shobdo-ear-fc22-int8.onnx", "shobdo-ear-fc22-int8.json")
EAR_OPTIONAL_LM_FILES = ("shobdo-ear-lm-v1.json", "shobdo-ear-kn3-lm.json.gz")
READ_FILES = ("shobdo-read-det-int8.onnx", "shobdo-read-rec-int8.onnx", "shobdo-read-meta.json")
PULSE_FILES = ("shobdo-pulse-v1-int8.onnx", "shobdo-pulse-meta.json")
EMBED_FILES = ("shobdo-embed-v1-int8.onnx", "shobdo-embed-meta.json")
GUARD_FILES = ("shobdo-guard-v1-int8.onnx", "shobdo-guard-meta.json")
CLEAR_FILES = ("shobdo-clear-v1-int8.onnx", "shobdo-clear-meta.json")
ECHO_FILES = ("shobdo-echo-v1-int8.onnx", "shobdo-echo-meta.json")
BRIDGE_FILES = (
    "shobdo-bridge-audio-v1-int8.onnx",
    "shobdo-bridge-vision-v1-int8.onnx",
    "shobdo-bridge-text-v1-int8.onnx",
    "shobdo-bridge-meta.json",
)
VIBE_FILES = ("shobdo-vibe-v1-int8.onnx", "shobdo-vibe-meta.json")
RANK_FILES = ("shobdo-rank-v1-int8.onnx", "shobdo-rank-meta.json")
OPTIONAL_V2_FAMILIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("pulse", PULSE_FILES),
    ("embed", EMBED_FILES),
    ("guard", GUARD_FILES),
    ("clear", CLEAR_FILES),
    ("echo", ECHO_FILES),
    ("bridge", BRIDGE_FILES),
    ("vibe", VIBE_FILES),
    ("rank", RANK_FILES),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _record_files(models_dir: Path, out_dir: Path, names: list[str], release_tag: str) -> tuple[list[dict], list[str], int]:
    entries, sha_lines, total_bytes = [], [], 0
    for name in names:
        src, dst = models_dir / name, out_dir / name
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
        digest, size = sha256_file(dst), dst.stat().st_size
        if size >= MAX_EDGE_FILE_BYTES:
            raise ValueError(f"Artifact {name} is {size:,} bytes, exceeding the strict <30,000,000-byte (30 MB) edge cap")
        total_bytes += size
        sha_lines.append(f"{digest}  {name}")
        entries.append({
            "filename": name,
            "bytes": size,
            "sha256": digest,
            "release_url": f"https://github.com/muhib-karim/shobdo/releases/download/{release_tag}/{name}",
        })
    return entries, sha_lines, total_bytes


def export_bundle(
    models_dir: Path,
    out_dir: Path,
    release_tag: str = "v2.0.0",
    include_voice: bool = False,
    include_ear: bool = False,
    include_read: bool = False,
    include_all: bool = False,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    if missing := [n for n in REQUIRED_SENSE_FILES if not (models_dir / n).is_file()]:
        raise FileNotFoundError(f"Missing Shobdo Sense model files in {models_dir}: {missing}")

    if include_all:
        include_voice = True
        include_ear = all((models_dir / n).is_file() for n in EAR_FILES) or all((models_dir / n).is_file() for n in EAR_FILES_ALT)
        include_read = all((models_dir / n).is_file() for n in READ_FILES)

    family_lists: dict[str, list[str]] = {"sense": list(REQUIRED_SENSE_FILES)}
    selected, voice_variants, voice_fp = list(REQUIRED_SENSE_FILES), [], None
    if include_voice:
        if missing_v := [n for n in VOICE_FULL_FILES if not (models_dir / n).is_file()]:
            raise FileNotFoundError(f"Missing Shobdo Voice Full files in {models_dir}: {missing_v}")
        voice_sel = list(VOICE_FULL_FILES)
        voice_variants.append("full")
        voice_fp = json.loads((models_dir / "shobdo-voice-v0.1.json").read_text(encoding="utf-8")).get("frontend_fingerprint")
        lite = [n for n in VOICE_LITE_FILES if (models_dir / n).is_file()]
        if len(lite) == len(VOICE_LITE_FILES):
            voice_sel.extend(VOICE_LITE_FILES)
            voice_variants.append("lite")
        elif lite:
            raise FileNotFoundError(f"Incomplete Shobdo Voice Lite pair in {models_dir}; missing: {[n for n in VOICE_LITE_FILES if n not in lite]}")
        if all((models_dir / n).is_file() for n in VOICE_V2_LITE_FILES):
            voice_sel.extend(VOICE_V2_LITE_FILES)
            voice_variants.append("v2-lite-int8")
        if all((models_dir / n).is_file() for n in VOICE_V2_PRO_FILES):
            voice_sel.extend(VOICE_V2_PRO_FILES)
            voice_variants.append("v2-pro-int8")
        family_lists["voice"] = voice_sel
        selected.extend(voice_sel)

    if include_ear:
        ear_base = EAR_FILES if all((models_dir / n).is_file() for n in EAR_FILES) else EAR_FILES_ALT
        if missing_e := [n for n in ear_base if not (models_dir / n).is_file()]:
            raise FileNotFoundError(f"Missing Shobdo Ear files in {models_dir}: {missing_e}")
        ear_sel = list(ear_base)
        for lm_name in EAR_OPTIONAL_LM_FILES:
            if (models_dir / lm_name).is_file():
                ear_sel.append(lm_name)
        family_lists["ear"] = ear_sel
        selected.extend(ear_sel)

    if include_read:
        if missing_r := [n for n in READ_FILES if not (models_dir / n).is_file()]:
            raise FileNotFoundError(f"Missing Shobdo Read files in {models_dir}: {missing_r}")
        family_lists["read"] = list(READ_FILES)
        selected.extend(READ_FILES)

    if include_all:
        for fam_name, fam_files in OPTIONAL_V2_FAMILIES:
            if all((models_dir / n).is_file() for n in fam_files):
                family_lists[fam_name] = list(fam_files)
                selected.extend(fam_files)

    meta = json.loads((models_dir / "shobdo-sense-meta.json").read_text(encoding="utf-8"))
    files_entry, sha_lines, total_bytes = _record_files(models_dir, out_dir, selected, release_tag)
    by_name = {f["filename"]: f for f in files_entry}

    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    manifest_v1: dict = {
        "schema_version": 1,
        "bundle": "shobdo-full-rambler-edge" if include_voice else "shobdo-sense-rambler-edge",
        "package_version": __version__,
        "release_tag": release_tag,
        "license": "Apache-2.0",
        "runtime": "onnxruntime-android >= 1.20.1 (CPUExecutionProvider / NNAPI)",
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / 1e6, 2),
        "modes": {"ALL_BANGLA": "<bn>", "MIXED_BN_EN": "<mix>", "REGIONAL_DIALECT": "<dialect>", "ASR_REPAIR": "<fix>"},
        "frontend_fingerprint": meta.get("frontend", {}).get("fingerprint"),
        "files": files_entry,
    }
    if include_voice:
        manifest_v1["voice_variants"] = voice_variants
        if voice_fp is not None:
            manifest_v1["voice_frontend_fingerprint"] = voice_fp
    (out_dir / "rambler_manifest.json").write_text(json.dumps(manifest_v1, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    manifest_v2: dict = {
        "schema_version": 2,
        "bundle": "shobdo-v2-modular-edge",
        "package_version": __version__,
        "release_tag": release_tag,
        "license": "Apache-2.0",
        "max_file_bytes": MAX_EDGE_FILE_BYTES,
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / 1e6, 2),
        "families": {
            fam: {
                "total_bytes": sum(by_name[n]["bytes"] for n in names),
                "files": [by_name[n] for n in names],
            }
            for fam, names in family_lists.items()
        },
    }
    (out_dir / "rambler_manifest.v2.json").write_text(json.dumps(manifest_v2, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest_v1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--release-tag", default="v2.0.0")
    p.add_argument("--include-voice", action="store_true", help="Bundle Shobdo Voice Full (and optional Lite)")
    p.add_argument("--include-ear", action="store_true", help="Bundle Shobdo Ear FC22 INT8")
    p.add_argument("--include-read", action="store_true", help="Bundle Shobdo Read DBNet + SVTR INT8")
    p.add_argument("--include-all", action="store_true", help="Bundle Voice + Sense + all available Ear/Read/Pulse/Embed/Guard/Clear/Echo/Bridge/Vibe/Rank artifacts")
    args = p.parse_args()
    m = export_bundle(
        args.models_dir,
        args.output,
        args.release_tag,
        include_voice=args.include_voice,
        include_ear=args.include_ear,
        include_read=args.include_read,
        include_all=args.include_all,
    )
    print(json.dumps({"output": str(args.output), "package_version": m["package_version"], "total_mb": m["total_mb"], "files": len(m["files"])}))


if __name__ == "__main__":
    main()
