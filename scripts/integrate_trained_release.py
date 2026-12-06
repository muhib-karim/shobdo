"""Deterministic Shobdo v1.0.0 release integrator: unpacks trained Colab bundles, verifies <30 MB & SHA-256, updates manifests/reports."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

REPO_ROOT = Path(__file__).resolve().parents[1]
MAX_EDGE_BYTES = 30_000_000


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_extract_tar(tar_path: Path, dst_dir: Path) -> list[Path]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            name = Path(member.name).name
            if not name or name.startswith(".") or ".." in member.name:
                continue
            target = dst_dir / name
            with tf.extractfile(member) as src_f:
                if src_f is not None:
                    target.write_bytes(src_f.read())
            if target.suffix == ".onnx" and target.stat().st_size >= MAX_EDGE_BYTES:
                raise ValueError(f"Trained ONNX {target.name} exceeds 30 MB cap: {target.stat().st_size:,} bytes")
            extracted.append(target)
    return extracted


def integrate_release(telemetry_dir: Path, dist_models_dir: Path, release_tag: str = "v1.0.0") -> dict:
    dist_models_dir.mkdir(parents=True, exist_ok=True)
    # Seed v0.3 models into dist_models_dir if present so bundle has complete fallback coverage
    for f in sorted((REPO_ROOT / "web" / "models").glob("*")):
        if f.is_file() and f.name != "manifest.v2.json":
            dst = dist_models_dir / f.name
            if not dst.exists():
                shutil.copy2(f, dst)

    bundles = {
        "voice_v2": telemetry_dir / "voice_v2_bundle.tar.gz",
        "sense_v2": telemetry_dir / "sense_v2_bundle.tar.gz",
        "ear_v1": telemetry_dir / "ear_v1_bundle.tar.gz",
        "read_v1": telemetry_dir / "read_v1_bundle.tar.gz",
    }
    unpacked: dict[str, list[str]] = {}
    samples_dst = REPO_ROOT / "web" / "assets" / "samples"
    web_models_dst = REPO_ROOT / "web" / "models"
    samples_dst.mkdir(parents=True, exist_ok=True)
    web_models_dst.mkdir(parents=True, exist_ok=True)
    for fam, bpath in bundles.items():
        if bpath.is_file():
            files = _safe_extract_tar(bpath, dist_models_dir)
            unpacked[fam] = [p.name for p in files]
            for p in files:
                if p.suffix == ".wav" and p.name.startswith("voice_v2_"):
                    shutil.copy2(p, samples_dst / p.name)
                elif p.suffix in (".onnx", ".json") and p.stat().st_size < MAX_EDGE_BYTES:
                    shutil.copy2(p, web_models_dst / p.name)

    # Build SHA-256 inventory for all trained v1.0.0 artifacts in dist_models_dir
    base_rel = f"https://github.com/muhib-karim/shobdo/releases/download/{release_tag}"
    base_hf = f"https://huggingface.co/muhib-karim/shobdo/resolve/main"

    def _entry(fname: str) -> dict | None:
        p = dist_models_dir / fname
        if not p.is_file():
            return None
        sz = p.stat().st_size
        if sz >= MAX_EDGE_BYTES:
            raise ValueError(f"Artifact {fname} exceeds 30 MB cap: {sz:,} bytes")
        return {
            "filename": fname,
            "bytes": sz,
            "sha256": _sha256_file(p),
            "url": f"./models/{fname}",
            "hf_url": f"{base_hf}/{fname}",
            "release_url": f"{base_rel}/{fname}",
        }

    mp = REPO_ROOT / "web" / "models" / "manifest.v2.json"
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    manifest["release_tag"] = release_tag
    fams = manifest.setdefault("families", {})

    variant_specs = (
        ("voice", "v2-lite-int8", 2, ("shobdo-voice-v2-lite-int8.onnx", "shobdo-voice-v2-lite-int8.json")),
        ("voice", "v2-pro-int8", 2, ("shobdo-voice-v2-pro-int8.onnx", "shobdo-voice-v2-pro-int8.json")),
        ("sense", "v2-pure-int8", 2, ("shobdo-sense-encoder-int8.onnx", "shobdo-sense-decoder-int8.onnx", "shobdo-sense-tokenizer.json", "shobdo-sense-meta.json")),
        ("ear", "fc22-int8", 1, ("shobdo-ear-fc22-int8.onnx", "shobdo-ear-meta.json")),
        ("read", "v1-int8", 1, ("shobdo-read-det-int8.onnx", "shobdo-read-rec-int8.onnx", "shobdo-read-meta.json")),
    )
    for fam, var, sver, fnames in variant_specs:
        entries = [e for fn in fnames if (e := _entry(fn)) is not None]
        if len(entries) == len(fnames):
            fams.setdefault(fam, {})[var] = {"schema_version": sver, "files": entries}

    mp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Synchronize shobdo/registry.v2.json with verified SHA-256 digests and byte counts
    reg_p = REPO_ROOT / "shobdo" / "registry.v2.json"
    reg = json.loads(reg_p.read_text(encoding="utf-8"))
    reg["release_tag"] = release_tag
    rfams = reg.setdefault("families", {})
    for fam, var, _sver, fnames in variant_specs:
        entries = [e for fn in fnames if (e := _entry(fn)) is not None]
        if len(entries) == len(fnames):
            primary = entries[0]
            reg_key = "default" if (fam == "read" and var == "v1-int8") else var
            rfams.setdefault(fam, {})[reg_key] = {
                "file": primary["filename"],
                "sha256": primary["sha256"],
                "bytes": primary["bytes"],
                "status": f"verified_{release_tag}",
                "mirrors": [primary["release_url"], primary["hf_url"]],
                "files": [
                    {"file": e["filename"], "bytes": e["bytes"], "sha256": e["sha256"], "mirrors": [e["release_url"], e["hf_url"]]}
                    for e in entries
                ],
            }
    reg_p.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Export Rambler v2 unified bundle & SHA256SUMS.txt
    bundle_out = dist_models_dir.parent / "rambler-v2"
    subprocess.check_call([
        sys.executable, str(REPO_ROOT / "scripts" / "export_rambler_bundle.py"),
        "--models-dir", str(dist_models_dir), "--output", str(bundle_out),
        "--release-tag", release_tag, "--include-all",
    ], cwd=str(REPO_ROOT))

    # Regenerate all telemetry reports, SVG charts, 8-axis Shobdo-Bench, docs index, and LaTeX macros
    for cmd in (
        [sys.executable, "-m", "scripts.reporting.cli", "--target", "all"],
        [sys.executable, "scripts/build_report.py"],
        [sys.executable, "-m", "bench.runner", "run", "--axis", "all", "--output", "results/telemetry/bench_v1.json"],
        [sys.executable, "scripts/build_docs_index.py"],
    ):
        subprocess.check_call(cmd, cwd=str(REPO_ROOT))

    return {"unpacked": unpacked, "manifest": str(mp), "bundle": str(bundle_out)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--telemetry-dir", type=Path, default=REPO_ROOT / "results" / "telemetry")
    p.add_argument("--dist-models", type=Path, default=REPO_ROOT / "dist" / "v1.0.0" / "models")
    p.add_argument("--release-tag", default="v1.0.0")
    args = p.parse_args()
    res = integrate_release(args.telemetry_dir, args.dist_models, args.release_tag)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
