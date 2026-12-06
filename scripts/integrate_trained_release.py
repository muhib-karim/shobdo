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


def _refresh_edge_quant_telemetry(telemetry_dir: Path, dist_models_dir: Path, unpacked: dict[str, list[str]]) -> Path:
    def _load(name: str) -> dict:
        p = telemetry_dir / name
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}

    def _mb(fname: str) -> float | None:
        p = dist_models_dir / fname
        return round(p.stat().st_size / 1e6, 2) if p.is_file() else None

    eq = _load("edge_quant.json")
    v2, s2, e1, r1 = _load("voice_v2.json"), _load("sense_v2.json"), _load("ear_v1.json"), _load("read_v1.json")

    gpu = next((d.get("gpu") for d in (v2, s2, e1, r1) if d.get("gpu")), eq.get("gpu_verified_on", "Tesla T4"))
    s2_exp = s2.get("export_pure_int8") or {}
    sense_enc_mb = s2_exp.get("enc_mb")
    sense_dec_mb = s2_exp.get("dec_mb")
    if "sense_v2" in unpacked:
        sense_enc_mb = _mb("shobdo-sense-encoder-int8.onnx") or sense_enc_mb
        sense_dec_mb = _mb("shobdo-sense-decoder-int8.onnx") or sense_dec_mb
    elif sense_enc_mb is None and s2_exp.get("enc_io_mb") is not None and s2_exp.get("enc_step_mb") is not None:
        sense_enc_mb = round(float(s2_exp["enc_io_mb"]) + float(s2_exp["enc_step_mb"]), 2)
    sense_total_mb = (
        round(float(sense_enc_mb) + float(sense_dec_mb), 2)
        if (sense_enc_mb is not None and sense_dec_mb is not None)
        else (s2_exp.get("total_mb") or (s2_exp.get("bundle_gate") or {}).get("total_mb"))
    )

    v2_lite_mb = _mb("shobdo-voice-v2-lite-int8.onnx") or ((v2.get("lite_v2") or {}).get("eval") or {}).get("onnx_safe_int8_mb") or (v2.get("voice_v2_verification") or {}).get("onnx_safe_int8_mb")
    v2_pro_mb = _mb("shobdo-voice-v2-pro-int8.onnx") or ((v2.get("pro_a_sf_plus") or {}).get("eval") or {}).get("onnx_safe_int8_mb")
    ear_mb = _mb("shobdo-ear-fc22-int8.onnx") or (e1.get("onnx_export") or {}).get("size_mb")
    det_mb, rec_mb = _mb("shobdo-read-det-int8.onnx"), _mb("shobdo-read-rec-int8.onnx")
    read_total_mb = round(det_mb + rec_mb, 2) if (det_mb is not None and rec_mb is not None) else (r1.get("onnx_export") or {}).get("total_mb")

    onnx_files = sorted(dist_models_dir.glob("*.onnx"))
    max_shard_bytes = max((p.stat().st_size for p in onnx_files), default=0)

    refreshed = {
        **eq,
        "gpu_verified_on": gpu,
        "all_shards_under_30mb": max_shard_bytes < MAX_EDGE_BYTES,
        "max_shard_bytes": max_shard_bytes,
    }
    for k, val in (
        ("voice_v2_lite_safe_int8_mb", v2_lite_mb),
        ("voice_v2_pro_safe_int8_mb", v2_pro_mb),
        ("sense_v2_enc_mb", sense_enc_mb),
        ("sense_v2_dec_mb", sense_dec_mb),
        ("sense_v2_total_mb", sense_total_mb),
        ("ear_fc22_int8_mb", ear_mb),
        ("ear_cpu_1t_rtf", e1.get("cpu_1t_rtf")),
        ("read_total_int8_mb", read_total_mb),
        ("read_10line_page_ms", r1.get("cpu_1t_page_10lines_total_ms")),
    ):
        if val is not None:
            refreshed[k] = val

    eq_p = telemetry_dir / "edge_quant.json"
    eq_p.parent.mkdir(parents=True, exist_ok=True)
    eq_p.write_text(json.dumps(refreshed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return eq_p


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
    sense_meta_p = dist_models_dir / "shobdo-sense-meta.json"
    sense_fp = None
    if sense_meta_p.is_file():
        sense_fp = (json.loads(sense_meta_p.read_text(encoding="utf-8")).get("frontend") or {}).get("fingerprint")

    for fam, var, sver, fnames in variant_specs:
        entries = [e for fn in fnames if (e := _entry(fn)) is not None]
        if len(entries) == len(fnames):
            var_obj: dict = {"schema_version": sver, "files": entries}
            if fam == "sense" and sense_fp:
                var_obj["frontend_fingerprint"] = sense_fp
            fams.setdefault(fam, {})[var] = var_obj
            if fam == "sense" and var == "v2-pure-int8":
                cur_def_files = (fams["sense"].get("default") or {}).get("files") or []
                cur_digests = {f.get("filename"): (f.get("sha256"), f.get("bytes")) for f in cur_def_files}
                new_digests = {e["filename"]: (e["sha256"], e["bytes"]) for e in entries}
                if "sense_v2" in unpacked or cur_digests != new_digests:
                    fams["sense"]["default"] = var_obj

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
            reg_entry = {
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
            rfams.setdefault(fam, {})[reg_key] = reg_entry
            if fam == "sense" and var == "v2-pure-int8":
                cur_reg_def = rfams["sense"].get("default") or {}
                cur_reg_digests = {f.get("file"): (f.get("sha256"), f.get("bytes")) for f in cur_reg_def.get("files", [])}
                new_reg_digests = {e["filename"]: (e["sha256"], e["bytes"]) for e in entries}
                if "sense_v2" in unpacked or cur_reg_digests != new_reg_digests:
                    rfams["sense"]["default"] = reg_entry
    reg_p.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Export Rambler v2 unified bundle & SHA256SUMS.txt
    bundle_out = dist_models_dir.parent / "rambler-v2"
    subprocess.check_call([
        sys.executable, str(REPO_ROOT / "scripts" / "export_rambler_bundle.py"),
        "--models-dir", str(dist_models_dir), "--output", str(bundle_out),
        "--release-tag", release_tag, "--include-all",
    ], cwd=str(REPO_ROOT))

    # Refresh edge_quant.json from latest integrated model sizes BEFORE bench & reporting
    eq_path = _refresh_edge_quant_telemetry(telemetry_dir, dist_models_dir, unpacked)

    # Regenerate 8-axis Shobdo-Bench, modular telemetry/paper/charts, README/technical report, AutoResearch ledger & docs index in deterministic order
    for cmd in (
        [sys.executable, "-m", "bench.runner", "run", "--axis", "all", "--output", "results/telemetry/bench_v1.json"],
        [sys.executable, "-m", "scripts.reporting.cli", "--target", "all"],
        [sys.executable, "scripts/build_report.py"],
        [sys.executable, "scripts/autoresearch_ledger.py"],
        [sys.executable, "scripts/build_docs_index.py"],
    ):
        subprocess.check_call(cmd, cwd=str(REPO_ROOT))

    return {"unpacked": unpacked, "manifest": str(mp), "bundle": str(bundle_out), "edge_quant": str(eq_path)}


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
