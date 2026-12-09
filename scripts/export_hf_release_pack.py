#!/usr/bin/env python3
"""Pure-Python Hugging Face Model Hub Release Packager for Shobdo.

Zero third-party runtime dependencies (Python stdlib only; never imports
``onnx``, ``huggingface_hub``, or ``PyYAML``).

Responsibilities:
1. Verify every shipped v1.0.0 artifact in ``web/models/manifest.v2.json``
   (7 ONNX shards + 6 required JSON sidecars + optional ``shobdo-ear-lm-v1.json``,
   plus any present optional legacy v0.3.0 entries) against exact byte counts,
   SHA-256 digests, ``shobdo/registry.v2.json`` parity, the strict
   ``< 30,000,000`` byte edge cap, and ``0 ConvInteger`` / ``0 MatMulNBits`` /
   ``0 SGM`` ONNX graph invariants parsed in pure Python.
2. Deterministically synthesize a Hugging Face Hub-ready ``README.md``
   (also synced to ``docs/HF_MODEL_HUB_CARD.md``) with valid YAML frontmatter
   (``license: apache-2.0``, ``language``, ``library_name``, ``pipeline_tag``,
   ``tags``, clean-room SPDX ``datasets`` from ``data/provenance_registry.json``,
   and structured ``model-index`` populated 100% from committed JSON telemetry
   in ``results/telemetry/``).
3. Export a complete upload-ready Hugging Face repository directory
   (``README.md``, ``config.json``, ``manifest.v2.json``, ``SHA256SUMS.txt``,
   and hardlinked/copied verified weights & sidecars).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Any, Iterator, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
MAX_EDGE_FILE_BYTES = 30_000_000
MAX_EAR_LM_BYTES = 300_000

HF_REPO_ID = "muhib-karim/shobdo"
GITHUB_REPO_URL = "https://github.com/muhib-karim/shobdo"
STUDIO_URL = "https://muhib-karim.github.io/shobdo/"

# Canonical ordering of the 7 shipped v1.0.0 ONNX shards & 6 required sidecars.
CANONICAL_V1_ONNX_ORDER: tuple[str, ...] = (
    "shobdo-voice-v2-lite-int8.onnx",
    "shobdo-voice-v2-pro-int8.onnx",
    "shobdo-sense-encoder-int8.onnx",
    "shobdo-sense-decoder-int8.onnx",
    "shobdo-ear-fc22-int8.onnx",
    "shobdo-read-det-int8.onnx",
    "shobdo-read-rec-int8.onnx",
)

CANONICAL_V1_SIDECAR_ORDER: tuple[str, ...] = (
    "shobdo-voice-v2-lite-int8.json",
    "shobdo-voice-v2-pro-int8.json",
    "shobdo-sense-tokenizer.json",
    "shobdo-sense-meta.json",
    "shobdo-ear-meta.json",
    "shobdo-read-meta.json",
)

OPTIONAL_EAR_LM_FILE = "shobdo-ear-lm-v1.json"

BASE_MODEL_IDS: tuple[str, ...] = (
    "n4ze3m/tiny-voca",
    "google/flan-t5-small",
)

HF_TAGS: tuple[str, ...] = (
    "bangla",
    "bengali",
    "onnx",
    "int8",
    "edge-ai",
    "wasm",
    "tts",
    "asr",
    "ocr",
    "clean-room",
    "text-to-speech",
    "automatic-speech-recognition",
    "text2text-generation",
    "onnxruntime",
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


# ---------------------------------------------------------------------------
# Strict JSON & Hashing Helpers
# ---------------------------------------------------------------------------


def _reject_non_finite_json(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not permitted: {token!r}")


def strict_json_load(path: Path) -> Any:
    """Load JSON strictly rejecting NaN, Infinity, and -Infinity."""
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_non_finite_json)


def strict_json_dumps(obj: Any, *, indent: int | None = 2) -> str:
    """Serialize strict RFC-8259 JSON forbidding NaN/Infinity."""
    return json.dumps(obj, ensure_ascii=False, indent=indent, allow_nan=False)


def sha256_file(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of a file in 1 MiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_package_version(repo_root: Path) -> tuple[str, str]:
    """Read __version__ and __model_schema_version__ from shobdo/_version.py."""
    version_path = repo_root / "shobdo" / "_version.py"
    src = version_path.read_text(encoding="utf-8")
    ns: dict[str, Any] = {}
    exec(compile(src, str(version_path), "exec"), {"__builtins__": {}}, ns)
    version = str(ns.get("__version__", "")).strip()
    schema = str(ns.get("__model_schema_version__", "")).strip()
    if not version:
        raise ValueError(f"Missing __version__ in {version_path}")
    if not schema:
        raise ValueError(f"Missing __model_schema_version__ in {version_path}")
    return version, schema


# ---------------------------------------------------------------------------
# Pure-Python ONNX Protobuf Wire Inspector (zero external deps)
# ---------------------------------------------------------------------------


def _read_varint(buf: memoryview, pos: int, end: int) -> tuple[int, int]:
    if pos >= end:
        raise ValueError("Truncated protobuf varint")
    b = buf[pos]
    if b < 0x80:
        return b, pos + 1
    result = b & 0x7F
    pos += 1
    shift = 7
    while pos < end:
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return result, pos
        shift += 7
        if shift > 70:
            raise ValueError("Malformed protobuf varint (>70 bits)")
    raise ValueError("Truncated protobuf varint")


def _iter_protobuf_fields(buf: memoryview, start: int, end: int) -> Iterator[tuple[int, int, Any]]:
    pos = start
    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        field_no = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 0:
            val, pos = _read_varint(buf, pos, end)
            yield field_no, wire_type, val
        elif wire_type == 1:
            if pos + 8 > end:
                raise ValueError("Truncated protobuf fixed64")
            yield field_no, wire_type, (pos, pos + 8)
            pos += 8
        elif wire_type == 2:
            length, pos = _read_varint(buf, pos, end)
            if pos + length > end:
                raise ValueError("Truncated protobuf length-delimited field")
            yield field_no, wire_type, (pos, pos + length)
            pos += length
        elif wire_type == 5:
            if pos + 4 > end:
                raise ValueError("Truncated protobuf fixed32")
            yield field_no, wire_type, (pos, pos + 4)
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type: {wire_type}")


def _scan_onnx_graph_proto(
    buf: memoryview,
    start: int,
    end: int,
    op_types: list[str],
    node_names: list[str],
) -> None:
    """Recursively collect NodeProto op_type and name from a GraphProto slice."""
    for gfn, gwt, gval in _iter_protobuf_fields(buf, start, end):
        if gfn != 1 or gwt != 2:
            continue
        ns, ne = gval
        op_type = ""
        node_name = ""
        for nfn, nwt, nval in _iter_protobuf_fields(buf, ns, ne):
            if nfn == 3 and nwt == 2:
                node_name = bytes(buf[nval[0] : nval[1]]).decode("utf-8", "replace")
            elif nfn == 4 and nwt == 2:
                op_type = bytes(buf[nval[0] : nval[1]]).decode("utf-8", "replace")
            elif nfn == 5 and nwt == 2:
                # AttributeProto: g=5 (GraphProto), graphs=10 (repeated GraphProto)
                as_, ae = nval
                for afn, awt, aval in _iter_protobuf_fields(buf, as_, ae):
                    if afn in (5, 10) and awt == 2:
                        _scan_onnx_graph_proto(buf, aval[0], aval[1], op_types, node_names)
        op_types.append(op_type)
        node_names.append(node_name)


def inspect_onnx_bytes(raw: bytes) -> dict[str, Any]:
    """Inspect serialized ONNX ModelProto bytes in pure Python stdlib."""
    view = memoryview(raw)
    ir_version = 0
    opsets: dict[str, int] = {}
    op_types: list[str] = []
    node_names: list[str] = []
    graph_found = False

    for fn, wt, val in _iter_protobuf_fields(view, 0, len(view)):
        if fn == 1 and wt == 0:
            ir_version = int(val)
        elif fn == 7 and wt == 2:
            graph_found = True
            _scan_onnx_graph_proto(view, val[0], val[1], op_types, node_names)
        elif fn == 8 and wt == 2:
            domain = ""
            version = 0
            for ofn, owt, oval in _iter_protobuf_fields(view, val[0], val[1]):
                if ofn == 1 and owt == 2:
                    domain = bytes(view[oval[0] : oval[1]]).decode("utf-8", "replace")
                elif ofn == 2 and owt == 0:
                    version = int(oval)
            opsets[domain] = version

    conv_int = sum(1 for op in op_types if op == "ConvInteger")
    nbits = sum(1 for op in op_types if op == "MatMulNBits")
    dql = sum(1 for op in op_types if op == "DynamicQuantizeLinear")
    mmi = sum(1 for op in op_types if op == "MatMulInteger")
    sgm = sum(1 for nm in node_names if "sgm" in nm.lower())

    return {
        "graph_found": graph_found,
        "ir_version": ir_version,
        "opsets": opsets,
        "op_count": len(op_types),
        "unique_op_types": len(set(op_types)),
        "dynamic_quantize_linear_count": dql,
        "matmul_integer_count": mmi,
        "quant_op_count": dql + mmi,
        "conv_integer_count": conv_int,
        "matmul_nbits_count": nbits,
        "sgm_node_count": sgm,
        "zero_conv_integer": conv_int == 0,
        "zero_matmul_nbits": nbits == 0,
        "zero_sgm_nodes": sgm == 0,
    }


def inspect_onnx_file(path: Path) -> dict[str, Any]:
    """Read an ONNX shard and return size, SHA-256, and pure-Python op inspection."""
    raw = path.read_bytes()
    info = inspect_onnx_bytes(raw)
    info["filename"] = path.name
    info["bytes"] = len(raw)
    info["mb"] = round(len(raw) / 1_000_000.0, 2)
    info["sha256"] = sha256_bytes(raw)
    return info


# ---------------------------------------------------------------------------
# Manifest, Registry, Telemetry & Provenance Loading
# ---------------------------------------------------------------------------


def _index_manifest_entries(manifest: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Split manifest.v2.json file records into v1.0.0 HF-shipped vs legacy v0.3.0."""
    v1_entries: dict[str, dict[str, Any]] = {}
    legacy_entries: dict[str, dict[str, Any]] = {}

    families = manifest.get("families")
    if not isinstance(families, dict) or not families:
        raise ValueError("manifest.v2.json missing non-empty 'families' object")

    for family, variants in families.items():
        if not isinstance(variants, dict):
            raise ValueError(f"manifest.v2.json family {family!r} is not an object")
        for variant, vobj in variants.items():
            if not isinstance(vobj, dict):
                raise ValueError(f"manifest.v2.json variant {family}:{variant} is not an object")
            files = vobj.get("files")
            if not isinstance(files, list) or not files:
                raise ValueError(f"manifest.v2.json variant {family}:{variant} missing files")
            for fobj in files:
                fname = str(fobj["filename"])
                expected_bytes = int(fobj["bytes"])
                expected_sha = str(fobj["sha256"]).strip().lower()
                if not _SHA256_RE.match(expected_sha):
                    raise ValueError(f"Invalid SHA-256 in manifest.v2.json for {fname}: {expected_sha!r}")

                is_v1 = bool(fobj.get("hf_url")) or (
                    fname in CANONICAL_V1_ONNX_ORDER or fname in CANONICAL_V1_SIDECAR_ORDER
                )
                target_map = v1_entries if is_v1 else legacy_entries
                if fname in target_map:
                    prev = target_map[fname]
                    if prev["expected_bytes"] != expected_bytes or prev["expected_sha256"] != expected_sha:
                        raise ValueError(f"Inconsistent duplicate manifest entry for {fname}")
                    if variant not in prev["variants"]:
                        prev["variants"].append(variant)
                    continue

                target_map[fname] = {
                    "filename": fname,
                    "kind": "onnx" if fname.endswith(".onnx") else "sidecar",
                    "family": family,
                    "variants": [variant],
                    "expected_bytes": expected_bytes,
                    "expected_sha256": expected_sha,
                    "hf_url": fobj.get("hf_url"),
                    "release_url": fobj.get("release_url"),
                }

    return v1_entries, legacy_entries


def _index_registry_entries(registry: dict[str, Any]) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    families = registry.get("families")
    if not isinstance(families, dict) or not families:
        raise ValueError("registry.v2.json missing non-empty 'families' object")

    for family, variants in families.items():
        if not isinstance(variants, dict):
            continue
        for variant, vobj in variants.items():
            if not isinstance(vobj, dict):
                continue
            for fobj in vobj.get("files", []):
                fname = str(fobj["file"])
                expected_bytes = int(fobj["bytes"])
                expected_sha = str(fobj["sha256"]).strip().lower()
                if fname in indexed:
                    if indexed[fname]["bytes"] != expected_bytes or indexed[fname]["sha256"] != expected_sha:
                        raise ValueError(f"Inconsistent duplicate registry entry for {fname}")
                    continue
                indexed[fname] = {
                    "filename": fname,
                    "family": family,
                    "variant": variant,
                    "bytes": expected_bytes,
                    "sha256": expected_sha,
                    "mirrors": list(fobj.get("mirrors", [])),
                }
    return indexed


def load_release_inputs(repo_root: Path, models_dir: Path | None = None) -> dict[str, Any]:
    """Load manifest, registry, package version, provenance, and all committed telemetry."""
    resolved_models_dir = (models_dir if models_dir is not None else (repo_root / "web" / "models")).resolve()
    manifest_path = resolved_models_dir / "manifest.v2.json"
    registry_path = repo_root / "shobdo" / "registry.v2.json"
    provenance_path = repo_root / "data" / "provenance_registry.json"
    telemetry_dir = repo_root / "results" / "telemetry"

    version, model_schema_version = load_package_version(repo_root)
    manifest = strict_json_load(manifest_path)
    registry = strict_json_load(registry_path)
    provenance = strict_json_load(provenance_path)

    required_telemetry = (
        "voice_v2.json",
        "sense_v2.json",
        "ear_v1.json",
        "read_v1.json",
        "statistical_audit_v1.json",
        "redteam_audit_v1.json",
    )
    telemetry: dict[str, Any] = {}
    for fname in required_telemetry:
        tpath = telemetry_dir / fname
        if not tpath.is_file():
            raise FileNotFoundError(f"Missing required telemetry file: {tpath}")
        telemetry[fname[:-5]] = strict_json_load(tpath)

    for opt_fname in ("voice_v2_reeval.json", "ear_lm_rescore_v1.json", "interp_deep_v1.json"):
        tpath = telemetry_dir / opt_fname
        if tpath.is_file():
            telemetry[opt_fname[:-5]] = strict_json_load(tpath)

    return {
        "repo_root": repo_root,
        "models_dir": resolved_models_dir,
        "manifest_path": manifest_path,
        "registry_path": registry_path,
        "provenance_path": provenance_path,
        "package_version": version,
        "model_schema_version": model_schema_version,
        "manifest": manifest,
        "registry": registry,
        "provenance": provenance,
        "telemetry": telemetry,
    }


def _ordered_entries(entries_map: dict[str, dict[str, Any]], canonical_order: Sequence[str]) -> list[dict[str, Any]]:
    ordered: list[dict[str, Any]] = []
    seen: set[str] = set()
    for fname in canonical_order:
        if fname in entries_map:
            ordered.append(entries_map[fname])
            seen.add(fname)
    for fname in sorted(entries_map):
        if fname not in seen:
            ordered.append(entries_map[fname])
    return ordered


def verify_release_artifacts(inputs: dict[str, Any]) -> dict[str, Any]:
    """Verify every manifest artifact (7 ONNX + 6 sidecars + optional Ear LM + present legacy).

    Fails closed by raising ``ValueError`` / ``FileNotFoundError`` if any required
    v1.0.0 artifact or any present optional artifact violates SHA-256, byte size,
    ``< 30,000,000`` bytes, ``0 ConvInteger``, ``0 MatMulNBits``, ``0 SGM``,
    or ``manifest.v2.json`` <-> ``registry.v2.json`` parity.
    """
    manifest = inputs["manifest"]
    registry = inputs["registry"]
    models_dir: Path = inputs["models_dir"]
    telemetry = inputs["telemetry"]

    max_file_bytes = int(manifest.get("max_file_bytes", MAX_EDGE_FILE_BYTES))
    if max_file_bytes != MAX_EDGE_FILE_BYTES:
        raise ValueError(f"manifest.v2.json max_file_bytes={max_file_bytes} != {MAX_EDGE_FILE_BYTES}")
    if int(registry.get("max_file_bytes", 0)) != MAX_EDGE_FILE_BYTES:
        raise ValueError(f"registry.v2.json max_file_bytes != {MAX_EDGE_FILE_BYTES}")
    if int(manifest.get("schema_version", 0)) != 2:
        raise ValueError(f"manifest.v2.json schema_version={manifest.get('schema_version')!r} != 2")
    if str(manifest.get("license", "")) != "Apache-2.0":
        raise ValueError(f"manifest.v2.json license={manifest.get('license')!r} != 'Apache-2.0'")
    if str(manifest.get("release_tag", "")) != str(registry.get("release_tag", "")):
        raise ValueError(
            f"release_tag mismatch: manifest={manifest.get('release_tag')!r} registry={registry.get('release_tag')!r}"
        )

    v1_map, legacy_map = _index_manifest_entries(manifest)
    reg_map = _index_registry_entries(registry)

    v1_onnx_specs = _ordered_entries(
        {k: v for k, v in v1_map.items() if v["kind"] == "onnx"},
        CANONICAL_V1_ONNX_ORDER,
    )
    v1_sidecar_specs = _ordered_entries(
        {k: v for k, v in v1_map.items() if v["kind"] != "onnx"},
        CANONICAL_V1_SIDECAR_ORDER,
    )

    if len(v1_onnx_specs) != 7:
        raise ValueError(f"Expected 7 shipped v1.0.0 ONNX shards in manifest.v2.json, found {len(v1_onnx_specs)}")
    if len(v1_sidecar_specs) != 6:
        raise ValueError(f"Expected 6 required v1.0.0 sidecars in manifest.v2.json, found {len(v1_sidecar_specs)}")

    errors: list[str] = []

    def _verify_one(spec: dict[str, Any], *, required: bool) -> dict[str, Any] | None:
        fname = spec["filename"]
        fpath = models_dir / fname

        # Parity with shobdo/registry.v2.json
        reg_entry = reg_map.get(fname)
        if reg_entry is None:
            errors.append(f"{fname}: missing from shobdo/registry.v2.json")
        else:
            if reg_entry["bytes"] != spec["expected_bytes"]:
                errors.append(
                    f"{fname}: manifest bytes ({spec['expected_bytes']}) != registry bytes ({reg_entry['bytes']})"
                )
            if reg_entry["sha256"] != spec["expected_sha256"]:
                errors.append(f"{fname}: manifest sha256 != registry sha256")

        if not fpath.is_file():
            if required:
                errors.append(f"{fname}: missing file at {fpath}")
            return None

        actual_bytes = int(fpath.stat().st_size)
        if actual_bytes <= 0 or actual_bytes >= MAX_EDGE_FILE_BYTES:
            errors.append(f"{fname}: size {actual_bytes} violates strict 0 < bytes < {MAX_EDGE_FILE_BYTES}")
        if actual_bytes != spec["expected_bytes"]:
            errors.append(f"{fname}: disk bytes ({actual_bytes}) != manifest bytes ({spec['expected_bytes']})")

        rec: dict[str, Any] = {
            "filename": fname,
            "kind": spec["kind"],
            "family": spec["family"],
            "variants": list(spec["variants"]),
            "bytes": actual_bytes,
            "mb": round(actual_bytes / 1_000_000.0, 2),
            "under_30mb": 0 < actual_bytes < MAX_EDGE_FILE_BYTES,
            "expected_sha256": spec["expected_sha256"],
            "hf_url": spec.get("hf_url"),
            "release_url": spec.get("release_url"),
        }

        if spec["kind"] == "onnx":
            info = inspect_onnx_file(fpath)
            actual_sha = info["sha256"]
            rec["sha256"] = actual_sha
            if actual_sha != spec["expected_sha256"]:
                errors.append(f"{fname}: SHA-256 mismatch (actual={actual_sha}, expected={spec['expected_sha256']})")
            if not info["graph_found"] or info["op_count"] <= 0:
                errors.append(f"{fname}: invalid ONNX protobuf graph (graph_found={info['graph_found']}, ops={info['op_count']})")
            if info["conv_integer_count"] != 0:
                errors.append(f"{fname}: forbidden ConvInteger ops detected ({info['conv_integer_count']})")
            if info["matmul_nbits_count"] != 0:
                errors.append(f"{fname}: forbidden MatMulNBits ops detected ({info['matmul_nbits_count']})")
            if info["sgm_node_count"] != 0:
                errors.append(f"{fname}: training-only SGM nodes detected ({info['sgm_node_count']})")
            rec.update({
                "ir_version": info["ir_version"],
                "opsets": info["opsets"],
                "op_count": info["op_count"],
                "unique_op_types": info["unique_op_types"],
                "dynamic_quantize_linear_count": info["dynamic_quantize_linear_count"],
                "matmul_integer_count": info["matmul_integer_count"],
                "quant_op_count": info["quant_op_count"],
                "conv_integer_count": info["conv_integer_count"],
                "matmul_nbits_count": info["matmul_nbits_count"],
                "sgm_node_count": info["sgm_node_count"],
            })
        else:
            actual_sha = sha256_file(fpath)
            rec["sha256"] = actual_sha
            if actual_sha != spec["expected_sha256"]:
                errors.append(f"{fname}: SHA-256 mismatch (actual={actual_sha}, expected={spec['expected_sha256']})")
            try:
                strict_json_load(fpath)
                rec["json_valid"] = True
            except Exception as exc:
                rec["json_valid"] = False
                errors.append(f"{fname}: invalid strict JSON ({exc})")

        return rec

    onnx_records: list[dict[str, Any]] = []
    for spec in v1_onnx_specs:
        rec = _verify_one(spec, required=True)
        if rec is not None:
            onnx_records.append(rec)

    sidecar_records: list[dict[str, Any]] = []
    for spec in v1_sidecar_specs:
        rec = _verify_one(spec, required=True)
        if rec is not None:
            sidecar_records.append(rec)

    # Optional clean-room Ear N-best LM sidecar (shobdo-ear-lm-v1.json)
    optional_lm_record: dict[str, Any] | None = None
    lm_path = models_dir / OPTIONAL_EAR_LM_FILE
    if lm_path.is_file():
        lm_bytes = int(lm_path.stat().st_size)
        lm_sha = sha256_file(lm_path)
        if lm_bytes <= 0 or lm_bytes >= MAX_EDGE_FILE_BYTES:
            errors.append(f"{OPTIONAL_EAR_LM_FILE}: size {lm_bytes} exceeds cap")
        if lm_bytes >= MAX_EAR_LM_BYTES:
            errors.append(f"{OPTIONAL_EAR_LM_FILE}: size {lm_bytes} exceeds 300 KB clean-room LM budget")
        try:
            lm_doc = strict_json_load(lm_path)
            if not isinstance(lm_doc, dict):
                errors.append(f"{OPTIONAL_EAR_LM_FILE}: expected JSON object")
        except Exception as exc:
            errors.append(f"{OPTIONAL_EAR_LM_FILE}: invalid strict JSON ({exc})")

        lm_tel = telemetry.get("ear_lm_rescore_v1", {}).get("lm_artifact", {})
        if lm_tel:
            tel_bytes = int(lm_tel.get("bytes", lm_bytes))
            if lm_bytes != tel_bytes:
                errors.append(
                    f"{OPTIONAL_EAR_LM_FILE}: disk bytes ({lm_bytes}) != ear_lm_rescore_v1.json ({tel_bytes})"
                )
            if int(lm_tel.get("leakage_violations", 0)) != 0:
                errors.append(f"{OPTIONAL_EAR_LM_FILE}: non-zero leakage violations in telemetry")

        optional_lm_record = {
            "filename": OPTIONAL_EAR_LM_FILE,
            "kind": "optional_sidecar",
            "family": "ear",
            "variants": ["fc22-int8-lm"],
            "bytes": lm_bytes,
            "kb": round(lm_bytes / 1024.0, 2),
            "mb": round(lm_bytes / 1_000_000.0, 2),
            "under_30mb": lm_bytes < MAX_EDGE_FILE_BYTES,
            "under_300kb": lm_bytes < MAX_EAR_LM_BYTES,
            "sha256": lm_sha,
            "json_valid": True,
        }

    # Verify any optional legacy v0.3.0 entries present on disk
    legacy_present: list[dict[str, Any]] = []
    legacy_absent: list[str] = []
    for fname in sorted(legacy_map):
        rec = _verify_one(legacy_map[fname], required=False)
        if rec is None:
            legacy_absent.append(fname)
        else:
            legacy_present.append(rec)

    if errors:
        raise ValueError("Artifact verification failed:\n  - " + "\n  - ".join(errors))

    total_onnx_bytes = sum(r["bytes"] for r in onnx_records)
    max_shard_bytes = max(r["bytes"] for r in onnx_records)
    total_sidecar_bytes = sum(r["bytes"] for r in sidecar_records)
    total_graph_ops = sum(r["op_count"] for r in onnx_records)
    total_quant_ops = sum(r["quant_op_count"] for r in onnx_records)
    total_dql_ops = sum(r["dynamic_quantize_linear_count"] for r in onnx_records)
    total_mmi_ops = sum(r["matmul_integer_count"] for r in onnx_records)
    total_conv_int = sum(r["conv_integer_count"] for r in onnx_records)
    total_matmul_nbits = sum(r["matmul_nbits_count"] for r in onnx_records)
    total_sgm_nodes = sum(r["sgm_node_count"] for r in onnx_records)

    return {
        "ok": True,
        "release_tag": str(manifest["release_tag"]),
        "schema_version": int(manifest["schema_version"]),
        "license": str(manifest["license"]),
        "max_file_bytes": max_file_bytes,
        "onnx_shards": onnx_records,
        "sidecars": sidecar_records,
        "optional_ear_lm": optional_lm_record,
        "legacy_present": legacy_present,
        "legacy_absent": legacy_absent,
        "summary": {
            "onnx_shards_count": len(onnx_records),
            "required_sidecars_count": len(sidecar_records),
            "optional_ear_lm_present": optional_lm_record is not None,
            "legacy_present_count": len(legacy_present),
            "total_onnx_bytes": total_onnx_bytes,
            "total_onnx_mb": round(total_onnx_bytes / 1_000_000.0, 2),
            "max_shard_bytes": max_shard_bytes,
            "max_shard_mb": round(max_shard_bytes / 1_000_000.0, 2),
            "total_sidecar_bytes": total_sidecar_bytes,
            "total_sidecar_kb": round(total_sidecar_bytes / 1024.0, 2),
            "total_graph_ops": total_graph_ops,
            "total_quant_ops": total_quant_ops,
            "total_dynamic_quantize_linear": total_dql_ops,
            "total_matmul_integer": total_mmi_ops,
            "total_conv_integer": total_conv_int,
            "total_matmul_nbits": total_matmul_nbits,
            "total_sgm_nodes": total_sgm_nodes,
            "all_under_30mb": all(r["under_30mb"] for r in onnx_records),
            "zero_conv_integer": total_conv_int == 0,
            "zero_matmul_nbits": total_matmul_nbits == 0,
            "zero_sgm_nodes": total_sgm_nodes == 0,
        },
    }


# ---------------------------------------------------------------------------
# Pure-Python YAML Serializer for HF Model Card Frontmatter
# ---------------------------------------------------------------------------


def _yaml_scalar(value: Any) -> str:
    """Format a scalar value safely for strict YAML 1.2 without third-party deps."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Cannot serialize non-finite float to YAML: {value!r}")
        return repr(value)
    text = str(value)
    # Quote strings if empty, numeric-like, boolean-like, or containing YAML special syntax
    needs_quote = (
        not text
        or text.strip() != text
        or text.lower() in {"true", "false", "null", "yes", "no", "on", "off", "~"}
        or any(ch in text for ch in (":", "#", "{", "}", "[", "]", ",", "&", "*", "?", "|", ">", "!", "%", "@", "`", "'", '"', "\n", "\r", "\t"))
        or text[0] in {"-", "+", "."}
    )
    if not needs_quote:
        try:
            float(text)
            needs_quote = True
        except ValueError:
            pass
    if needs_quote:
        escaped = text.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return text


def _dump_yaml_lines(obj: Any, indent: int = 0) -> list[str]:
    """Deterministically serialize nested dict/list/scalar structures to YAML."""
    pad = " " * indent
    lines: list[str] = []
    if isinstance(obj, dict):
        for key, val in obj.items():
            k_str = _yaml_scalar(key)
            if isinstance(val, (dict, list)):
                if not val:
                    lines.append(f"{pad}{k_str}: {'{}' if isinstance(val, dict) else '[]'}")
                else:
                    lines.append(f"{pad}{k_str}:")
                    lines.extend(_dump_yaml_lines(val, indent + 2))
            else:
                lines.append(f"{pad}{k_str}: {_yaml_scalar(val)}")
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict):
                item_items = list(item.items())
                if not item_items:
                    lines.append(f"{pad}- {{}}")
                    continue
                first_k, first_v = item_items[0]
                if isinstance(first_v, (dict, list)) and first_v:
                    lines.append(f"{pad}- {_yaml_scalar(first_k)}:")
                    lines.extend(_dump_yaml_lines(first_v, indent + 4))
                else:
                    val_str = "{}" if first_v == {} else ("[]" if first_v == [] else _yaml_scalar(first_v))
                    lines.append(f"{pad}- {_yaml_scalar(first_k)}: {val_str}")
                for rest_k, rest_v in item_items[1:]:
                    if isinstance(rest_v, (dict, list)) and rest_v:
                        lines.append(f"{pad}  {_yaml_scalar(rest_k)}:")
                        lines.extend(_dump_yaml_lines(rest_v, indent + 4))
                    else:
                        val_str = "{}" if rest_v == {} else ("[]" if rest_v == [] else _yaml_scalar(rest_v))
                        lines.append(f"{pad}  {_yaml_scalar(rest_k)}: {val_str}")
            elif isinstance(item, list):
                lines.append(f"{pad}-")
                lines.extend(_dump_yaml_lines(item, indent + 2))
            else:
                lines.append(f"{pad}- {_yaml_scalar(item)}")
    else:
        lines.append(f"{pad}{_yaml_scalar(obj)}")
    return lines


# ---------------------------------------------------------------------------
# Provenance & Live Telemetry Extraction (ZERO Hardcoded Metrics)
# ---------------------------------------------------------------------------


def extract_clean_room_provenance(provenance: dict[str, Any]) -> dict[str, Any]:
    """Extract verified clean-room SPDX datasets, models, fonts, and blocked counts."""
    allowed_spdx = list(provenance.get("allowed_spdx", []))
    allowed_set = set(allowed_spdx)
    blocked_sources = list(provenance.get("blocked_sources", []))
    entries = list(provenance.get("entries", []))

    datasets_all: list[dict[str, Any]] = []
    hf_dataset_ids: list[str] = []
    base_models: list[str] = []
    models_all: list[dict[str, Any]] = []
    fonts_all: list[dict[str, Any]] = []

    for entry in entries:
        kind = str(entry.get("kind", ""))
        spdx = str(entry.get("spdx", ""))
        if kind != "eval_only" and spdx not in allowed_set:
            raise ValueError(f"Provenance entry {entry.get('id')!r} uses disallowed SPDX license {spdx!r}")
        eid = str(entry.get("id", ""))
        url = str(entry.get("canonical_url", ""))
        if kind == "dataset":
            datasets_all.append(entry)
            if "/" in eid and not eid.startswith("zenodo.") and (
                "huggingface.co/datasets/" in url or eid == "zmsali/bangla-dialect-normalization"
            ):
                hf_dataset_ids.append(eid)
        elif kind == "model":
            models_all.append(entry)
            if eid in BASE_MODEL_IDS:
                base_models.append(eid)
        elif kind == "font":
            fonts_all.append(entry)

    return {
        "allowed_spdx": allowed_spdx,
        "blocked_sources_count": len(blocked_sources),
        "hf_dataset_ids": hf_dataset_ids,
        "base_models": base_models,
        "datasets_count": len(datasets_all),
        "models_count": len(models_all),
        "fonts_count": len(fonts_all),
        "entries_total": len(entries),
    }


def extract_live_metrics(telemetry: dict[str, Any]) -> dict[str, Any]:
    """Extract live metrics strictly from results/telemetry/*.json (no literals)."""
    voice = telemetry["voice_v2"]
    voice_reeval = telemetry.get("voice_v2_reeval")
    sense = telemetry["sense_v2"]
    ear = telemetry["ear_v1"]
    read = telemetry["read_v1"]
    stat = telemetry["statistical_audit_v1"]
    redteam = telemetry["redteam_audit_v1"]
    ear_lm = telemetry.get("ear_lm_rescore_v1")

    voice_lite_eval = voice["lite_v2"]["eval"]
    voice_pro_eval = voice["pro_a_sf_plus"]["eval"]

    voice_metrics: dict[str, Any] = {
        "lite_params": int(voice["lite_v2"]["params"]),
        "pro_params": int(voice["pro_a_sf_plus"]["params"]),
        "lite_cpu_1t_rtf_l4": float(voice_lite_eval["cpu_1t_rtf"]),
        "pro_cpu_1t_rtf_l4": float(voice_pro_eval["cpu_1t_rtf"]),
        "lite_matched80_int8_per_pct": float(voice_lite_eval["bangla_asr_safe_int8"]["per_pct"]),
        "pro_matched80_int8_per_pct": float(voice_pro_eval["bangla_asr_safe_int8"]["per_pct"]),
        "lite_delta_per_int8_vs_fp32_pp": float(voice_lite_eval["delta_per_int8_vs_fp32"]),
        "pro_delta_per_int8_vs_fp32_pp": float(voice_pro_eval["delta_per_int8_vs_fp32"]),
        "excluded_dsp_nodes": int(voice["lite_v2"]["safe_int8"]["excluded_dsp_nodes"]),
        "train_accepted_hours": float(voice["annotation_summary"]["train"]["accepted_hours"]),
    }
    if voice_reeval:
        untrunc = voice_reeval["bangla_asr_untruncated"]
        voice_metrics.update({
            "untruncated_n_sentences": int(voice_reeval["n_sentences"]),
            "lite_untruncated_per_pct": float(untrunc["lite_v2_safe_int8"]["overall"]["per_pct"]),
            "lite_untruncated_cer_pct": float(untrunc["lite_v2_safe_int8"]["overall"]["cer_pct"]),
            "pro_untruncated_per_pct": float(untrunc["pro_a_safe_int8"]["overall"]["per_pct"]),
            "pro_untruncated_cer_pct": float(untrunc["pro_a_safe_int8"]["overall"]["cer_pct"]),
            "human_ref_untruncated_per_pct": float(untrunc["human_studio_ref"]["overall"]["per_pct"]),
            "lite_cpu_1t_rtf_t4": float(voice_reeval["cpu_1t_rtf"]["lite_v2_safe_int8"]),
            "pro_cpu_1t_rtf_t4": float(voice_reeval["cpu_1t_rtf"]["pro_a_safe_int8"]),
        })

    sense_bm = sense["benchmarks"]
    sense_new = sense["new_modes_v2_benchmarks"]
    sense_metrics: dict[str, Any] = {
        "params": int(sense["params"]),
        "train_rows": int(sense["dataset"]["totals"]["train"]),
        "leakage_violations": int(sense["leakage_violations"]),
        "cpu_1t_tokens_per_sec": float(sense["onnx_export"]["cpu_1t_tokens_per_sec"]),
        "vashantor_region_acc_pct": float(sense_bm["vashantor_dialect_bn"]["region_acc_pct"]),
        "vashantor_cer_pct": float(sense_bm["vashantor_dialect_bn"]["cer_pct"]),
        "vashantor_bleu": float(sense_bm["vashantor_dialect_bn"]["bleu"]),
        "banglatlit_cer_pct": float(sense_bm["banglatlit_bn"]["cer_pct"]),
        "code_mix_cer_pct": float(sense_bm["code_mix"]["cer_pct"]),
        "asr_fix_cer_pct": float(sense_bm["asr_fix"]["cer_pct"]),
        "punct_cer_pct": float(sense_new["<punct>"]["cer_pct"]),
    }

    ear_stream = ear["benchmarks_streaming_int8"]
    ear_metrics: dict[str, Any] = {
        "revision": str(ear["revision"]),
        "experiment_id": str(ear["experiment_id"]),
        "params": int(ear["params"]),
        "cache_ram_mb": float(ear["cache_ram_mb"]),
        "train_hours": float(ear["train_hours"]),
        "train_utterances": int(ear["train_utterances"]),
        "leakage_violations": int(ear["leakage_violations"]),
        "streaming_parity_max_err": float(ear["streaming_parity_max_err"]),
        "cpu_1t_chunk_320ms_latency_ms": float(ear["cpu_1t_chunk_320ms_latency_ms"]),
        "cpu_1t_rtf": float(ear["cpu_1t_rtf"]),
        "subakko_beam8_cer_pct": float(ear_stream["subakko_bd_test"]["beam8_cer_pct"]),
        "subakko_beam8_wer_pct": float(ear_stream["subakko_bd_test"]["beam8_wer_pct"]),
        "indictts_beam8_cer_pct": float(ear_stream["indictts_in_test"]["beam8_cer_pct"]),
        "indictts_beam8_wer_pct": float(ear_stream["indictts_in_test"]["beam8_wer_pct"]),
        "fleurs_beam8_cer_pct": float(ear_stream["fleurs_bn_test"]["beam8_cer_pct"]),
        "fleurs_beam8_wer_pct": float(ear_stream["fleurs_bn_test"]["beam8_wer_pct"]),
    }
    if ear_lm:
        lm_art = ear_lm["lm_artifact"]
        indictts_opt = ear_lm["splits"]["indictts_in_test"]["optimal_nbest_rescore"]
        ear_metrics["optional_lm"] = {
            "filename": str(lm_art["filename"]),
            "bytes": int(lm_art["bytes"]),
            "kb": float(lm_art["kb"]),
            "unigrams": int(lm_art["unigrams"]),
            "bigrams": int(lm_art["bigrams"]),
            "leakage_violations": int(lm_art["leakage_violations"]),
            "indictts_wer_delta_pp": float(indictts_opt["delta_wer_vs_beam8_pp"]),
            "indictts_rescore_ms_per_utt": float(indictts_opt["rescore_ms_per_utt"]),
        }

    read_int8 = read["benchmarks_int8"]
    read_tess = read["tesseract_ben_baseline"]
    read_metrics: dict[str, Any] = {
        "revision": str(read["revision"]),
        "experiment_id": str(read["experiment_id"]),
        "det_params": int(read["det_params"]),
        "rec_params_with_sgm": int(read["rec_params_with_sgm"]),
        "cpu_1t_det_512_ms": float(read["cpu_1t_det_512_ms"]),
        "cpu_1t_rec_10lines_ms": float(read["cpu_1t_rec_10lines_ms"]),
        "cpu_1t_page_10lines_total_ms": float(read["cpu_1t_page_10lines_total_ms"]),
        "delta_cer_int8_vs_fp32_printed_pp": float(read["delta_cer_int8_vs_fp32_printed"]),
        "ui_cer_pct": float(read_int8["ui_screenshots"]["cer_pct"]),
        "printed_cer_pct": float(read_int8["printed_multifont"]["cer_pct"]),
        "synthetic_cer_pct": float(read_int8["bengali_ocr_synthetic_test"]["cer_pct"]),
        "wild_camera_cer_pct": float(read_int8["wild_camera_printed"]["cer_pct"]),
        "handwritten_cer_pct": float(read_int8["bn_htrd_handwritten"]["cer_pct"]),
        "tesseract_printed_cer_pct": float(read_tess["printed_multifont"]["cer_pct"]),
        "tesseract_wild_camera_cer_pct": float(read_tess["wild_camera_printed"]["cer_pct"]),
        "tesseract_handwritten_cer_pct": float(read_tess["bn_htrd_handwritten"]["cer_pct"]),
    }

    ar = stat["autoresearch_trajectory"]
    quant_boot = stat["paired_bootstrap_analyses"]["quantization_int8_minus_fp32_10matched_tasks"]
    quant_sens = stat["quantization_sensitivity"]
    footprint = stat["cross_modal_edge_pareto"]["combined_platform_footprint"]

    audit_metrics: dict[str, Any] = {
        "autoresearch_total_experiments": int(ar["total_experiments"]),
        "autoresearch_keep": int(ar["status_counts"]["KEEP"]),
        "autoresearch_discard": int(ar["status_counts"]["DISCARD"]),
        "autoresearch_baseline": int(ar["status_counts"]["BASELINE"]),
        "autoresearch_crash": int(ar["status_counts"]["CRASH"]),
        "autoresearch_gpu_hours": float(ar["total_gpu_budget_hours"]),
        "quant_matched_tasks": int(quant_boot["n"]),
        "quant_perm_p_value": float(quant_boot["p_value"]),
        "quant_mean_delta_pp": float(quant_sens["shipped_v1_mean_delta_pp"]),
        "quant_ci_low_pp": float(quant_boot["ci_low"]),
        "quant_ci_high_pp": float(quant_boot["ci_high"]),
        "quant_max_abs_drift_pp": float(quant_sens["shipped_v1_max_abs_drift_pp"]),
        "four_modality_default_lite_mb": float(footprint["four_modality_default_lite_mb"]),
        "four_modality_with_pro_voice_mb": float(footprint["four_modality_with_pro_voice_mb"]),
        "compression_vs_banglat5": float(footprint["compression_ratio_4modality_vs_banglat5_alone"]),
        "redteam_mode": str(redteam["mode"]),
        "redteam_cases_passed": int(redteam["cases_passed"]),
        "redteam_cases_total": int(redteam["cases_total"]),
        "redteam_categories_passed": int(redteam["categories_passed"]),
        "redteam_categories_total": int(redteam["categories_total"]),
        "redteam_pass_rate_pct": float(redteam["pass_rate_pct"]),
        "redteam_advisories_count": int(redteam["advisories_count"]),
    }

    return {
        "voice": voice_metrics,
        "sense": sense_metrics,
        "ear": ear_metrics,
        "read": read_metrics,
        "audit": audit_metrics,
    }


# ---------------------------------------------------------------------------
# Hugging Face Model Card & config.json Generators
# ---------------------------------------------------------------------------


def build_frontmatter_dict(
    *,
    package_version: str,
    provenance_summary: dict[str, Any],
    live_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Construct the structured Hugging Face Hub YAML frontmatter dictionary."""
    vm = live_metrics["voice"]
    sm = live_metrics["sense"]
    em = live_metrics["ear"]
    rm = live_metrics["read"]
    am = live_metrics["audit"]

    voice_eval_metrics: list[dict[str, Any]] = []
    if "pro_untruncated_per_pct" in vm:
        voice_eval_metrics.extend([
            {"name": "Voice v2.0 Pro-A Safe-INT8 BanglaASR PER (%)", "type": "per", "value": vm["pro_untruncated_per_pct"]},
            {"name": "Voice v2.0 Lite Safe-INT8 BanglaASR PER (%)", "type": "per", "value": vm["lite_untruncated_per_pct"]},
            {"name": "Human Studio Reference BanglaASR PER (%)", "type": "per", "value": vm["human_ref_untruncated_per_pct"]},
        ])
    voice_eval_metrics.extend([
        {"name": "Voice v2.0 Pro-A Matched-80 Safe-INT8 PER (%)", "type": "per", "value": vm["pro_matched80_int8_per_pct"]},
        {"name": "Voice v2.0 Lite Matched-80 Safe-INT8 PER (%)", "type": "per", "value": vm["lite_matched80_int8_per_pct"]},
        {"name": "Voice v2.0 Pro-A INT8 minus FP32 PER Drift (pp)", "type": "per_delta_pp", "value": vm["pro_delta_per_int8_vs_fp32_pp"]},
        {"name": "Voice v2.0 Lite CPU 1T Real-Time Factor", "type": "rtf", "value": vm["lite_cpu_1t_rtf_l4"]},
        {"name": "Voice v2.0 Pro-A CPU 1T Real-Time Factor", "type": "rtf", "value": vm["pro_cpu_1t_rtf_l4"]},
    ])

    model_index = [
        {
            "name": f"Shobdo v{package_version}",
            "results": [
                {
                    "task": {
                        "type": "text-to-speech",
                        "name": "Bangla Multi-Locale TTS (Voice v2.0 Safe-INT8)",
                    },
                    "dataset": {
                        "name": "IndicTTS_Bengali + SUBAK.KO Held-Out Test",
                        "type": "SPRINGLab/IndicTTS_Bengali",
                        "split": "test",
                    },
                    "metrics": voice_eval_metrics,
                },
                {
                    "task": {
                        "type": "text2text-generation",
                        "name": "Bangla 10-Mode Transliteration, Dialect & Repair (Sense v2.0 Pure-INT8)",
                    },
                    "dataset": {
                        "name": "Vashantor 5-Region Dialect, BanglaTLit, BnSentMix & BanglaPR",
                        "type": "zmsali/bangla-dialect-normalization",
                        "split": "test",
                    },
                    "metrics": [
                        {"name": "Vashantor 5-Region ID Accuracy (%)", "type": "accuracy", "value": sm["vashantor_region_acc_pct"]},
                        {"name": "Vashantor Dialect Normalization CER (%)", "type": "cer", "value": sm["vashantor_cer_pct"]},
                        {"name": "BanglaTLit Transliteration CER (%)", "type": "cer", "value": sm["banglatlit_cer_pct"]},
                        {"name": "Code-Mix (<mix>) CER (%)", "type": "cer", "value": sm["code_mix_cer_pct"]},
                        {"name": "ASR Error Repair (<fix>) CER (%)", "type": "cer", "value": sm["asr_fix_cer_pct"]},
                        {"name": "Punctuation Restoration (<punct>) CER (%)", "type": "cer", "value": sm["punct_cer_pct"]},
                        {"name": "CPU 1T Decode Throughput (tok/s)", "type": "throughput_tok_s", "value": sm["cpu_1t_tokens_per_sec"]},
                    ],
                },
                {
                    "task": {
                        "type": "automatic-speech-recognition",
                        "name": f"Streaming Bangla ASR (Ear FC22 {em['revision']} {em['experiment_id']})",
                    },
                    "dataset": {
                        "name": "SUBAK.KO (bn-BD), IndicTTS (bn-IN) & FLEURS-bn (320ms Streaming INT8)",
                        "type": "SUST-CSE-Speech/SUBAK.KO",
                        "split": "test",
                    },
                    "metrics": [
                        {"name": "SUBAK.KO (bn-BD) Streaming Beam-8 CER (%)", "type": "cer", "value": em["subakko_beam8_cer_pct"]},
                        {"name": "SUBAK.KO (bn-BD) Streaming Beam-8 WER (%)", "type": "wer", "value": em["subakko_beam8_wer_pct"]},
                        {"name": "IndicTTS (bn-IN) Streaming Beam-8 CER (%)", "type": "cer", "value": em["indictts_beam8_cer_pct"]},
                        {"name": "FLEURS-bn Zero-Shot Streaming Beam-8 CER (%)", "type": "cer", "value": em["fleurs_beam8_cer_pct"]},
                        {"name": "CPU 1T 320ms Chunk Latency (ms)", "type": "latency_ms", "value": em["cpu_1t_chunk_320ms_latency_ms"]},
                        {"name": "CPU 1T Real-Time Factor", "type": "rtf", "value": em["cpu_1t_rtf"]},
                    ],
                },
                {
                    "task": {
                        "type": "image-to-text",
                        "name": f"Bangla Document & Wild-Camera OCR (Read {rm['revision']} {rm['experiment_id']})",
                    },
                    "dataset": {
                        "name": "UI, Multi-Font Printed, Synthetic, Wild Camera & BN-HTRd Handwritten",
                        "type": "Reza2kn/bangla-ocr-double-benchmark",
                        "split": "test",
                    },
                    "metrics": [
                        {"name": "UI Screenshots INT8 CER (%)", "type": "cer", "value": rm["ui_cer_pct"]},
                        {"name": "Printed Multi-Font INT8 CER (%)", "type": "cer", "value": rm["printed_cer_pct"]},
                        {"name": "Synthetic Bangla OCR INT8 CER (%)", "type": "cer", "value": rm["synthetic_cer_pct"]},
                        {"name": "Wild Camera Printed INT8 CER (%)", "type": "cer", "value": rm["wild_camera_cer_pct"]},
                        {"name": "BN-HTRd Real Handwritten INT8 CER (%)", "type": "cer", "value": rm["handwritten_cer_pct"]},
                        {"name": "CPU 1T 10-Line Page Latency (ms)", "type": "latency_ms", "value": rm["cpu_1t_page_10lines_total_ms"]},
                    ],
                },
                {
                    "task": {
                        "type": "other",
                        "name": "Cross-Modal Quantization & Adversarial Red-Team Audit",
                    },
                    "dataset": {
                        "name": "Shobdo v1.0.0 10-Task Matched Quantization & 10-Category Red-Team Suite",
                        "type": "shobdo-bench-v2",
                        "split": "audit",
                    },
                    "metrics": [
                        {"name": "Matched 10-Task INT8 vs FP32 Permutation p-value", "type": "p_value", "value": am["quant_perm_p_value"]},
                        {"name": "Matched 10-Task Mean INT8 minus FP32 Drift (pp)", "type": "delta_pp", "value": am["quant_mean_delta_pp"]},
                        {"name": "Live ONNX Red-Team Pass Rate (%)", "type": "pass_rate_pct", "value": am["redteam_pass_rate_pct"]},
                    ],
                },
            ],
        }
    ]

    return {
        "license": "apache-2.0",
        "language": ["bn", "en"],
        "library_name": "onnx",
        "pipeline_tag": "audio-to-audio",
        "tags": list(HF_TAGS),
        "base_model": list(provenance_summary["base_models"]),
        "datasets": list(provenance_summary["hf_dataset_ids"]),
        "metrics": ["per", "cer", "wer", "accuracy", "chrf", "bleu"],
        "model-index": model_index,
    }


def render_hf_model_card(
    *,
    inputs: dict[str, Any],
    verified: dict[str, Any],
    provenance_summary: dict[str, Any],
    live_metrics: dict[str, Any],
) -> str:
    """Deterministically render the complete Hugging Face Hub README.md / model card."""
    version = inputs["package_version"]
    release_tag = verified["release_tag"]
    summ = verified["summary"]
    vm = live_metrics["voice"]
    sm = live_metrics["sense"]
    em = live_metrics["ear"]
    rm = live_metrics["read"]
    am = live_metrics["audit"]

    by_name = {r["filename"]: r for r in (*verified["onnx_shards"], *verified["sidecars"])}
    voice_lite_mb = by_name["shobdo-voice-v2-lite-int8.onnx"]["mb"]
    voice_pro_mb = by_name["shobdo-voice-v2-pro-int8.onnx"]["mb"]
    sense_enc_mb = by_name["shobdo-sense-encoder-int8.onnx"]["mb"]
    sense_dec_mb = by_name["shobdo-sense-decoder-int8.onnx"]["mb"]
    sense_total_mb = round(
        (by_name["shobdo-sense-encoder-int8.onnx"]["bytes"] + by_name["shobdo-sense-decoder-int8.onnx"]["bytes"])
        / 1_000_000.0,
        2,
    )
    ear_mb = by_name["shobdo-ear-fc22-int8.onnx"]["mb"]
    read_det_mb = by_name["shobdo-read-det-int8.onnx"]["mb"]
    read_rec_mb = by_name["shobdo-read-rec-int8.onnx"]["mb"]
    read_total_mb = round(
        (by_name["shobdo-read-det-int8.onnx"]["bytes"] + by_name["shobdo-read-rec-int8.onnx"]["bytes"]) / 1_000_000.0,
        2,
    )

    frontmatter = build_frontmatter_dict(
        package_version=version,
        provenance_summary=provenance_summary,
        live_metrics=live_metrics,
    )
    yaml_block = "\n".join(["---", *_dump_yaml_lines(frontmatter), "---"])

    if "pro_untruncated_per_pct" in vm:
        voice_headline = (
            f"Pro **`{vm['pro_untruncated_per_pct']:.2f}%`** / Lite **`{vm['lite_untruncated_per_pct']:.2f}%`** PER "
            f"(Human `{vm['human_ref_untruncated_per_pct']:.2f}%`, `N={vm['untruncated_n_sentences']}`); "
            f"matched-80 INT8 drift `+{vm['pro_delta_per_int8_vs_fp32_pp']:.2f}` / `+{vm['lite_delta_per_int8_vs_fp32_pp']:.2f} pp`"
        )
    else:
        voice_headline = (
            f"Pro `{vm['pro_matched80_int8_per_pct']:.2f}%` / Lite `{vm['lite_matched80_int8_per_pct']:.2f}%` PER "
            f"(INT8 drift `+{vm['pro_delta_per_int8_vs_fp32_pp']:.2f}` / `+{vm['lite_delta_per_int8_vs_fp32_pp']:.2f} pp`)"
        )

    opt_lm = verified["optional_ear_lm"]
    lm_note = ""
    if opt_lm is not None and "optional_lm" in em:
        lm_m = em["optional_lm"]
        lm_note = (
            f" + optional `{opt_lm['filename']}` (`{opt_lm['kb']:.2f} KB`, "
            f"`{lm_m['unigrams']:,}` unigrams / `{lm_m['bigrams']:,}` bigrams, "
            f"`{lm_m['indictts_wer_delta_pp']:+.2f} pp` IndicTTS WER at `{lm_m['indictts_rescore_ms_per_utt']:.2f} ms/utt`)"
        )

    # SHA-256 table rows
    sha_rows: list[str] = []
    for rec in verified["onnx_shards"]:
        sha_rows.append(
            f"| `{rec['filename']}` | `{rec['family']}` (`ONNX`) | `{rec['bytes']:,}` | `{rec['mb']:.2f} MB` "
            f"| `{rec['op_count']:,}` (`{rec['conv_integer_count']} / {rec['matmul_nbits_count']} / {rec['sgm_node_count']}`) "
            f"| `{rec['sha256']}` |"
        )
    for rec in verified["sidecars"]:
        sha_rows.append(
            f"| `{rec['filename']}` | `{rec['family']}` (`JSON`) | `{rec['bytes']:,}` | `{rec['bytes'] / 1024.0:.2f} KB` "
            f"| `metadata` | `{rec['sha256']}` |"
        )
    if opt_lm is not None:
        sha_rows.append(
            f"| `{opt_lm['filename']}` | `ear` (`optional LM`) | `{opt_lm['bytes']:,}` | `{opt_lm['kb']:.2f} KB` "
            f"| `bigram LM` | `{opt_lm['sha256']}` |"
        )

    spdx_str = ", ".join(f"`{lic}`" for lic in provenance_summary["allowed_spdx"])
    opset_versions = sorted({int(v) for r in verified["onnx_shards"] for v in r["opsets"].values() if int(v) > 0})
    opset_str = "/".join(str(v) for v in opset_versions) if opset_versions else "17"
    max_cap_mb = verified["max_file_bytes"] / 1_000_000.0

    body_lines = [
        yaml_block,
        "",
        f"# Shobdo `{release_tag}` - Clean-Room Apache-2.0 Bangla Edge-AI ONNX Suite",
        "",
        (
            f"**Shobdo `{release_tag}`** is a unified, 100% clean-room **Apache-2.0** four-modality Bangla + Banglish "
            f"Edge-AI ONNX suite covering **Voice TTS**, **Sense 10-Mode NLP**, **Ear Streaming ASR**, and **Read OCR** "
            f"in **`{summ['onnx_shards_count']}` universal INT8 ONNX shards (`{summ['total_onnx_mb']:.2f} MB` total; "
            f"largest shard `{summ['max_shard_mb']:.2f} MB < {max_cap_mb:.2f} MB`)** plus **`{summ['required_sidecars_count']}` "
            f"required metadata sidecars** (`{summ['total_sidecar_kb']:.2f} KB`){lm_note}."
        ),
        "",
        (
            f"Every shipped shard uses standard ONNX opset {opset_str} with **`{summ['total_conv_integer']}` `ConvInteger`**, "
            f"**`{summ['total_matmul_nbits']}` `MatMulNBits`**, and **`{summ['total_sgm_nodes']}` SGM** training-only "
            f"nodes across **`{summ['total_graph_ops']:,}` total graph ops** (`{summ['total_quant_ops']}` quant ops: "
            f"`{summ['total_dynamic_quantize_linear']}` `DynamicQuantizeLinear` + `{summ['total_matmul_integer']}` "
            f"`MatMulInteger`), enabling identical binary execution on Python CPU, single-thread Browser WebAssembly "
            f"(no `SharedArrayBuffer` / COOP / COEP headers required), Node.js, Android, and iOS."
        ),
        "",
        f"- **Repository & Source:** [{GITHUB_REPO_URL}]({GITHUB_REPO_URL})",
        f"- **Interactive Zero-Backend Browser Studio:** [{STUDIO_URL}]({STUDIO_URL})",
        f"- **Hugging Face Hub Mirror:** [https://huggingface.co/{HF_REPO_ID}](https://huggingface.co/{HF_REPO_ID})",
        f"- **Default 4-Modality Lite Bundle:** **`{am['four_modality_default_lite_mb']:.2f} MB`** (`{am['compression_vs_banglat5']:.2f}x` smaller than `247M` BanglaT5 alone; `{am['four_modality_with_pro_voice_mb']:.2f} MB` with Pro-A Voice)",
        "",
        "---",
        "",
        "## 1. Four-Modality Model Suite (Live Telemetry)",
        "",
        "| Modality | Shipped ONNX Shard(s) | Exact Size | CPU 1T Speed | Verified Held-Out Quality (`results/telemetry/*.json`) |",
        "| :--- | :--- | ---: | :--- | :--- |",
        (
            f"| **Voice v2.0 TTS**<br/>4 voices (`bn-IN` / `bn-BD`), 24 kHz | "
            f"`shobdo-voice-v2-lite-int8.onnx`<br/>`shobdo-voice-v2-pro-int8.onnx` | "
            f"**`{voice_lite_mb:.2f}` / `{voice_pro_mb:.2f} MB`** | "
            f"**`{vm['lite_cpu_1t_rtf_l4']:.1f}x` / `{vm['pro_cpu_1t_rtf_l4']:.1f}x`** RT | "
            f"{voice_headline} |"
        ),
        (
            f"| **Sense v2.0 10-Mode NLP**<br/>`6x4` looped enc + 8L dec | "
            f"`shobdo-sense-encoder-int8.onnx`<br/>`shobdo-sense-decoder-int8.onnx` | "
            f"**`{sense_total_mb:.2f} MB`**<br/>(`{sense_enc_mb:.2f}` + `{sense_dec_mb:.2f}`) | "
            f"**`{sm['cpu_1t_tokens_per_sec']:.1f} tok/s`** | "
            f"5-Region ID **`{sm['vashantor_region_acc_pct']:.2f}%`** (record), `<punct>` **`{sm['punct_cer_pct']:.2f}%`** CER, "
            f"`<fix>` **`{sm['asr_fix_cer_pct']:.2f}%`** CER, BanglaTLit `{sm['banglatlit_cer_pct']:.2f}%`, Vashantor `{sm['vashantor_cer_pct']:.2f}%` CER |"
        ),
        (
            f"| **Ear FC22 `{em['revision']}` Streaming ASR**<br/>`{em['experiment_id']}`, `320 ms` chunks | "
            f"`shobdo-ear-fc22-int8.onnx` | "
            f"**`{ear_mb:.2f} MB`**<br/>(`{em['cache_ram_mb']:.2f} MB` cache RAM) | "
            f"**`{em['cpu_1t_chunk_320ms_latency_ms']:.2f} ms`** / chunk<br/>(**`{em['cpu_1t_rtf']:.4f}`** RTF) | "
            f"Beam-8 CER: SUBAK.KO **`{em['subakko_beam8_cer_pct']:.2f}%`** (WER `{em['subakko_beam8_wer_pct']:.2f}%`), "
            f"IndicTTS **`{em['indictts_beam8_cer_pct']:.2f}%`**, FLEURS-bn **`{em['fleurs_beam8_cer_pct']:.2f}%`**; "
            f"stream parity `{em['streaming_parity_max_err']:.2e}` |"
        ),
        (
            f"| **Read `{rm['revision']}` Bangla OCR**<br/>`{rm['experiment_id']}`, DBNet-Lite + SVTR | "
            f"`shobdo-read-det-int8.onnx`<br/>`shobdo-read-rec-int8.onnx` | "
            f"**`{read_total_mb:.2f} MB`**<br/>(`{read_det_mb:.2f}` + `{read_rec_mb:.2f}`) | "
            f"**`{rm['cpu_1t_page_10lines_total_ms']:.2f} ms`** / 10-line page | "
            f"CER: UI **`{rm['ui_cer_pct']:.2f}%`**, Printed **`{rm['printed_cer_pct']:.2f}%`** (Tess `{rm['tesseract_printed_cer_pct']:.2f}%`), "
            f"Wild Camera **`{rm['wild_camera_cer_pct']:.2f}%`** (Tess `{rm['tesseract_wild_camera_cer_pct']:.2f}%`), "
            f"BN-HTRd **`{rm['handwritten_cer_pct']:.2f}%`** (Tess `{rm['tesseract_handwritten_cer_pct']:.2f}%`) |"
        ),
        "",
        "---",
        "",
        "## 2. Quickstart",
        "",
        "### Python SDK (Single-Thread Edge CPU)",
        "",
        "```python",
        "from pathlib import Path",
        "from shobdo import EarONNX, ReadONNX, SenseONNX, VoiceONNX",
        "",
        'models_dir = Path("web/models")  # or local snapshot of this Hugging Face repo',
        'voice = VoiceONNX(models_dir / "shobdo-voice-v2-pro-int8.onnx", threads=1)',
        'voice.speak_to_wav("ঢাকার আকাশে আজ সুন্দর সাদা মেঘ জমেছে।", "out_bd.wav", voice="bd_female")',
        "",
        "sense = SenseONNX(models_dir, threads=1)",
        'print(sense.run("ami banglay gan gai", mode="<bn>"))',
        'print(sense.run("তোর নাম কিতা?", mode="<dialect>"))',
        "",
        'ear = EarONNX(models_dir / "shobdo-ear-fc22-int8.onnx", threads=1)',
        'print(ear.transcribe(Path("out_bd.wav").read_bytes(), beam_size=8))',
        "",
        "reader = ReadONNX(models_dir, threads=1)",
        'print(reader.read_image("bangla_page.png"))',
        "```",
        "",
        "### JavaScript / TypeScript (`@shobdo/web` & `@shobdo/node`)",
        "",
        "```ts",
        'import { fetchAllowedMirror, parseManifestV2, resolveManifestVariant } from "@shobdo/web";',
        'import { ShobdoLocalClient } from "@shobdo/node";',
        "",
        "// 1. Fail-closed manifest parsing + SHA-256 verified Hugging Face Hub fetch (Browser / Node)",
        f'const manifestResp = await fetch("https://huggingface.co/{HF_REPO_ID}/resolve/main/manifest.v2.json");',
        "const manifest = parseManifestV2(await manifestResp.json());",
        'const voice = resolveManifestVariant(manifest, "voice", "v2-lite-int8");',
        "for (const file of voice.files) {",
        "  const url = voice.mirrorsByFile[file.filename][0];",
        "  await fetchAllowedMirror(url, { expectedSha256: file.sha256 });",
        "}",
        "",
        "// 2. Or talk to the local OpenAI-compatible Shobdo daemon (zero cloud keys)",
        'const client = new ShobdoLocalClient({ baseUrl: "http://127.0.0.1:8080" });',
        'const wavBuf = await client.speakWav("আমি বাংলায় গান গাই।", "bd_female");',
        'const bangla = await client.runSense("ami banglay gan gai", "<bn>");',
        "```",
        "",
        "### Docker & OpenAI-Compatible Local HTTP Server",
        "",
        "```bash",
        "# Launch the local non-root container (loopback 127.0.0.1:8080, read-only /models)",
        "docker compose up --build",
        "# Or start directly with Python:",
        "shobdo serve --models-dir web/models --host 127.0.0.1 --port 8080",
        "",
        "# Health check & OpenAI-compatible TTS (/v1/audio/speech) + ASR (/v1/audio/transcriptions)",
        "curl -s http://127.0.0.1:8080/v1/health",
        "curl -s http://127.0.0.1:8080/v1/audio/speech \\",
        '  -H "Content-Type: application/json" \\',
        '  -d \'{"input":"আমি বাংলায় গান গাই।","voice":"bd_female"}\' \\',
        "  --output speech.wav",
        "curl -s -X POST http://127.0.0.1:8080/v1/audio/transcriptions \\",
        '  -H "Content-Type: application/octet-stream" \\',
        '  -H "X-Shobdo-Language: bn" \\',
        "  --data-binary @speech.wav",
        "```",
        "",
        "---",
        "",
        "## 3. Cryptographic SHA-256 & Universal ONNX Artifact Table",
        "",
        "Verify every downloaded file with `sha256sum -c SHA256SUMS.txt`:",
        "",
        "| Filename | Family (Type) | Exact Bytes | Size | Graph Ops (`ConvInt / NBits / SGM`) | Full SHA-256 Digest |",
        "| :--- | :--- | ---: | ---: | :---: | :--- |",
        *sha_rows,
        "",
        "---",
        "",
        "## 4. Red-Team Audit, Quantization Fidelity & Clean-Room Provenance",
        "",
        (
            f"- **10-Category Adversarial Bangla Red-Team Suite (`results/telemetry/redteam_audit_v1.json`):** "
            f"**`{am['redteam_cases_passed']}/{am['redteam_cases_total']}`** cases passed "
            f"(**`{am['redteam_pass_rate_pct']:.1f}%`** across `{am['redteam_categories_passed']}/{am['redteam_categories_total']}` "
            f"categories, mode `{am['redteam_mode']}`, **`{am['redteam_advisories_count']}` advisories**)."
        ),
        (
            f"- **Matched FP32-vs-INT8 Statistical Audit (`results/telemetry/statistical_audit_v1.json`):** "
            f"Across **`{am['quant_matched_tasks']}` matched tasks**, exact permutation **`p = {am['quant_perm_p_value']:.4f}`**, "
            f"mean INT8 - FP32 delta **`{am['quant_mean_delta_pp']:+.3f} pp`** (95% bootstrap CI "
            f"`[{am['quant_ci_low_pp']:+.3f}, {am['quant_ci_high_pp']:+.3f}] pp`), worst-case drift "
            f"**`{am['quant_max_abs_drift_pp']:.2f} pp <= 0.50 pp`**."
        ),
        (
            f"- **{am['autoresearch_total_experiments']}-Experiment AutoResearch Provenance (`autoresearch/results.tsv`):** "
            f"**`{am['autoresearch_total_experiments']}` fixed-budget experiments** "
            f"(`{am['autoresearch_keep']} KEEP`, `{am['autoresearch_discard']} DISCARD`, "
            f"`{am['autoresearch_baseline']} BASELINE`, `{am['autoresearch_crash']} CRASH`; "
            f"`{am['autoresearch_gpu_hours']:.3f}` GPU-hours), producing the shipped frontiers including "
            f"Ear `{em['revision']}` (`{em['experiment_id']}`) and Read `{rm['revision']}` (`{rm['experiment_id']}`)."
        ),
        (
            f"- **Clean-Room SPDX Provenance (`data/provenance_registry.json`):** "
            f"Strict allowlist ({spdx_str}) covering **`{provenance_summary['datasets_count']}` verified datasets**, "
            f"**`{provenance_summary['models_count']}` verified base/teacher/eval models**, and "
            f"**`{provenance_summary['fonts_count']}` OFL font pack**, with **`{provenance_summary['blocked_sources_count']}` "
            f"blocked non-commercial / copyleft sources** and **`{sm['leakage_violations'] + em['leakage_violations']}` "
            f"data leakage violations**."
        ),
        "",
        "---",
        "",
        "## 5. Citation",
        "",
        "```bibtex",
        "@software{karim2026shobdo,",
        "  author = {Karim, Muhib},",
        "  title = {Shobdo: Compact Open-Source Bangla Speech and Script Intelligence on the Edge},",
        "  year = {2026},",
        "  license = {Apache-2.0},",
        f"  url = {{{GITHUB_REPO_URL}}}",
        "}",
        "```",
        "",
    ]

    rendered = "\n".join(body_lines)
    if "\u2014" in rendered:
        raise ValueError("Generated HF model card contains forbidden Unicode em-dash")
    if "/home/" in rendered or "/Users/" in rendered:
        raise ValueError("Generated HF model card contains forbidden absolute local path")
    return rendered


def build_hf_config(
    *,
    inputs: dict[str, Any],
    verified: dict[str, Any],
    provenance_summary: dict[str, Any],
    live_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Build strict JSON config.json for the Hugging Face Model Hub repository."""
    summ = verified["summary"]
    em = live_metrics["ear"]
    rm = live_metrics["read"]
    sm = live_metrics["sense"]
    vm = live_metrics["voice"]
    am = live_metrics["audit"]

    opset_versions = sorted({int(v) for r in verified["onnx_shards"] for v in r["opsets"].values() if int(v) > 0})

    return {
        "model_type": "shobdo-multimodal-onnx",
        "architectures": [
            "ShobdoVoiceV2SourceFilter",
            "ShobdoSenseV2LoopedSeq2Seq",
            "ShobdoEarFC22StreamingFastConformer",
            "ShobdoReadV21DBNetSVTR",
        ],
        "repo_id": HF_REPO_ID,
        "package_version": inputs["package_version"],
        "release_tag": verified["release_tag"],
        "schema_version": verified["schema_version"],
        "license": verified["license"],
        "languages": ["bn", "en"],
        "library_name": "onnx",
        "pipeline_tag": "audio-to-audio",
        "runtime": {
            "onnx_opset": opset_versions[0] if len(opset_versions) == 1 else opset_versions,
            "recommended_edge_threads": 1,
            "max_file_bytes": verified["max_file_bytes"],
            "all_under_30mb": summ["all_under_30mb"],
            "zero_conv_integer": summ["zero_conv_integer"],
            "zero_matmul_nbits": summ["zero_matmul_nbits"],
            "zero_sgm_nodes": summ["zero_sgm_nodes"],
            "total_graph_ops": summ["total_graph_ops"],
            "total_quant_ops": summ["total_quant_ops"],
        },
        "modalities": {
            "voice": {
                "variants": ["v2-lite-int8", "v2-pro-int8"],
                "sample_rate_hz": 24000,
                "voices": ["in_female", "in_male", "bd_female", "bd_male"],
                "metrics": vm,
            },
            "sense": {
                "variants": ["v2-pure-int8", "default"],
                "modes": ["<bn>", "<mix>", "<dialect>", "<fix>", "<roman>", "<norm>", "<g2p>", "<en>", "<register>", "<punct>"],
                "metrics": sm,
            },
            "ear": {
                "variants": ["fc22-int8"],
                "revision": em["revision"],
                "experiment_id": em["experiment_id"],
                "sample_rate_hz": 16000,
                "chunk_ms": 320,
                "optional_lm": verified["optional_ear_lm"]["filename"] if verified["optional_ear_lm"] else None,
                "metrics": em,
            },
            "read": {
                "variants": ["v1-int8", "default"],
                "revision": rm["revision"],
                "experiment_id": rm["experiment_id"],
                "metrics": rm,
            },
        },
        "audit": am,
        "provenance": {
            "allowed_spdx": provenance_summary["allowed_spdx"],
            "datasets_count": provenance_summary["datasets_count"],
            "models_count": provenance_summary["models_count"],
            "fonts_count": provenance_summary["fonts_count"],
            "blocked_sources_count": provenance_summary["blocked_sources_count"],
            "leakage_violations": int(sm["leakage_violations"] + em["leakage_violations"]),
        },
        "artifacts": {
            "onnx_shards_count": summ["onnx_shards_count"],
            "required_sidecars_count": summ["required_sidecars_count"],
            "optional_ear_lm_present": summ["optional_ear_lm_present"],
            "total_onnx_bytes": summ["total_onnx_bytes"],
            "total_onnx_mb": summ["total_onnx_mb"],
            "max_shard_bytes": summ["max_shard_bytes"],
            "max_shard_mb": summ["max_shard_mb"],
            "manifest_file": "manifest.v2.json",
            "checksums_file": "SHA256SUMS.txt",
            "card_file": "README.md",
        },
    }


# ---------------------------------------------------------------------------
# Export, Write-Card, Check & Dry-Run Operations
# ---------------------------------------------------------------------------


def _link_or_copy(src: Path, dst: Path, *, force_copy: bool = False) -> str:
    """Hardlink src to dst when possible, falling back to shutil.copy2."""
    if src.resolve() == dst.resolve():
        return "in_place"
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if not force_copy:
        try:
            os.link(src, dst)
            return "hardlink"
        except OSError:
            pass
    shutil.copy2(src, dst)
    return "copy"


def export_hf_directory(
    *,
    out_dir: Path,
    inputs: dict[str, Any],
    verified: dict[str, Any],
    card_text: str,
    config_obj: dict[str, Any],
    force_copy: bool = False,
    include_legacy: bool = False,
) -> dict[str, Any]:
    """Write an upload-ready Hugging Face Model Hub directory with SHA256SUMS.txt."""
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir: Path = inputs["models_dir"]

    # 1. Write README.md, config.json, manifest.v2.json
    readme_path = out_dir / "README.md"
    readme_path.write_text(card_text, encoding="utf-8")

    config_path = out_dir / "config.json"
    config_path.write_text(strict_json_dumps(config_obj, indent=2) + "\n", encoding="utf-8")

    manifest_dst = out_dir / "manifest.v2.json"
    if inputs["manifest_path"].resolve() != manifest_dst.resolve():
        shutil.copy2(inputs["manifest_path"], manifest_dst)

    # 2. Hardlink or copy verified model shards + sidecars + optional Ear LM (+ optional legacy)
    artifact_records: list[dict[str, Any]] = [
        *verified["onnx_shards"],
        *verified["sidecars"],
    ]
    if verified["optional_ear_lm"] is not None:
        artifact_records.append(verified["optional_ear_lm"])
    if include_legacy:
        artifact_records.extend(verified["legacy_present"])

    link_modes: dict[str, str] = {}
    exported_names: list[str] = ["README.md", "config.json", "manifest.v2.json"]
    for rec in artifact_records:
        fname = rec["filename"]
        mode = _link_or_copy(models_dir / fname, out_dir / fname, force_copy=force_copy)
        link_modes[fname] = mode
        exported_names.append(fname)

    # 3. Compute SHA256SUMS.txt over every exported file (excluding SHA256SUMS.txt itself)
    sha_lines: list[str] = []
    exported_bytes = 0
    for fname in exported_names:
        fpath = out_dir / fname
        digest = sha256_file(fpath)
        fbytes = int(fpath.stat().st_size)
        if fname.endswith(".onnx") and fbytes >= MAX_EDGE_FILE_BYTES:
            raise ValueError(f"Exported ONNX {fname} exceeds {MAX_EDGE_FILE_BYTES} bytes")
        exported_bytes += fbytes
        sha_lines.append(f"{digest}  {fname}")

    checksums_path = out_dir / "SHA256SUMS.txt"
    checksums_path.write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    return {
        "out_dir": str(out_dir),
        "files_exported": len(exported_names) + 1,
        "checksummed_files": len(exported_names),
        "total_exported_bytes": exported_bytes,
        "total_exported_mb": round(exported_bytes / 1_000_000.0, 2),
        "link_modes": link_modes,
    }


def run_release_pack(
    *,
    repo_root: Path = REPO_ROOT,
    models_dir: Path | None = None,
    card_path: Path | None = None,
    write_card: bool = False,
    check: bool = False,
    out_dir: Path | None = None,
    dry_run: bool = False,
    force_copy: bool = False,
    include_legacy: bool = False,
) -> dict[str, Any]:
    """Execute validation and the requested CLI mode(s), returning a strict JSON summary."""
    inputs = load_release_inputs(repo_root, models_dir=models_dir)
    verified = verify_release_artifacts(inputs)
    provenance_summary = extract_clean_room_provenance(inputs["provenance"])
    live_metrics = extract_live_metrics(inputs["telemetry"])

    card_text = render_hf_model_card(
        inputs=inputs,
        verified=verified,
        provenance_summary=provenance_summary,
        live_metrics=live_metrics,
    )
    config_obj = build_hf_config(
        inputs=inputs,
        verified=verified,
        provenance_summary=provenance_summary,
        live_metrics=live_metrics,
    )

    resolved_card_path = card_path if card_path is not None else (repo_root / "docs" / "HF_MODEL_HUB_CARD.md")

    result: dict[str, Any] = {
        "ok": True,
        "package_version": inputs["package_version"],
        "release_tag": verified["release_tag"],
        "schema_version": verified["schema_version"],
        "license": verified["license"],
        "dry_run": bool(dry_run),
        "card_sha256": sha256_bytes(card_text.encode("utf-8")),
        "card_bytes": len(card_text.encode("utf-8")),
        "artifacts_summary": verified["summary"],
        "provenance_summary": {
            "allowed_spdx": provenance_summary["allowed_spdx"],
            "hf_datasets_count": len(provenance_summary["hf_dataset_ids"]),
            "datasets_count": provenance_summary["datasets_count"],
            "blocked_sources_count": provenance_summary["blocked_sources_count"],
        },
    }

    if dry_run:
        return result

    if write_card:
        resolved_card_path.parent.mkdir(parents=True, exist_ok=True)
        resolved_card_path.write_text(card_text, encoding="utf-8")
        result["card_written"] = True

    if check:
        if not resolved_card_path.is_file():
            raise FileNotFoundError(
                f"Missing Hugging Face model card at {resolved_card_path}; run with --write-card first"
            )
        existing_bytes = resolved_card_path.read_bytes()
        expected_bytes = card_text.encode("utf-8")
        if existing_bytes != expected_bytes:
            raise ValueError(
                f"Drift detected in {resolved_card_path.name}: "
                f"disk sha256={sha256_bytes(existing_bytes)} != generated sha256={sha256_bytes(expected_bytes)}. "
                "Re-run: python3 scripts/export_hf_release_pack.py --write-card"
            )
        result["card_check_passed"] = True

    if out_dir is not None:
        export_info = export_hf_directory(
            out_dir=out_dir,
            inputs=inputs,
            verified=verified,
            card_text=card_text,
            config_obj=config_obj,
            force_copy=force_copy,
            include_legacy=include_legacy,
        )
        result["export"] = export_info

    return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pure-Python Hugging Face Model Hub release packager & verifier for Shobdo."
    )
    parser.add_argument(
        "--write-card",
        action="store_true",
        help="Write deterministic docs/HF_MODEL_HUB_CARD.md from live manifest and telemetry.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify docs/HF_MODEL_HUB_CARD.md byte-for-byte parity AND all manifest artifacts.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Build a complete upload-ready Hugging Face Hub directory at <dir>.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run full artifact & telemetry validation and print JSON summary without writing files.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory (defaults to this script's repository root).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="Directory containing web/models artifacts (defaults to <repo-root>/web/models).",
    )
    parser.add_argument(
        "--card-path",
        type=Path,
        default=None,
        help="Override target card path (defaults to <repo-root>/docs/HF_MODEL_HUB_CARD.md).",
    )
    parser.add_argument(
        "--copy",
        action="store_true",
        help="Copy artifact files into --out-dir instead of creating hardlinks.",
    )
    parser.add_argument(
        "--include-legacy",
        action="store_true",
        help="Also include present optional legacy v0.3.0 Voice artifacts in --out-dir.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if not (args.write_card or args.check or args.out_dir is not None or args.dry_run):
        parser.error("Specify at least one mode: --write-card, --check, --out-dir <dir>, or --dry-run")
    if args.dry_run and (args.write_card or args.out_dir is not None):
        parser.error("--dry-run cannot be combined with --write-card or --out-dir")

    try:
        summary = run_release_pack(
            repo_root=args.repo_root.resolve(),
            models_dir=args.models_dir.resolve() if args.models_dir is not None else None,
            card_path=args.card_path.resolve() if args.card_path is not None else None,
            write_card=args.write_card,
            check=args.check,
            out_dir=args.out_dir.resolve() if args.out_dir is not None else None,
            dry_run=args.dry_run,
            force_copy=args.copy,
            include_legacy=args.include_legacy,
        )
    except Exception as exc:
        err_payload = {"ok": False, "error": str(exc)}
        print(strict_json_dumps(err_payload, indent=2), file=sys.stderr)
        return 1

    print(strict_json_dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
