#!/usr/bin/env python3
"""Pure-Python Hugging Face Model Hub Release Packager for Shobdo (stdlib-only)."""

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
MAX_EDGE_FILE_BYTES, MAX_EAR_LM_BYTES = 30_000_000, 300_000
HF_REPO_ID, GITHUB_REPO_URL, STUDIO_URL = "muhib-karim/shobdo", "https://github.com/muhib-karim/shobdo", "https://muhib-karim.github.io/shobdo/"
CANONICAL_V1_ONNX_ORDER: tuple[str, ...] = (
    "shobdo-voice-v2-lite-int8.onnx", "shobdo-voice-v2-pro-int8.onnx", "shobdo-sense-encoder-int8.onnx",
    "shobdo-sense-decoder-int8.onnx", "shobdo-ear-fc22-int8.onnx", "shobdo-read-det-int8.onnx", "shobdo-read-rec-int8.onnx",
)
CANONICAL_V1_SIDECAR_ORDER: tuple[str, ...] = (
    "shobdo-voice-v2-lite-int8.json", "shobdo-voice-v2-pro-int8.json", "shobdo-sense-tokenizer.json",
    "shobdo-sense-meta.json", "shobdo-ear-meta.json", "shobdo-read-meta.json",
)
OPTIONAL_EAR_LM_FILE, BASE_MODEL_IDS = "shobdo-ear-lm-v1.json", ("n4ze3m/tiny-voca", "google/flan-t5-small")
HF_TAGS: tuple[str, ...] = (
    "bangla", "bengali", "onnx", "int8", "edge-ai", "wasm", "tts", "asr", "ocr", "clean-room",
    "text-to-speech", "automatic-speech-recognition", "text2text-generation", "onnxruntime",
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _reject_non_finite_json(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not permitted: {token!r}")


def strict_json_load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_non_finite_json)


def strict_json_dumps(obj: Any, *, indent: int | None = 2) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=indent, allow_nan=False)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_package_version(repo_root: Path) -> tuple[str, str]:
    vp = repo_root / "shobdo" / "_version.py"
    ns: dict[str, Any] = {}
    exec(compile(vp.read_text(encoding="utf-8"), str(vp), "exec"), {"__builtins__": {}}, ns)
    version, schema = str(ns.get("__version__", "")).strip(), str(ns.get("__model_schema_version__", "")).strip()
    if not version or not schema:
        raise ValueError(f"Missing version/schema metadata in {vp}")
    return version, schema


def _read_varint(buf: memoryview, pos: int, end: int) -> tuple[int, int]:
    if pos >= end:
        raise ValueError("Truncated protobuf varint")
    b = buf[pos]
    if b < 0x80:
        return b, pos + 1
    res, pos, shift = b & 0x7F, pos + 1, 7
    while pos < end:
        byte = buf[pos]
        pos += 1
        res |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return res, pos
        if (shift := shift + 7) > 70:
            raise ValueError("Malformed protobuf varint (>70 bits)")
    raise ValueError("Truncated protobuf varint")


def _iter_protobuf_fields(buf: memoryview, start: int, end: int) -> Iterator[tuple[int, int, Any]]:
    pos = start
    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        fn, wt = tag >> 3, tag & 0x07
        if wt == 0:
            val, pos = _read_varint(buf, pos, end)
            yield fn, wt, val
        elif wt in (1, 5, 2):
            sz = (8 if wt == 1 else 4) if wt != 2 else _read_varint(buf, pos, end)
            if wt == 2:
                sz, pos = sz
            if pos + sz > end:
                raise ValueError("Truncated protobuf length-delimited field" if wt == 2 else f"Truncated protobuf fixed{sz * 8}")
            yield fn, wt, (pos, pos + sz)
            pos += sz
        else:
            raise ValueError(f"Unsupported protobuf wire type: {wt}")


def _pb_str(buf: memoryview, span: tuple[int, int]) -> str:
    return bytes(buf[span[0] : span[1]]).decode("utf-8", "replace")


def _scan_onnx_graph_proto(buf: memoryview, start: int, end: int, op_types: list[str], node_names: list[str]) -> None:
    for gfn, gwt, gval in _iter_protobuf_fields(buf, start, end):
        if gfn != 1 or gwt != 2:
            continue
        op_type = node_name = ""
        for nfn, nwt, nval in _iter_protobuf_fields(buf, gval[0], gval[1]):
            if nfn == 3 and nwt == 2:
                node_name = _pb_str(buf, nval)
            elif nfn == 4 and nwt == 2:
                op_type = _pb_str(buf, nval)
            elif nfn == 5 and nwt == 2:
                for afn, awt, aval in _iter_protobuf_fields(buf, nval[0], nval[1]):
                    if afn in (5, 10) and awt == 2:
                        _scan_onnx_graph_proto(buf, aval[0], aval[1], op_types, node_names)
        op_types.append(op_type)
        node_names.append(node_name)


def inspect_onnx_bytes(raw: bytes) -> dict[str, Any]:
    """Inspect serialized ONNX ModelProto bytes in pure Python stdlib."""
    view, ir_version, opsets, op_types, node_names, graph_found = memoryview(raw), 0, {}, [], [], False
    for fn, wt, val in _iter_protobuf_fields(view, 0, len(view)):
        if fn == 1 and wt == 0:
            ir_version = int(val)
        elif fn == 7 and wt == 2:
            graph_found = True
            _scan_onnx_graph_proto(view, val[0], val[1], op_types, node_names)
        elif fn == 8 and wt == 2:
            dom, ver = "", 0
            for ofn, owt, oval in _iter_protobuf_fields(view, val[0], val[1]):
                if ofn == 1 and owt == 2:
                    dom = _pb_str(view, oval)
                elif ofn == 2 and owt == 0:
                    ver = int(oval)
            opsets[dom] = ver
    ci, nb = sum(op == "ConvInteger" for op in op_types), sum(op == "MatMulNBits" for op in op_types)
    dql, mmi = sum(op == "DynamicQuantizeLinear" for op in op_types), sum(op == "MatMulInteger" for op in op_types)
    sgm = sum("sgm" in nm.lower() for nm in node_names)
    return {
        "graph_found": graph_found, "ir_version": ir_version, "opsets": opsets, "op_count": len(op_types),
        "unique_op_types": len(set(op_types)), "dynamic_quantize_linear_count": dql, "matmul_integer_count": mmi,
        "quant_op_count": dql + mmi, "conv_integer_count": ci, "matmul_nbits_count": nb, "sgm_node_count": sgm,
        "zero_conv_integer": ci == 0, "zero_matmul_nbits": nb == 0, "zero_sgm_nodes": sgm == 0,
    }


def inspect_onnx_file(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    return {**inspect_onnx_bytes(raw), "filename": path.name, "bytes": len(raw), "mb": round(len(raw) / 1_000_000.0, 2), "sha256": sha256_bytes(raw)}


def _iter_family_variants(doc: dict[str, Any], label: str, *, strict: bool) -> Iterator[tuple[str, str, dict[str, Any]]]:
    families = doc.get("families")
    if not isinstance(families, dict) or not families:
        raise ValueError(f"{label} missing non-empty 'families' object")
    for fam, variants in families.items():
        if not isinstance(variants, dict):
            if strict:
                raise ValueError(f"{label} family {fam!r} is not an object")
            continue
        for var, vobj in variants.items():
            if not isinstance(vobj, dict) or (strict and (not isinstance(vobj.get("files"), list) or not vobj["files"])):
                if strict:
                    raise ValueError(f"{label} variant {fam}:{var} invalid")
                continue
            yield fam, var, vobj


def _index_manifest_entries(manifest: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    v1_map, legacy_map = {}, {}
    canonical = set(CANONICAL_V1_ONNX_ORDER) | set(CANONICAL_V1_SIDECAR_ORDER)
    for fam, var, vobj in _iter_family_variants(manifest, "manifest.v2.json", strict=True):
        for fobj in vobj["files"]:
            fname, eb, es = str(fobj["filename"]), int(fobj["bytes"]), str(fobj["sha256"]).strip().lower()
            if not _SHA256_RE.match(es):
                raise ValueError(f"Invalid SHA-256 in manifest.v2.json for {fname}: {es!r}")
            tmap = v1_map if (bool(fobj.get("hf_url")) or fname in canonical) else legacy_map
            if fname in tmap:
                prev = tmap[fname]
                if prev["expected_bytes"] != eb or prev["expected_sha256"] != es:
                    raise ValueError(f"Inconsistent duplicate manifest entry for {fname}")
                if var not in prev["variants"]:
                    prev["variants"].append(var)
            else:
                tmap[fname] = {"filename": fname, "kind": "onnx" if fname.endswith(".onnx") else "sidecar", "family": fam, "variants": [var], "expected_bytes": eb, "expected_sha256": es, "hf_url": fobj.get("hf_url"), "release_url": fobj.get("release_url")}
    return v1_map, legacy_map


def _index_registry_entries(registry: dict[str, Any]) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for fam, var, vobj in _iter_family_variants(registry, "registry.v2.json", strict=False):
        for fobj in vobj.get("files", []):
            fname, eb, es = str(fobj["file"]), int(fobj["bytes"]), str(fobj["sha256"]).strip().lower()
            if fname in indexed:
                if indexed[fname]["bytes"] != eb or indexed[fname]["sha256"] != es:
                    raise ValueError(f"Inconsistent duplicate registry entry for {fname}")
            else:
                indexed[fname] = {"filename": fname, "family": fam, "variant": var, "bytes": eb, "sha256": es, "mirrors": list(fobj.get("mirrors", []))}
    return indexed


def load_release_inputs(repo_root: Path, models_dir: Path | None = None) -> dict[str, Any]:
    """Load manifest, registry, package version, provenance, and all committed telemetry."""
    mdir = (models_dir if models_dir is not None else (repo_root / "web" / "models")).resolve()
    mp, rp, pp, td = mdir / "manifest.v2.json", repo_root / "shobdo" / "registry.v2.json", repo_root / "data" / "provenance_registry.json", repo_root / "results" / "telemetry"
    version, mschema = load_package_version(repo_root)
    tel: dict[str, Any] = {}
    for fn in ("voice_v2.json", "sense_v2.json", "ear_v1.json", "read_v1.json", "statistical_audit_v1.json", "redteam_audit_v1.json"):
        if not (tp := td / fn).is_file():
            raise FileNotFoundError(f"Missing required telemetry file: {tp}")
        tel[fn[:-5]] = strict_json_load(tp)
    for fn in ("voice_v2_reeval.json", "ear_lm_rescore_v1.json", "interp_deep_v1.json"):
        if (tp := td / fn).is_file():
            tel[fn[:-5]] = strict_json_load(tp)
    return {
        "repo_root": repo_root, "models_dir": mdir, "manifest_path": mp, "registry_path": rp, "provenance_path": pp,
        "package_version": version, "model_schema_version": mschema, "manifest": strict_json_load(mp),
        "registry": strict_json_load(rp), "provenance": strict_json_load(pp), "telemetry": tel,
    }


def _ordered_entries(entries_map: dict[str, dict[str, Any]], canonical_order: Sequence[str]) -> list[dict[str, Any]]:
    ordered = [entries_map[f] for f in canonical_order if f in entries_map]
    seen = {e["filename"] for e in ordered}
    return ordered + [entries_map[f] for f in sorted(entries_map) if f not in seen]


def verify_release_artifacts(inputs: dict[str, Any]) -> dict[str, Any]:
    """Verify every manifest artifact (7 ONNX + 6 sidecars + optional Ear LM + present legacy)."""
    man, reg, mdir, tel = inputs["manifest"], inputs["registry"], inputs["models_dir"], inputs["telemetry"]
    max_fb = int(man.get("max_file_bytes", MAX_EDGE_FILE_BYTES))
    if max_fb != MAX_EDGE_FILE_BYTES or int(reg.get("max_file_bytes", 0)) != MAX_EDGE_FILE_BYTES:
        raise ValueError(f"manifest/registry max_file_bytes != {MAX_EDGE_FILE_BYTES}")
    if int(man.get("schema_version", 0)) != 2 or str(man.get("license", "")) != "Apache-2.0":
        raise ValueError("Invalid manifest schema_version or license")
    if str(man.get("release_tag", "")) != str(reg.get("release_tag", "")):
        raise ValueError(f"release_tag mismatch: manifest={man.get('release_tag')!r} registry={reg.get('release_tag')!r}")

    v1_map, leg_map = _index_manifest_entries(man)
    reg_map = _index_registry_entries(reg)
    onnx_specs = _ordered_entries({k: v for k, v in v1_map.items() if v["kind"] == "onnx"}, CANONICAL_V1_ONNX_ORDER)
    sc_specs = _ordered_entries({k: v for k, v in v1_map.items() if v["kind"] != "onnx"}, CANONICAL_V1_SIDECAR_ORDER)
    if len(onnx_specs) != 7 or len(sc_specs) != 6:
        raise ValueError(f"Expected 7 ONNX & 6 sidecars in manifest.v2.json, found {len(onnx_specs)}/{len(sc_specs)}")

    errors: list[str] = []

    def _verify_one(spec: dict[str, Any], *, required: bool) -> dict[str, Any] | None:
        fn, fp = spec["filename"], mdir / spec["filename"]
        if (re_ := reg_map.get(fn)) is None:
            errors.append(f"{fn}: missing from shobdo/registry.v2.json")
        else:
            if re_["bytes"] != spec["expected_bytes"]:
                errors.append(f"{fn}: manifest bytes ({spec['expected_bytes']}) != registry bytes ({re_['bytes']})")
            if re_["sha256"] != spec["expected_sha256"]:
                errors.append(f"{fn}: manifest sha256 != registry sha256")
        if not fp.is_file():
            if required:
                errors.append(f"{fn}: missing file at {fp}")
            return None
        ab = int(fp.stat().st_size)
        if ab <= 0 or ab >= MAX_EDGE_FILE_BYTES:
            errors.append(f"{fn}: size {ab} violates strict 0 < bytes < {MAX_EDGE_FILE_BYTES}")
        if ab != spec["expected_bytes"]:
            errors.append(f"{fn}: disk bytes ({ab}) != manifest bytes ({spec['expected_bytes']})")
        rec: dict[str, Any] = {
            "filename": fn, "kind": spec["kind"], "family": spec["family"], "variants": list(spec["variants"]),
            "bytes": ab, "mb": round(ab / 1_000_000.0, 2), "under_30mb": 0 < ab < MAX_EDGE_FILE_BYTES,
            "expected_sha256": spec["expected_sha256"], "hf_url": spec.get("hf_url"), "release_url": spec.get("release_url"),
        }
        if spec["kind"] == "onnx":
            info = inspect_onnx_file(fp)
            rec["sha256"] = info["sha256"]
            if not info["graph_found"] or info["op_count"] <= 0:
                errors.append(f"{fn}: invalid ONNX protobuf graph (graph_found={info['graph_found']}, ops={info['op_count']})")
            for ck, msg in (("conv_integer_count", "forbidden ConvInteger ops detected"), ("matmul_nbits_count", "forbidden MatMulNBits ops detected"), ("sgm_node_count", "training-only SGM nodes detected")):
                if info[ck] != 0:
                    errors.append(f"{fn}: {msg} ({info[ck]})")
            rec.update({k: info[k] for k in ("ir_version", "opsets", "op_count", "unique_op_types", "dynamic_quantize_linear_count", "matmul_integer_count", "quant_op_count", "conv_integer_count", "matmul_nbits_count", "sgm_node_count")})
        else:
            rec["sha256"] = sha256_file(fp)
            try:
                strict_json_load(fp)
                rec["json_valid"] = True
            except Exception as exc:
                rec["json_valid"] = False
                errors.append(f"{fn}: invalid strict JSON ({exc})")
        if rec["sha256"] != spec["expected_sha256"]:
            errors.append(f"{fn}: SHA-256 mismatch (actual={rec['sha256']}, expected={spec['expected_sha256']})")
        return rec

    onnx_recs = [r for s in onnx_specs if (r := _verify_one(s, required=True)) is not None]
    sc_recs = [r for s in sc_specs if (r := _verify_one(s, required=True)) is not None]

    opt_lm: dict[str, Any] | None = None
    if (lmp := mdir / OPTIONAL_EAR_LM_FILE).is_file():
        lb, lsha = int(lmp.stat().st_size), sha256_file(lmp)
        if lb <= 0 or lb >= MAX_EDGE_FILE_BYTES:
            errors.append(f"{OPTIONAL_EAR_LM_FILE}: size {lb} exceeds cap")
        if lb >= MAX_EAR_LM_BYTES:
            errors.append(f"{OPTIONAL_EAR_LM_FILE}: size {lb} exceeds 300 KB clean-room LM budget")
        try:
            if not isinstance(strict_json_load(lmp), dict):
                errors.append(f"{OPTIONAL_EAR_LM_FILE}: expected JSON object")
        except Exception as exc:
            errors.append(f"{OPTIONAL_EAR_LM_FILE}: invalid strict JSON ({exc})")
        if lt := tel.get("ear_lm_rescore_v1", {}).get("lm_artifact", {}):
            if lb != (tb := int(lt.get("bytes", lb))):
                errors.append(f"{OPTIONAL_EAR_LM_FILE}: disk bytes ({lb}) != ear_lm_rescore_v1.json ({tb})")
            if int(lt.get("leakage_violations", 0)) != 0:
                errors.append(f"{OPTIONAL_EAR_LM_FILE}: non-zero leakage violations in telemetry")
        opt_lm = {"filename": OPTIONAL_EAR_LM_FILE, "kind": "optional_sidecar", "family": "ear", "variants": ["fc22-int8-lm"], "bytes": lb, "kb": round(lb / 1024.0, 2), "mb": round(lb / 1_000_000.0, 2), "under_30mb": lb < MAX_EDGE_FILE_BYTES, "under_300kb": lb < MAX_EAR_LM_BYTES, "sha256": lsha, "json_valid": True}

    leg_pres, leg_abs = [], []
    for fn in sorted(leg_map):
        (leg_pres.append(r) if (r := _verify_one(leg_map[fn], required=False)) is not None else leg_abs.append(fn))
    if errors:
        raise ValueError("Artifact verification failed:\n  - " + "\n  - ".join(errors))

    tot_o, max_s, tot_sc = sum(r["bytes"] for r in onnx_recs), max(r["bytes"] for r in onnx_recs), sum(r["bytes"] for r in sc_recs)
    t_ci, t_nb, t_sgm = sum(r["conv_integer_count"] for r in onnx_recs), sum(r["matmul_nbits_count"] for r in onnx_recs), sum(r["sgm_node_count"] for r in onnx_recs)
    return {
        "ok": True, "release_tag": str(man["release_tag"]), "schema_version": int(man["schema_version"]),
        "license": str(man["license"]), "max_file_bytes": max_fb, "onnx_shards": onnx_recs, "sidecars": sc_recs,
        "optional_ear_lm": opt_lm, "legacy_present": leg_pres, "legacy_absent": leg_abs,
        "summary": {
            "onnx_shards_count": len(onnx_recs), "required_sidecars_count": len(sc_recs), "optional_ear_lm_present": opt_lm is not None,
            "legacy_present_count": len(leg_pres), "total_onnx_bytes": tot_o, "total_onnx_mb": round(tot_o / 1_000_000.0, 2),
            "max_shard_bytes": max_s, "max_shard_mb": round(max_s / 1_000_000.0, 2), "total_sidecar_bytes": tot_sc,
            "total_sidecar_kb": round(tot_sc / 1024.0, 2), "total_graph_ops": sum(r["op_count"] for r in onnx_recs),
            "total_quant_ops": sum(r["quant_op_count"] for r in onnx_recs), "total_dynamic_quantize_linear": sum(r["dynamic_quantize_linear_count"] for r in onnx_recs),
            "total_matmul_integer": sum(r["matmul_integer_count"] for r in onnx_recs), "total_conv_integer": t_ci, "total_matmul_nbits": t_nb,
            "total_sgm_nodes": t_sgm, "all_under_30mb": all(r["under_30mb"] for r in onnx_recs),
            "zero_conv_integer": t_ci == 0, "zero_matmul_nbits": t_nb == 0, "zero_sgm_nodes": t_sgm == 0,
        },
    }


def _yaml_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Cannot serialize non-finite float to YAML: {value!r}")
        return repr(value)
    t = str(value)
    nq = (not t or t.strip() != t or t.lower() in {"true", "false", "null", "yes", "no", "on", "off", "~"}
          or any(ch in t for ch in (":", "#", "{", "}", "[", "]", ",", "&", "*", "?", "|", ">", "!", "%", "@", "`", "'", '"', "\n", "\r", "\t")) or t[0] in {"-", "+", "."})
    if not nq:
        try:
            float(t)
            nq = True
        except ValueError:
            pass
    return f'"{t.replace(chr(92), chr(92) * 2).replace(chr(34), chr(92) + chr(34))}"' if nq else t


def _dump_yaml_lines(obj: Any, indent: int = 0) -> list[str]:
    pad, lines = " " * indent, []
    if isinstance(obj, dict):
        for k, v in obj.items():
            ks = _yaml_scalar(k)
            if isinstance(v, (dict, list)):
                lines.append(f"{pad}{ks}: {'{}' if isinstance(v, dict) else '[]'}" if not v else f"{pad}{ks}:")
                if v:
                    lines.extend(_dump_yaml_lines(v, indent + 2))
            else:
                lines.append(f"{pad}{ks}: {_yaml_scalar(v)}")
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict):
                items = list(item.items())
                if not items:
                    lines.append(f"{pad}- {{}}")
                    continue
                for idx, (rk, rv) in enumerate(items):
                    pfx = f"{pad}- " if idx == 0 else f"{pad}  "
                    if isinstance(rv, (dict, list)) and rv:
                        lines.extend([f"{pfx}{_yaml_scalar(rk)}:", *_dump_yaml_lines(rv, indent + 4)])
                    else:
                        vs = "{}" if rv == {} else ("[]" if rv == [] else _yaml_scalar(rv))
                        lines.append(f"{pfx}{_yaml_scalar(rk)}: {vs}")
            elif isinstance(item, list):
                lines.extend([f"{pad}-", *_dump_yaml_lines(item, indent + 2)])
            else:
                lines.append(f"{pad}- {_yaml_scalar(item)}")
    else:
        lines.append(f"{pad}{_yaml_scalar(obj)}")
    return lines


def extract_clean_room_provenance(provenance: dict[str, Any]) -> dict[str, Any]:
    allowed = list(provenance.get("allowed_spdx", []))
    aset, entries = set(allowed), list(provenance.get("entries", []))
    ds_n = md_n = fn_n = 0
    hf_ds, base_md = [], []
    for e in entries:
        kind, spdx, eid, url = str(e.get("kind", "")), str(e.get("spdx", "")), str(e.get("id", "")), str(e.get("canonical_url", ""))
        if kind != "eval_only" and spdx not in aset:
            raise ValueError(f"Provenance entry {eid!r} uses disallowed SPDX license {spdx!r}")
        if kind == "dataset":
            ds_n += 1
            if "/" in eid and not eid.startswith("zenodo.") and ("huggingface.co/datasets/" in url or eid == "zmsali/bangla-dialect-normalization"):
                hf_ds.append(eid)
        elif kind == "model":
            md_n += 1
            if eid in BASE_MODEL_IDS:
                base_md.append(eid)
        elif kind == "font":
            fn_n += 1
    return {
        "allowed_spdx": allowed, "blocked_sources_count": len(provenance.get("blocked_sources", [])),
        "hf_dataset_ids": hf_ds, "base_models": base_md, "datasets_count": ds_n,
        "models_count": md_n, "fonts_count": fn_n, "entries_total": len(entries),
    }


def extract_live_metrics(telemetry: dict[str, Any]) -> dict[str, Any]:
    voice, v_re, sense, ear, read, stat, rt, ear_lm = (
        telemetry["voice_v2"], telemetry.get("voice_v2_reeval"), telemetry["sense_v2"], telemetry["ear_v1"],
        telemetry["read_v1"], telemetry["statistical_audit_v1"], telemetry["redteam_audit_v1"], telemetry.get("ear_lm_rescore_v1"),
    )
    vl, vp = voice["lite_v2"]["eval"], voice["pro_a_sf_plus"]["eval"]
    vm: dict[str, Any] = {
        "lite_params": int(voice["lite_v2"]["params"]), "pro_params": int(voice["pro_a_sf_plus"]["params"]),
        "lite_cpu_1t_rtf_l4": float(vl["cpu_1t_rtf"]), "pro_cpu_1t_rtf_l4": float(vp["cpu_1t_rtf"]),
        "lite_matched80_int8_per_pct": float(vl["bangla_asr_safe_int8"]["per_pct"]), "pro_matched80_int8_per_pct": float(vp["bangla_asr_safe_int8"]["per_pct"]),
        "lite_delta_per_int8_vs_fp32_pp": float(vl["delta_per_int8_vs_fp32"]), "pro_delta_per_int8_vs_fp32_pp": float(vp["delta_per_int8_vs_fp32"]),
        "excluded_dsp_nodes": int(voice["lite_v2"]["safe_int8"]["excluded_dsp_nodes"]), "train_accepted_hours": float(voice["annotation_summary"]["train"]["accepted_hours"]),
    }
    if v_re:
        ut = v_re["bangla_asr_untruncated"]
        vm.update({
            "untruncated_n_sentences": int(v_re["n_sentences"]),
            "lite_untruncated_per_pct": float(ut["lite_v2_safe_int8"]["overall"]["per_pct"]), "lite_untruncated_cer_pct": float(ut["lite_v2_safe_int8"]["overall"]["cer_pct"]),
            "pro_untruncated_per_pct": float(ut["pro_a_safe_int8"]["overall"]["per_pct"]), "pro_untruncated_cer_pct": float(ut["pro_a_safe_int8"]["overall"]["cer_pct"]),
            "human_ref_untruncated_per_pct": float(ut["human_studio_ref"]["overall"]["per_pct"]),
            "lite_cpu_1t_rtf_t4": float(v_re["cpu_1t_rtf"]["lite_v2_safe_int8"]), "pro_cpu_1t_rtf_t4": float(v_re["cpu_1t_rtf"]["pro_a_safe_int8"]),
        })
    sbm, snew = sense["benchmarks"], sense["new_modes_v2_benchmarks"]
    sm = {
        "params": int(sense["params"]), "train_rows": int(sense["dataset"]["totals"]["train"]), "leakage_violations": int(sense["leakage_violations"]),
        "cpu_1t_tokens_per_sec": float(sense["onnx_export"]["cpu_1t_tokens_per_sec"]),
        "vashantor_region_acc_pct": float(sbm["vashantor_dialect_bn"]["region_acc_pct"]), "vashantor_cer_pct": float(sbm["vashantor_dialect_bn"]["cer_pct"]),
        "vashantor_bleu": float(sbm["vashantor_dialect_bn"]["bleu"]), "banglatlit_cer_pct": float(sbm["banglatlit_bn"]["cer_pct"]),
        "code_mix_cer_pct": float(sbm["code_mix"]["cer_pct"]), "asr_fix_cer_pct": float(sbm["asr_fix"]["cer_pct"]), "punct_cer_pct": float(snew["<punct>"]["cer_pct"]),
    }
    es = ear["benchmarks_streaming_int8"]
    em: dict[str, Any] = {
        "revision": str(ear["revision"]), "experiment_id": str(ear["experiment_id"]), "params": int(ear["params"]),
        "cache_ram_mb": float(ear["cache_ram_mb"]), "train_hours": float(ear["train_hours"]), "train_utterances": int(ear["train_utterances"]),
        "leakage_violations": int(ear["leakage_violations"]), "streaming_parity_max_err": float(ear["streaming_parity_max_err"]),
        "cpu_1t_chunk_320ms_latency_ms": float(ear["cpu_1t_chunk_320ms_latency_ms"]), "cpu_1t_rtf": float(ear["cpu_1t_rtf"]),
        "subakko_beam8_cer_pct": float(es["subakko_bd_test"]["beam8_cer_pct"]), "subakko_beam8_wer_pct": float(es["subakko_bd_test"]["beam8_wer_pct"]),
        "indictts_beam8_cer_pct": float(es["indictts_in_test"]["beam8_cer_pct"]), "indictts_beam8_wer_pct": float(es["indictts_in_test"]["beam8_wer_pct"]),
        "fleurs_beam8_cer_pct": float(es["fleurs_bn_test"]["beam8_cer_pct"]), "fleurs_beam8_wer_pct": float(es["fleurs_bn_test"]["beam8_wer_pct"]),
    }
    if ear_lm:
        la, io_ = ear_lm["lm_artifact"], ear_lm["splits"]["indictts_in_test"]["optimal_nbest_rescore"]
        em["optional_lm"] = {"filename": str(la["filename"]), "bytes": int(la["bytes"]), "kb": float(la["kb"]), "unigrams": int(la["unigrams"]), "bigrams": int(la["bigrams"]), "leakage_violations": int(la["leakage_violations"]), "indictts_wer_delta_pp": float(io_["delta_wer_vs_beam8_pp"]), "indictts_rescore_ms_per_utt": float(io_["rescore_ms_per_utt"])}
    ri, rtb = read["benchmarks_int8"], read["tesseract_ben_baseline"]
    rm = {
        "revision": str(read["revision"]), "experiment_id": str(read["experiment_id"]), "det_params": int(read["det_params"]),
        "rec_params_with_sgm": int(read["rec_params_with_sgm"]), "cpu_1t_det_512_ms": float(read["cpu_1t_det_512_ms"]),
        "cpu_1t_rec_10lines_ms": float(read["cpu_1t_rec_10lines_ms"]), "cpu_1t_page_10lines_total_ms": float(read["cpu_1t_page_10lines_total_ms"]),
        "delta_cer_int8_vs_fp32_printed_pp": float(read["delta_cer_int8_vs_fp32_printed"]),
        "ui_cer_pct": float(ri["ui_screenshots"]["cer_pct"]), "printed_cer_pct": float(ri["printed_multifont"]["cer_pct"]),
        "synthetic_cer_pct": float(ri["bengali_ocr_synthetic_test"]["cer_pct"]), "wild_camera_cer_pct": float(ri["wild_camera_printed"]["cer_pct"]),
        "handwritten_cer_pct": float(ri["bn_htrd_handwritten"]["cer_pct"]), "tesseract_printed_cer_pct": float(rtb["printed_multifont"]["cer_pct"]),
        "tesseract_wild_camera_cer_pct": float(rtb["wild_camera_printed"]["cer_pct"]), "tesseract_handwritten_cer_pct": float(rtb["bn_htrd_handwritten"]["cer_pct"]),
    }
    ar, qb = stat["autoresearch_trajectory"], stat["paired_bootstrap_analyses"]["quantization_int8_minus_fp32_10matched_tasks"]
    qs, fp = stat["quantization_sensitivity"], stat["cross_modal_edge_pareto"]["combined_platform_footprint"]
    am = {
        "autoresearch_total_experiments": int(ar["total_experiments"]), "autoresearch_keep": int(ar["status_counts"]["KEEP"]),
        "autoresearch_discard": int(ar["status_counts"]["DISCARD"]), "autoresearch_baseline": int(ar["status_counts"]["BASELINE"]),
        "autoresearch_crash": int(ar["status_counts"]["CRASH"]), "autoresearch_gpu_hours": float(ar["total_gpu_budget_hours"]),
        "quant_matched_tasks": int(qb["n"]), "quant_perm_p_value": float(qb["p_value"]), "quant_mean_delta_pp": float(qs["shipped_v1_mean_delta_pp"]),
        "quant_ci_low_pp": float(qb["ci_low"]), "quant_ci_high_pp": float(qb["ci_high"]), "quant_max_abs_drift_pp": float(qs["shipped_v1_max_abs_drift_pp"]),
        "four_modality_default_lite_mb": float(fp["four_modality_default_lite_mb"]), "four_modality_with_pro_voice_mb": float(fp["four_modality_with_pro_voice_mb"]),
        "compression_vs_banglat5": float(fp["compression_ratio_4modality_vs_banglat5_alone"]), "redteam_mode": str(rt["mode"]),
        "redteam_cases_passed": int(rt["cases_passed"]), "redteam_cases_total": int(rt["cases_total"]),
        "redteam_categories_passed": int(rt["categories_passed"]), "redteam_categories_total": int(rt["categories_total"]),
        "redteam_pass_rate_pct": float(rt["pass_rate_pct"]), "redteam_advisories_count": int(rt["advisories_count"]),
    }
    return {"voice": vm, "sense": sm, "ear": em, "read": rm, "audit": am}


def _m(name: str, mtype: str, val: Any) -> dict[str, Any]:
    return {"name": name, "type": mtype, "value": val}


def build_frontmatter_dict(*, package_version: str, provenance_summary: dict[str, Any], live_metrics: dict[str, Any]) -> dict[str, Any]:
    vm, sm, em, rm, am = live_metrics["voice"], live_metrics["sense"], live_metrics["ear"], live_metrics["read"], live_metrics["audit"]
    v_metrics = ([
        _m("Voice v2.0 Pro-A Safe-INT8 BanglaASR PER (%)", "per", vm["pro_untruncated_per_pct"]),
        _m("Voice v2.0 Lite Safe-INT8 BanglaASR PER (%)", "per", vm["lite_untruncated_per_pct"]),
        _m("Human Studio Reference BanglaASR PER (%)", "per", vm["human_ref_untruncated_per_pct"]),
    ] if "pro_untruncated_per_pct" in vm else []) + [
        _m("Voice v2.0 Pro-A Matched-80 Safe-INT8 PER (%)", "per", vm["pro_matched80_int8_per_pct"]),
        _m("Voice v2.0 Lite Matched-80 Safe-INT8 PER (%)", "per", vm["lite_matched80_int8_per_pct"]),
        _m("Voice v2.0 Pro-A INT8 minus FP32 PER Drift (pp)", "per_delta_pp", vm["pro_delta_per_int8_vs_fp32_pp"]),
        _m("Voice v2.0 Lite CPU 1T Real-Time Factor", "rtf", vm["lite_cpu_1t_rtf_l4"]),
        _m("Voice v2.0 Pro-A CPU 1T Real-Time Factor", "rtf", vm["pro_cpu_1t_rtf_l4"]),
    ]
    results = [
        {"task": {"type": "text-to-speech", "name": "Bangla Multi-Locale TTS (Voice v2.0 Safe-INT8)"}, "dataset": {"name": "IndicTTS_Bengali + SUBAK.KO Held-Out Test", "type": "SPRINGLab/IndicTTS_Bengali", "split": "test"}, "metrics": v_metrics},
        {"task": {"type": "text2text-generation", "name": "Bangla 10-Mode Transliteration, Dialect & Repair (Sense v2.0 Pure-INT8)"}, "dataset": {"name": "Vashantor 5-Region Dialect, BanglaTLit, BnSentMix & BanglaPR", "type": "zmsali/bangla-dialect-normalization", "split": "test"},
         "metrics": [_m("Vashantor 5-Region ID Accuracy (%)", "accuracy", sm["vashantor_region_acc_pct"]), _m("Vashantor Dialect Normalization CER (%)", "cer", sm["vashantor_cer_pct"]), _m("BanglaTLit Transliteration CER (%)", "cer", sm["banglatlit_cer_pct"]), _m("Code-Mix (<mix>) CER (%)", "cer", sm["code_mix_cer_pct"]), _m("ASR Error Repair (<fix>) CER (%)", "cer", sm["asr_fix_cer_pct"]), _m("Punctuation Restoration (<punct>) CER (%)", "cer", sm["punct_cer_pct"]), _m("CPU 1T Decode Throughput (tok/s)", "throughput_tok_s", sm["cpu_1t_tokens_per_sec"])]},
        {"task": {"type": "automatic-speech-recognition", "name": f"Streaming Bangla ASR (Ear FC22 {em['revision']} {em['experiment_id']})"}, "dataset": {"name": "SUBAK.KO (bn-BD), IndicTTS (bn-IN) & FLEURS-bn (320ms Streaming INT8)", "type": "SUST-CSE-Speech/SUBAK.KO", "split": "test"},
         "metrics": [_m("SUBAK.KO (bn-BD) Streaming Beam-8 CER (%)", "cer", em["subakko_beam8_cer_pct"]), _m("SUBAK.KO (bn-BD) Streaming Beam-8 WER (%)", "wer", em["subakko_beam8_wer_pct"]), _m("IndicTTS (bn-IN) Streaming Beam-8 CER (%)", "cer", em["indictts_beam8_cer_pct"]), _m("FLEURS-bn Zero-Shot Streaming Beam-8 CER (%)", "cer", em["fleurs_beam8_cer_pct"]), _m("CPU 1T 320ms Chunk Latency (ms)", "latency_ms", em["cpu_1t_chunk_320ms_latency_ms"]), _m("CPU 1T Real-Time Factor", "rtf", em["cpu_1t_rtf"])]},
        {"task": {"type": "image-to-text", "name": f"Bangla Document & Wild-Camera OCR (Read {rm['revision']} {rm['experiment_id']})"}, "dataset": {"name": "UI, Multi-Font Printed, Synthetic, Wild Camera & BN-HTRd Handwritten", "type": "Reza2kn/bangla-ocr-double-benchmark", "split": "test"},
         "metrics": [_m("UI Screenshots INT8 CER (%)", "cer", rm["ui_cer_pct"]), _m("Printed Multi-Font INT8 CER (%)", "cer", rm["printed_cer_pct"]), _m("Synthetic Bangla OCR INT8 CER (%)", "cer", rm["synthetic_cer_pct"]), _m("Wild Camera Printed INT8 CER (%)", "cer", rm["wild_camera_cer_pct"]), _m("BN-HTRd Real Handwritten INT8 CER (%)", "cer", rm["handwritten_cer_pct"]), _m("CPU 1T 10-Line Page Latency (ms)", "latency_ms", rm["cpu_1t_page_10lines_total_ms"])]},
        {"task": {"type": "other", "name": "Cross-Modal Quantization & Adversarial Red-Team Audit"}, "dataset": {"name": "Shobdo v1.0.0 10-Task Matched Quantization & 10-Category Red-Team Suite", "type": "shobdo-bench-v2", "split": "audit"},
         "metrics": [_m("Matched 10-Task INT8 vs FP32 Permutation p-value", "p_value", am["quant_perm_p_value"]), _m("Matched 10-Task Mean INT8 minus FP32 Drift (pp)", "delta_pp", am["quant_mean_delta_pp"]), _m("Live ONNX Red-Team Pass Rate (%)", "pass_rate_pct", am["redteam_pass_rate_pct"])]},
    ]
    return {
        "license": "apache-2.0", "language": ["bn", "en"], "library_name": "onnx", "pipeline_tag": "audio-to-audio",
        "tags": list(HF_TAGS), "base_model": list(provenance_summary["base_models"]), "datasets": list(provenance_summary["hf_dataset_ids"]),
        "metrics": ["per", "cer", "wer", "accuracy", "chrf", "bleu"], "model-index": [{"name": f"Shobdo v{package_version}", "results": results}],
    }


def render_hf_model_card(*, inputs: dict[str, Any], verified: dict[str, Any], provenance_summary: dict[str, Any], live_metrics: dict[str, Any]) -> str:
    ver, rtag, summ = inputs["package_version"], verified["release_tag"], verified["summary"]
    vm, sm, em, rm, am = live_metrics["voice"], live_metrics["sense"], live_metrics["ear"], live_metrics["read"], live_metrics["audit"]
    by_name = {r["filename"]: r for r in (*verified["onnx_shards"], *verified["sidecars"])}
    sense_mb = round((by_name["shobdo-sense-encoder-int8.onnx"]["bytes"] + by_name["shobdo-sense-decoder-int8.onnx"]["bytes"]) / 1_000_000.0, 2)
    read_mb = round((by_name["shobdo-read-det-int8.onnx"]["bytes"] + by_name["shobdo-read-rec-int8.onnx"]["bytes"]) / 1_000_000.0, 2)
    yaml_blk = "\n".join(["---", *_dump_yaml_lines(build_frontmatter_dict(package_version=ver, provenance_summary=provenance_summary, live_metrics=live_metrics)), "---"])
    voice_hl = (
        f"Pro **`{vm['pro_untruncated_per_pct']:.2f}%`** / Lite **`{vm['lite_untruncated_per_pct']:.2f}%`** PER (Human `{vm['human_ref_untruncated_per_pct']:.2f}%`, `N={vm['untruncated_n_sentences']}`); matched-80 INT8 drift `+{vm['pro_delta_per_int8_vs_fp32_pp']:.2f}` / `+{vm['lite_delta_per_int8_vs_fp32_pp']:.2f} pp`"
        if "pro_untruncated_per_pct" in vm else
        f"Pro `{vm['pro_matched80_int8_per_pct']:.2f}%` / Lite `{vm['lite_matched80_int8_per_pct']:.2f}%` PER (INT8 drift `+{vm['pro_delta_per_int8_vs_fp32_pp']:.2f}` / `+{vm['lite_delta_per_int8_vs_fp32_pp']:.2f} pp`)"
    )
    opt_lm = verified["optional_ear_lm"]
    lm_note = f" + optional `{opt_lm['filename']}` (`{opt_lm['kb']:.2f} KB`, `{em['optional_lm']['unigrams']:,}` unigrams / `{em['optional_lm']['bigrams']:,}` bigrams, `{em['optional_lm']['indictts_wer_delta_pp']:+.2f} pp` IndicTTS WER at `{em['optional_lm']['indictts_rescore_ms_per_utt']:.2f} ms/utt`)" if (opt_lm is not None and "optional_lm" in em) else ""
    sha_rows = [
        *[f"| `{r['filename']}` | `{r['family']}` (`ONNX`) | `{r['bytes']:,}` | `{r['mb']:.2f} MB` | `{r['op_count']:,}` (`{r['conv_integer_count']} / {r['matmul_nbits_count']} / {r['sgm_node_count']}`) | `{r['sha256']}` |" for r in verified["onnx_shards"]],
        *[f"| `{r['filename']}` | `{r['family']}` (`JSON`) | `{r['bytes']:,}` | `{r['bytes'] / 1024.0:.2f} KB` | `metadata` | `{r['sha256']}` |" for r in verified["sidecars"]],
        *([f"| `{opt_lm['filename']}` | `ear` (`optional LM`) | `{opt_lm['bytes']:,}` | `{opt_lm['kb']:.2f} KB` | `bigram LM` | `{opt_lm['sha256']}` |"] if opt_lm is not None else []),
    ]
    spdx_str = ", ".join(f"`{lic}`" for lic in provenance_summary["allowed_spdx"])
    opsets = sorted({int(v) for r in verified["onnx_shards"] for v in r["opsets"].values() if int(v) > 0})
    opset_str = "/".join(str(v) for v in opsets) if opsets else "17"
    body = [
        yaml_blk, "", f"# Shobdo `{rtag}` - Clean-Room Apache-2.0 Bangla Edge-AI ONNX Suite", "",
        f"**Shobdo `{rtag}`** is a unified, 100% clean-room **Apache-2.0** four-modality Bangla + Banglish Edge-AI ONNX suite covering **Voice TTS**, **Sense 10-Mode NLP**, **Ear Streaming ASR**, and **Read OCR** in **`{summ['onnx_shards_count']}` universal INT8 ONNX shards (`{summ['total_onnx_mb']:.2f} MB` total; largest shard `{summ['max_shard_mb']:.2f} MB < {verified['max_file_bytes'] / 1_000_000.0:.2f} MB`)** plus **`{summ['required_sidecars_count']}` required metadata sidecars** (`{summ['total_sidecar_kb']:.2f} KB`){lm_note}.",
        "",
        f"Every shipped shard uses standard ONNX opset {opset_str} with **`{summ['total_conv_integer']}` `ConvInteger`**, **`{summ['total_matmul_nbits']}` `MatMulNBits`**, and **`{summ['total_sgm_nodes']}` SGM** training-only nodes across **`{summ['total_graph_ops']:,}` total graph ops** (`{summ['total_quant_ops']}` quant ops: `{summ['total_dynamic_quantize_linear']}` `DynamicQuantizeLinear` + `{summ['total_matmul_integer']}` `MatMulInteger`), enabling identical binary execution on Python CPU, single-thread Browser WebAssembly (no `SharedArrayBuffer` / COOP / COEP headers required), Node.js, Android, and iOS.",
        "", f"- **Repository & Source:** [{GITHUB_REPO_URL}]({GITHUB_REPO_URL})",
        f"- **Interactive Zero-Backend Browser Studio:** [{STUDIO_URL}]({STUDIO_URL})",
        f"- **Hugging Face Hub Mirror:** [https://huggingface.co/{HF_REPO_ID}](https://huggingface.co/{HF_REPO_ID})",
        f"- **Default 4-Modality Lite Bundle:** **`{am['four_modality_default_lite_mb']:.2f} MB`** (`{am['compression_vs_banglat5']:.2f}x` smaller than `247M` BanglaT5 alone; `{am['four_modality_with_pro_voice_mb']:.2f} MB` with Pro-A Voice)",
        "", "---", "", "## 1. Four-Modality Model Suite (Live Telemetry)", "",
        "| Modality | Shipped ONNX Shard(s) | Exact Size | CPU 1T Speed | Verified Held-Out Quality (`results/telemetry/*.json`) |",
        "| :--- | :--- | ---: | :--- | :--- |",
        f"| **Voice v2.0 TTS**<br/>4 voices (`bn-IN` / `bn-BD`), 24 kHz | `shobdo-voice-v2-lite-int8.onnx`<br/>`shobdo-voice-v2-pro-int8.onnx` | **`{by_name['shobdo-voice-v2-lite-int8.onnx']['mb']:.2f}` / `{by_name['shobdo-voice-v2-pro-int8.onnx']['mb']:.2f} MB`** | **`{vm['lite_cpu_1t_rtf_l4']:.1f}x` / `{vm['pro_cpu_1t_rtf_l4']:.1f}x`** RT | {voice_hl} |",
        f"| **Sense v2.0 10-Mode NLP**<br/>`6x4` looped enc + 8L dec | `shobdo-sense-encoder-int8.onnx`<br/>`shobdo-sense-decoder-int8.onnx` | **`{sense_mb:.2f} MB`**<br/>(`{by_name['shobdo-sense-encoder-int8.onnx']['mb']:.2f}` + `{by_name['shobdo-sense-decoder-int8.onnx']['mb']:.2f}`) | **`{sm['cpu_1t_tokens_per_sec']:.1f} tok/s`** | 5-Region ID **`{sm['vashantor_region_acc_pct']:.2f}%`** (record), `<punct>` **`{sm['punct_cer_pct']:.2f}%`** CER, `<fix>` **`{sm['asr_fix_cer_pct']:.2f}%`** CER, BanglaTLit `{sm['banglatlit_cer_pct']:.2f}%`, Vashantor `{sm['vashantor_cer_pct']:.2f}%` CER |",
        f"| **Ear FC22 `{em['revision']}` Streaming ASR**<br/>`{em['experiment_id']}`, `320 ms` chunks | `shobdo-ear-fc22-int8.onnx` | **`{by_name['shobdo-ear-fc22-int8.onnx']['mb']:.2f} MB`**<br/>(`{em['cache_ram_mb']:.2f} MB` cache RAM) | **`{em['cpu_1t_chunk_320ms_latency_ms']:.2f} ms`** / chunk<br/>(**`{em['cpu_1t_rtf']:.4f}`** RTF) | Beam-8 CER: SUBAK.KO **`{em['subakko_beam8_cer_pct']:.2f}%`** (WER `{em['subakko_beam8_wer_pct']:.2f}%`), IndicTTS **`{em['indictts_beam8_cer_pct']:.2f}%`**, FLEURS-bn **`{em['fleurs_beam8_cer_pct']:.2f}%`**; stream parity `{em['streaming_parity_max_err']:.2e}` |",
        f"| **Read `{rm['revision']}` Bangla OCR**<br/>`{rm['experiment_id']}`, DBNet-Lite + SVTR | `shobdo-read-det-int8.onnx`<br/>`shobdo-read-rec-int8.onnx` | **`{read_mb:.2f} MB`**<br/>(`{by_name['shobdo-read-det-int8.onnx']['mb']:.2f}` + `{by_name['shobdo-read-rec-int8.onnx']['mb']:.2f}`) | **`{rm['cpu_1t_page_10lines_total_ms']:.2f} ms`** / 10-line page | CER: UI **`{rm['ui_cer_pct']:.2f}%`**, Printed **`{rm['printed_cer_pct']:.2f}%`** (Tess `{rm['tesseract_printed_cer_pct']:.2f}%`), Wild Camera **`{rm['wild_camera_cer_pct']:.2f}%`** (Tess `{rm['tesseract_wild_camera_cer_pct']:.2f}%`), BN-HTRd **`{rm['handwritten_cer_pct']:.2f}%`** (Tess `{rm['tesseract_handwritten_cer_pct']:.2f}%`) |",
        "", "---", "", "## 2. Quickstart", "", "### Python SDK (Single-Thread Edge CPU)", "", "```python",
        'from pathlib import Path\nfrom shobdo import EarONNX, ReadONNX, SenseONNX, VoiceONNX\n\nmodels_dir = Path("web/models")  # or local snapshot of this Hugging Face repo\nvoice = VoiceONNX(models_dir / "shobdo-voice-v2-pro-int8.onnx", threads=1)\nvoice.speak_to_wav("ঢাকার আকাশে আজ সুন্দর সাদা মেঘ জমেছে।", "out_bd.wav", voice="bd_female")\n\nsense = SenseONNX(models_dir, threads=1)\nprint(sense.run("ami banglay gan gai", mode="<bn>"))\nprint(sense.run("তোর নাম কিতা?", mode="<dialect>"))\n\near = EarONNX(models_dir / "shobdo-ear-fc22-int8.onnx", threads=1)\nprint(ear.transcribe(Path("out_bd.wav").read_bytes(), beam_size=8))\n\nreader = ReadONNX(models_dir, threads=1)\nprint(reader.read_image("bangla_page.png"))\n```',
        "", "### JavaScript / TypeScript (`@shobdo/web` & `@shobdo/node`)", "", "```ts",
        'import { fetchAllowedMirror, parseManifestV2, resolveManifestVariant } from "@shobdo/web";\nimport { ShobdoLocalClient } from "@shobdo/node";\n\n// 1. Fail-closed manifest parsing + SHA-256 verified Hugging Face Hub fetch (Browser / Node)\n'
        f'const manifestResp = await fetch("https://huggingface.co/{HF_REPO_ID}/resolve/main/manifest.v2.json");\n'
        'const manifest = parseManifestV2(await manifestResp.json());\nconst voice = resolveManifestVariant(manifest, "voice", "v2-lite-int8");\nfor (const file of voice.files) {\n  const url = voice.mirrorsByFile[file.filename][0];\n  await fetchAllowedMirror(url, { expectedSha256: file.sha256 });\n}\n\n// 2. Or talk to the local OpenAI-compatible Shobdo daemon (zero cloud keys)\nconst client = new ShobdoLocalClient({ baseUrl: "http://127.0.0.1:8080" });\nconst wavBuf = await client.speakWav("আমি বাংলায় গান গাই।", "bd_female");\nconst bangla = await client.runSense("ami banglay gan gai", "<bn>");\n```',
        "", "### Docker & OpenAI-Compatible Local HTTP Server", "", "```bash",
        '# Launch the local non-root container (loopback 127.0.0.1:8080, read-only /models)\ndocker compose up --build\n# Or start directly with Python:\nshobdo serve --models-dir web/models --host 127.0.0.1 --port 8080\n\n# Health check & OpenAI-compatible TTS (/v1/audio/speech) + ASR (/v1/audio/transcriptions)\ncurl -s http://127.0.0.1:8080/v1/health\ncurl -s http://127.0.0.1:8080/v1/audio/speech \\\n  -H "Content-Type: application/json" \\\n  -d \'{"input":"আমি বাংলায় গান গাই।","voice":"bd_female"}\' \\\n  --output speech.wav\ncurl -s -X POST http://127.0.0.1:8080/v1/audio/transcriptions \\\n  -H "Content-Type: application/octet-stream" \\\n  -H "X-Shobdo-Language: bn" \\\n  --data-binary @speech.wav\n```',
        "", "---", "", "## 3. Cryptographic SHA-256 & Universal ONNX Artifact Table", "",
        "Verify every downloaded file with `sha256sum -c SHA256SUMS.txt`:", "",
        "| Filename | Family (Type) | Exact Bytes | Size | Graph Ops (`ConvInt / NBits / SGM`) | Full SHA-256 Digest |",
        "| :--- | :--- | ---: | ---: | :---: | :--- |", *sha_rows, "", "---", "",
        "## 4. Red-Team Audit, Quantization Fidelity & Clean-Room Provenance", "",
        f"- **10-Category Adversarial Bangla Red-Team Suite (`results/telemetry/redteam_audit_v1.json`):** **`{am['redteam_cases_passed']}/{am['redteam_cases_total']}`** cases passed (**`{am['redteam_pass_rate_pct']:.1f}%`** across `{am['redteam_categories_passed']}/{am['redteam_categories_total']}` categories, mode `{am['redteam_mode']}`, **`{am['redteam_advisories_count']}` advisories**).",
        f"- **Matched FP32-vs-INT8 Statistical Audit (`results/telemetry/statistical_audit_v1.json`):** Across **`{am['quant_matched_tasks']}` matched tasks**, exact permutation **`p = {am['quant_perm_p_value']:.4f}`**, mean INT8 - FP32 delta **`{am['quant_mean_delta_pp']:+.3f} pp`** (95% bootstrap CI `[{am['quant_ci_low_pp']:+.3f}, {am['quant_ci_high_pp']:+.3f}] pp`), worst-case drift **`{am['quant_max_abs_drift_pp']:.2f} pp <= 0.50 pp`**.",
        f"- **{am['autoresearch_total_experiments']}-Experiment AutoResearch Provenance (`autoresearch/results.tsv`):** **`{am['autoresearch_total_experiments']}` fixed-budget experiments** (`{am['autoresearch_keep']} KEEP`, `{am['autoresearch_discard']} DISCARD`, `{am['autoresearch_baseline']} BASELINE`, `{am['autoresearch_crash']} CRASH`; `{am['autoresearch_gpu_hours']:.3f}` GPU-hours), producing the shipped frontiers including Ear `{em['revision']}` (`{em['experiment_id']}`) and Read `{rm['revision']}` (`{rm['experiment_id']}`).",
        f"- **Clean-Room SPDX Provenance (`data/provenance_registry.json`):** Strict allowlist ({spdx_str}) covering **`{provenance_summary['datasets_count']}` verified datasets**, **`{provenance_summary['models_count']}` verified base/teacher/eval models**, and **`{provenance_summary['fonts_count']}` OFL font pack**, with **`{provenance_summary['blocked_sources_count']}` blocked non-commercial / copyleft sources** and **`{sm['leakage_violations'] + em['leakage_violations']}` data leakage violations**.",
        "", "---", "", "## 5. Citation", "",
        f"```bibtex\n@software{{karim2026shobdo,\n  author = {{Karim, Muhib}},\n  title = {{Shobdo: Compact Open-Source Bangla Speech and Script Intelligence on the Edge}},\n  year = {{2026}},\n  license = {{Apache-2.0}},\n  url = {{{GITHUB_REPO_URL}}}\n}}\n```\n",
    ]
    rendered = "\n".join(body)
    if "\u2014" in rendered or "/home/" in rendered or "/Users/" in rendered:
        raise ValueError("Generated HF model card violates hygiene invariants (em-dash or absolute path)")
    return rendered


def build_hf_config(*, inputs: dict[str, Any], verified: dict[str, Any], provenance_summary: dict[str, Any], live_metrics: dict[str, Any]) -> dict[str, Any]:
    summ, em, rm, sm, vm, am = verified["summary"], live_metrics["ear"], live_metrics["read"], live_metrics["sense"], live_metrics["voice"], live_metrics["audit"]
    opsets = sorted({int(v) for r in verified["onnx_shards"] for v in r["opsets"].values() if int(v) > 0})
    return {
        "model_type": "shobdo-multimodal-onnx",
        "architectures": ["ShobdoVoiceV2SourceFilter", "ShobdoSenseV2LoopedSeq2Seq", "ShobdoEarFC22StreamingFastConformer", "ShobdoReadV21DBNetSVTR"],
        "repo_id": HF_REPO_ID, "package_version": inputs["package_version"], "release_tag": verified["release_tag"],
        "schema_version": verified["schema_version"], "license": verified["license"], "languages": ["bn", "en"], "library_name": "onnx", "pipeline_tag": "audio-to-audio",
        "runtime": {"onnx_opset": opsets[0] if len(opsets) == 1 else opsets, "recommended_edge_threads": 1, "max_file_bytes": verified["max_file_bytes"], "all_under_30mb": summ["all_under_30mb"], "zero_conv_integer": summ["zero_conv_integer"], "zero_matmul_nbits": summ["zero_matmul_nbits"], "zero_sgm_nodes": summ["zero_sgm_nodes"], "total_graph_ops": summ["total_graph_ops"], "total_quant_ops": summ["total_quant_ops"]},
        "modalities": {
            "voice": {"variants": ["v2-lite-int8", "v2-pro-int8"], "sample_rate_hz": 24000, "voices": ["in_female", "in_male", "bd_female", "bd_male"], "metrics": vm},
            "sense": {"variants": ["v2-pure-int8", "default"], "modes": ["<bn>", "<mix>", "<dialect>", "<fix>", "<roman>", "<norm>", "<g2p>", "<en>", "<register>", "<punct>"], "metrics": sm},
            "ear": {"variants": ["fc22-int8"], "revision": em["revision"], "experiment_id": em["experiment_id"], "sample_rate_hz": 16000, "chunk_ms": 320, "optional_lm": verified["optional_ear_lm"]["filename"] if verified["optional_ear_lm"] else None, "metrics": em},
            "read": {"variants": ["v1-int8", "default"], "revision": rm["revision"], "experiment_id": rm["experiment_id"], "metrics": rm},
        },
        "audit": am,
        "provenance": {k: provenance_summary[k] for k in ("allowed_spdx", "datasets_count", "models_count", "fonts_count", "blocked_sources_count")} | {"leakage_violations": int(sm["leakage_violations"] + em["leakage_violations"])},
        "artifacts": {**{k: summ[k] for k in ("onnx_shards_count", "required_sidecars_count", "optional_ear_lm_present", "total_onnx_bytes", "total_onnx_mb", "max_shard_bytes", "max_shard_mb")}, "manifest_file": "manifest.v2.json", "checksums_file": "SHA256SUMS.txt", "card_file": "README.md"},
    }


def _link_or_copy(src: Path, dst: Path, *, force_copy: bool = False) -> str:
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


def export_hf_directory(*, out_dir: Path, inputs: dict[str, Any], verified: dict[str, Any], card_text: str, config_obj: dict[str, Any], force_copy: bool = False, include_legacy: bool = False) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    mdir: Path = inputs["models_dir"]
    (out_dir / "README.md").write_text(card_text, encoding="utf-8")
    (out_dir / "config.json").write_text(strict_json_dumps(config_obj, indent=2) + "\n", encoding="utf-8")
    if inputs["manifest_path"].resolve() != (manifest_dst := out_dir / "manifest.v2.json").resolve():
        shutil.copy2(inputs["manifest_path"], manifest_dst)
    recs = [*verified["onnx_shards"], *verified["sidecars"], *([verified["optional_ear_lm"]] if verified["optional_ear_lm"] is not None else []), *(verified["legacy_present"] if include_legacy else [])]
    link_modes = {r["filename"]: _link_or_copy(mdir / r["filename"], out_dir / r["filename"], force_copy=force_copy) for r in recs}
    exported = ["README.md", "config.json", "manifest.v2.json", *(r["filename"] for r in recs)]
    sha_lines, exp_bytes = [], 0
    for fn in exported:
        fp = out_dir / fn
        fb = int(fp.stat().st_size)
        if fn.endswith(".onnx") and fb >= MAX_EDGE_FILE_BYTES:
            raise ValueError(f"Exported ONNX {fn} exceeds {MAX_EDGE_FILE_BYTES} bytes")
        exp_bytes += fb
        sha_lines.append(f"{sha256_file(fp)}  {fn}")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    return {"out_dir": str(out_dir), "files_exported": len(exported) + 1, "checksummed_files": len(exported), "total_exported_bytes": exp_bytes, "total_exported_mb": round(exp_bytes / 1_000_000.0, 2), "link_modes": link_modes}


def run_release_pack(*, repo_root: Path = REPO_ROOT, models_dir: Path | None = None, card_path: Path | None = None, write_card: bool = False, check: bool = False, out_dir: Path | None = None, dry_run: bool = False, force_copy: bool = False, include_legacy: bool = False) -> dict[str, Any]:
    inputs = load_release_inputs(repo_root, models_dir=models_dir)
    verified = verify_release_artifacts(inputs)
    prov_sum, live_m = extract_clean_room_provenance(inputs["provenance"]), extract_live_metrics(inputs["telemetry"])
    card_text = render_hf_model_card(inputs=inputs, verified=verified, provenance_summary=prov_sum, live_metrics=live_m)
    config_obj = build_hf_config(inputs=inputs, verified=verified, provenance_summary=prov_sum, live_metrics=live_m)
    rcard = card_path if card_path is not None else (repo_root / "docs" / "HF_MODEL_HUB_CARD.md")
    cb = card_text.encode("utf-8")
    res: dict[str, Any] = {
        "ok": True, "package_version": inputs["package_version"], "release_tag": verified["release_tag"], "schema_version": verified["schema_version"],
        "license": verified["license"], "dry_run": bool(dry_run), "card_sha256": sha256_bytes(cb), "card_bytes": len(cb), "artifacts_summary": verified["summary"],
        "provenance_summary": {"allowed_spdx": prov_sum["allowed_spdx"], "hf_datasets_count": len(prov_sum["hf_dataset_ids"]), "datasets_count": prov_sum["datasets_count"], "blocked_sources_count": prov_sum["blocked_sources_count"]},
    }
    if dry_run:
        return res
    if write_card:
        rcard.parent.mkdir(parents=True, exist_ok=True)
        rcard.write_text(card_text, encoding="utf-8")
        res["card_written"] = True
    if check:
        if not rcard.is_file():
            raise FileNotFoundError(f"Missing Hugging Face model card at {rcard}; run with --write-card first")
        if (eb := rcard.read_bytes()) != cb:
            raise ValueError(f"Drift detected in {rcard.name}: disk sha256={sha256_bytes(eb)} != generated sha256={sha256_bytes(cb)}. Re-run: python3 scripts/export_hf_release_pack.py --write-card")
        res["card_check_passed"] = True
    if out_dir is not None:
        res["export"] = export_hf_directory(out_dir=out_dir, inputs=inputs, verified=verified, card_text=card_text, config_obj=config_obj, force_copy=force_copy, include_legacy=include_legacy)
    return res


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pure-Python Hugging Face Model Hub release packager & verifier for Shobdo.")
    for flag, kw in (
        ("--write-card", {"action": "store_true"}), ("--check", {"action": "store_true"}),
        ("--out-dir", {"type": Path, "default": None}), ("--dry-run", {"action": "store_true"}),
        ("--repo-root", {"type": Path, "default": REPO_ROOT}), ("--models-dir", {"type": Path, "default": None}),
        ("--card-path", {"type": Path, "default": None}), ("--copy", {"action": "store_true"}), ("--include-legacy", {"action": "store_true"}),
    ):
        p.add_argument(flag, **kw)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if not (args.write_card or args.check or args.out_dir is not None or args.dry_run):
        parser.error("Specify at least one mode: --write-card, --check, --out-dir <dir>, or --dry-run")
    if args.dry_run and (args.write_card or args.out_dir is not None):
        parser.error("--dry-run cannot be combined with --write-card or --out-dir")
    try:
        summary = run_release_pack(
            repo_root=args.repo_root.resolve(), models_dir=args.models_dir.resolve() if args.models_dir else None,
            card_path=args.card_path.resolve() if args.card_path else None, write_card=args.write_card, check=args.check,
            out_dir=args.out_dir.resolve() if args.out_dir else None, dry_run=args.dry_run, force_copy=args.copy, include_legacy=args.include_legacy,
        )
    except Exception as exc:
        print(strict_json_dumps({"ok": False, "error": str(exc)}, indent=2), file=sys.stderr)
        return 1
    print(strict_json_dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
