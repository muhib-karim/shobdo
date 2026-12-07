"""Shobdo production diagnostics (`doctor`), standardized benchmark (`bench`), and live demo (`demo`).

Zero top-level heavy dependencies: runs cleanly on Python stdlib alone, with lazy optional
detection for `onnxruntime`, `numpy`, `Pillow`, and `soundfile`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
import importlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import sys
import time
from typing import Any

from shobdo._version import __model_schema_version__, __version__
from shobdo.hub import DEFAULT_CACHE_DIR, DEFAULT_REGISTRY_PATH, MAX_FILE_BYTES, sha256_file

DEFAULT_DEMO_TEXT = "বাংলাদেশে ২৫,০০০ টাকা এবং Dr. করিম ৫ম তলায় থাকেন।"

VALID_MODALITIES: tuple[str, ...] = ("voice", "sense", "ear", "read")

V1_REGISTRY_TARGETS: tuple[tuple[str, str], ...] = (
    ("voice", "v2-lite-int8"),
    ("voice", "v2-pro-int8"),
    ("sense", "v2-pure-int8"),
    ("ear", "fc22-int8"),
    ("read", "default"),
)

V1_ONNX_SHARDS: tuple[str, ...] = (
    "shobdo-voice-v2-lite-int8.onnx",
    "shobdo-voice-v2-pro-int8.onnx",
    "shobdo-sense-encoder-int8.onnx",
    "shobdo-sense-decoder-int8.onnx",
    "shobdo-ear-fc22-int8.onnx",
    "shobdo-read-det-int8.onnx",
    "shobdo-read-rec-int8.onnx",
)

V1_METADATA_FILES: tuple[str, ...] = (
    "shobdo-voice-v2-lite-int8.json",
    "shobdo-voice-v2-pro-int8.json",
    "shobdo-sense-tokenizer.json",
    "shobdo-sense-meta.json",
    "shobdo-ear-meta.json",
    "shobdo-read-meta.json",
)

_BENCH_NORM_CORPUS: tuple[str, ...] = (
    "বাংলাদেশে ২৫,০০০ টাকা এবং ডা. করিম ৫ম তলায় থাকেন।",
    "১৫/০৮/২০২৬ তারিখে ঢাকা বিশ্ববিদ্যালয়ের ৭৫% শিক্ষার্থী উপস্থিত ছিলেন।",
    "এই পণ্যের দাম ৳১,৪৫০.৫০ এবং ওজন ২.৫ কেজি।",
    "অধ্যা. রহমান সকাল ১০:৩০ AM এ সেমিনার শুরু করবেন।",
    "বি.দ্র. আগামী ২১শে ফেব্রুয়ারি ২০২৬ সালে অনুষ্ঠানটি হবে।",
    "রাস্তার দৈর্ঘ্য ১২.৫ কি.মি. এবং তাপমাত্রা ৩২°C।",
)

_BENCH_PHONOLOGY_WORDS: tuple[str, ...] = (
    "বাংলাদেশ", "বিজ্ঞান", "স্বাধীন", "লক্ষ্মী", "আহ্বান", "পঞ্চম",
    "বিশ্ববিদ্যালয়", "অনুষ্ঠান", "অধ্যাপক", "সংস্কৃতি", "প্রকৃতি", "ব্যাকরণ",
    "সম্মান", "আত্মীয়", "কণ্ঠস্বর", "উচ্চারণ", "সন্ধ্যার", "অন্ধকার",
    "বিদ্যুৎ", "তৎসম", "চট্টগ্রাম", "সিলেট", "রাজশাহী", "খুলনা",
    "বরিশাল", "রংপুর", "ময়মনসিংহ", "কক্সবাজার", "সুন্দরবন", "পদ্মা",
    "মেঘনা", "যমুনা", "ছোট", "বড়", "ভালো", "কেন",
    "এখন", "একটা", "নদী", "আকাশ",
)

_BENCH_GUARD_PAIRS: tuple[tuple[str, str, float, str], ...] = (
    ("আমি বাংলায় গান গাই", "আমি বাংলায় গান গাই।", 0.72, "asr"),
    ("আমি বাংলায় গান গাই", "আমি বাংলায় গান গান গান গান গাই", 0.72, "asr"),
    ("আজকে ঢাকা যাব", "আজকে ঢাকা যাব", 0.78, "asr"),
    ("বাংলাদেস সুন্দর", "বাংলাদেশ সুন্দর", 0.80, "ocr"),
    ("বাংলাদেশ সুন্দর", "Bangladesh sundor", 0.80, "ocr"),
    ("পঞ্চম শ্রেণির বই", "পঞ্চম শ্রেণির বই।", 0.85, "ocr"),
    ("বাংলা সাহিত্য", "বাংলা সাহিত্য সাহিত্য সাহিত্য সাহিত্য", 0.65, "ocr"),
    ("আমার সোনার বাংলা", "আমার সোনার বাংলা", 0.96, "ocr"),
)


def _safe_round(val: float, digits: int = 3) -> float:
    if not math.isfinite(val):
        raise ValueError(f"Non-finite metric value encountered: {val!r}")
    return round(float(val), digits)


def _probe_module(module_name: str, *, include_providers: bool = False) -> dict[str, Any]:
    try:
        mod = importlib.import_module(module_name)
    except Exception:
        info: dict[str, Any] = {"installed": False, "version": None}
        if include_providers:
            info["providers"] = []
        return info

    ver = getattr(mod, "__version__", None)
    info = {
        "installed": True,
        "version": str(ver) if ver is not None else "unknown",
    }
    if include_providers:
        getter = getattr(mod, "get_available_providers", None)
        try:
            providers = list(getter()) if callable(getter) else []
        except Exception:
            providers = []
        info["providers"] = [str(p) for p in providers]
    return info


def _inspect_environment() -> dict[str, Any]:
    return {
        "shobdo_version": __version__,
        "model_schema_version": __model_schema_version__,
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
            "supported": sys.version_info >= (3, 10),
        },
        "system": {
            "platform": platform.platform(),
            "os": platform.system(),
            "arch": platform.machine(),
            "cpu_count": int(os.cpu_count() or 1),
        },
        "runtimes": {
            "onnxruntime": _probe_module("onnxruntime", include_providers=True),
            "numpy": _probe_module("numpy"),
            "pillow": _probe_module("PIL"),
            "soundfile": _probe_module("soundfile"),
            "onnx": _probe_module("onnx"),
        },
    }


def _has_model_assets(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    if (directory / "manifest.v2.json").is_file():
        return True
    return any(directory.glob("shobdo-*.onnx"))


def resolve_models_dir(models_dir: str | Path | None = None) -> tuple[Path, str]:
    """Resolve local models directory from explicit path, web/models, or ModelHub cache."""
    if models_dir is not None:
        return Path(models_dir).expanduser().resolve(), "explicit"

    cwd_web = Path.cwd() / "web" / "models"
    if _has_model_assets(cwd_web):
        return cwd_web.resolve(), "cwd_web_models"

    repo_web = Path(__file__).resolve().parents[1] / "web" / "models"
    if _has_model_assets(repo_web):
        return repo_web.resolve(), "repo_web_models"

    if _has_model_assets(DEFAULT_CACHE_DIR):
        return DEFAULT_CACHE_DIR.resolve(), "hub_cache"

    if repo_web.is_dir():
        return repo_web.resolve(), "repo_web_models"
    return DEFAULT_CACHE_DIR.resolve(), "hub_cache"


def _load_expected_v1_catalog() -> tuple[list[dict[str, Any]], int]:
    """Load the 7 v1.0.0 ONNX shards + 6 metadata JSON records from shobdo/registry.v2.json."""
    reg = json.loads(DEFAULT_REGISTRY_PATH.read_text(encoding="utf-8"))
    max_file_bytes = int(reg.get("max_file_bytes", MAX_FILE_BYTES))
    families = reg.get("families", {})

    by_filename: dict[str, dict[str, Any]] = {}
    for family, variant in V1_REGISTRY_TARGETS:
        entry = families.get(family, {}).get(variant, {})
        for fobj in entry.get("files", []):
            fname = str(fobj["file"])
            if fname in by_filename:
                continue
            by_filename[fname] = {
                "file": fname,
                "kind": "onnx" if fname.endswith(".onnx") else "metadata",
                "family": family,
                "variant": variant,
                "expected_bytes": int(fobj["bytes"]),
                "expected_sha256": str(fobj["sha256"]).strip().lower(),
            }

    ordered: list[dict[str, Any]] = []
    for fname in (*V1_ONNX_SHARDS, *V1_METADATA_FILES):
        if fname in by_filename:
            ordered.append(by_filename[fname])
    for fname, rec in by_filename.items():
        if fname not in (*V1_ONNX_SHARDS, *V1_METADATA_FILES):
            ordered.append(rec)
    return ordered, max_file_bytes


def _check_manifest_parity(models_dir: Path, catalog: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Cross-check web/models/manifest.v2.json (when present) against shobdo/registry.v2.json."""
    manifest_path = models_dir / "manifest.v2.json"
    if not manifest_path.is_file():
        return {
            "present": False,
            "path": str(manifest_path),
            "valid_json": None,
            "parity_ok": None,
            "drifts": [],
        }

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "present": True,
            "path": str(manifest_path),
            "valid_json": False,
            "parity_ok": False,
            "drifts": [f"manifest.v2.json JSON parse error: {exc}"],
        }

    manifest_files: dict[str, dict[str, Any]] = {}
    for fam in (manifest.get("families") or {}).values():
        if not isinstance(fam, dict):
            continue
        for variant_obj in fam.values():
            if not isinstance(variant_obj, dict):
                continue
            for fobj in variant_obj.get("files", []):
                fname = str(fobj.get("filename") or fobj.get("file") or "")
                if fname:
                    manifest_files[fname] = fobj

    drifts: list[str] = []
    for spec in catalog:
        fname = spec["file"]
        m_entry = manifest_files.get(fname)
        if m_entry is None:
            drifts.append(f"manifest.v2.json missing {fname}")
            continue
        m_bytes = int(m_entry.get("bytes", -1))
        m_sha = str(m_entry.get("sha256", "")).strip().lower()
        if m_bytes != spec["expected_bytes"]:
            drifts.append(f"{fname}: manifest bytes={m_bytes} != registry bytes={spec['expected_bytes']}")
        if m_sha != spec["expected_sha256"]:
            drifts.append(f"{fname}: manifest sha256 mismatch with registry.v2.json")

    return {
        "present": True,
        "path": str(manifest_path),
        "valid_json": True,
        "parity_ok": len(drifts) == 0,
        "drifts": drifts,
    }


def _run_sanity_probes() -> list[dict[str, Any]]:
    """Run zero-dependency deterministic linguistic and guardrail sanity probes."""
    probes: list[dict[str, Any]] = []

    # 1. shobdo_norm.normalize_text
    t0 = time.perf_counter()
    try:
        from shobdo_norm import normalize_text

        norm_in = "৳২৫,০০০ এবং ডা. করিম ৫ম তলায় থাকেন।"
        norm_out = normalize_text(norm_in)
        ok = (
            bool(norm_out)
            and "পঁচিশ হাজার" in norm_out
            and "ডাক্তার" in norm_out
            and "পঞ্চম" in norm_out
        )
        probes.append({
            "name": "shobdo_norm.normalize_text",
            "status": "pass" if ok else "fail",
            "elapsed_ms": _safe_round((time.perf_counter() - t0) * 1000.0, 3),
            "detail": f"expanded currency/title/ordinal ({len(norm_out)} chars)" if ok else f"unexpected output: {norm_out!r}",
        })
    except Exception as exc:
        probes.append({
            "name": "shobdo_norm.normalize_text",
            "status": "fail",
            "elapsed_ms": _safe_round((time.perf_counter() - t0) * 1000.0, 3),
            "detail": f"error: {exc}",
        })

    # 2. shobdo_voice.text.word_to_phonemes
    t0 = time.perf_counter()
    try:
        from shobdo_voice.text import word_to_phonemes

        ph_big, wt_big, unk_big = word_to_phonemes("বিজ্ঞান", rules="v2", schema=2)
        ph_swa, wt_swa, unk_swa = word_to_phonemes("স্বাধীন", rules="v2", schema=2)
        ok = (
            len(ph_big) > 0
            and len(ph_big) == len(wt_big)
            and not unk_big
            and "g" in ph_big
            and len(ph_swa) > 0
            and len(ph_swa) == len(wt_swa)
            and not unk_swa
        )
        probes.append({
            "name": "shobdo_voice.text.word_to_phonemes",
            "status": "pass" if ok else "fail",
            "elapsed_ms": _safe_round((time.perf_counter() - t0) * 1000.0, 3),
            "detail": f"বিজ্ঞান=/{' '.join(ph_big)}/, স্বাধীন=/{' '.join(ph_swa)}/" if ok else "phonology invariant failed",
        })
    except Exception as exc:
        probes.append({
            "name": "shobdo_voice.text.word_to_phonemes",
            "status": "fail",
            "elapsed_ms": _safe_round((time.perf_counter() - t0) * 1000.0, 3),
            "detail": f"error: {exc}",
        })

    # 3. shobdo_voice.ssml.parse_ssml
    t0 = time.perf_counter()
    try:
        from shobdo_voice.ssml import parse_ssml

        ssml_src = (
            "নরমাল <prosody rate='1.1' pitch='+2st'><emphasis>বাংলা</emphasis></prosody>"
            "<break time='250ms'/><phoneme ph='a f S o s'>আফশোস</phoneme>"
        )
        segs = parse_ssml(ssml_src)
        ok = (
            len(segs) == 4
            and abs(segs[1].rate - 1.1) < 1e-6
            and abs(segs[1].pitch_st - 2.0) < 1e-6
            and segs[1].emphasis is True
            and segs[2].break_ms == 250
            and segs[3].phonemes == ("a", "f", "S", "o", "s")
        )
        probes.append({
            "name": "shobdo_voice.ssml.parse_ssml",
            "status": "pass" if ok else "fail",
            "elapsed_ms": _safe_round((time.perf_counter() - t0) * 1000.0, 3),
            "detail": f"parsed {len(segs)} SSML-Lite segments (prosody/emphasis/break/phoneme)" if ok else "SSML AST mismatch",
        })
    except Exception as exc:
        probes.append({
            "name": "shobdo_voice.ssml.parse_ssml",
            "status": "fail",
            "elapsed_ms": _safe_round((time.perf_counter() - t0) * 1000.0, 3),
            "detail": f"error: {exc}",
        })

    # 4. CalibratedRepairGuard.for_asr()
    t0 = time.perf_counter()
    try:
        from shobdo.pipeline import CalibratedRepairGuard

        g_asr = CalibratedRepairGuard.for_asr()
        dec_ok = g_asr.evaluate_rewrite("আমি বাংলায় গান গাই", "আমি বাংলায় গান গাই।", confidence=0.72)
        dec_loop = g_asr.evaluate_rewrite("আমি বাংলায় গান গাই", "আমি বাংলায় গান গান গান গান গাই", confidence=0.72)
        bypass_ok = g_asr.should_route("আমি বাংলায় গান গাই।", confidence=0.95) is False
        ok = (
            dec_ok.accepted is True
            and dec_loop.accepted is False
            and dec_loop.reason == "degenerate_repetition"
            and bypass_ok
        )
        probes.append({
            "name": "CalibratedRepairGuard.for_asr",
            "status": "pass" if ok else "fail",
            "elapsed_ms": _safe_round((time.perf_counter() - t0) * 1000.0, 3),
            "detail": f"accept={dec_ok.reason}, reject={dec_loop.reason}, hi-conf-bypass=ok" if ok else "ASR guard check failed",
        })
    except Exception as exc:
        probes.append({
            "name": "CalibratedRepairGuard.for_asr",
            "status": "fail",
            "elapsed_ms": _safe_round((time.perf_counter() - t0) * 1000.0, 3),
            "detail": f"error: {exc}",
        })

    # 5. CalibratedRepairGuard.for_ocr()
    t0 = time.perf_counter()
    try:
        from shobdo.pipeline import CalibratedRepairGuard

        g_ocr = CalibratedRepairGuard.for_ocr()
        dec_ok = g_ocr.evaluate_rewrite("বাংলাদেস সুন্দর", "বাংলাদেশ সুন্দর", confidence=0.80)
        dec_lat = g_ocr.evaluate_rewrite("বাংলাদেশ সুন্দর", "Bangladesh sundor", confidence=0.80)
        nfc_gate = g_ocr.should_route("\u09bfবাংলা", confidence=0.99) is True
        ok = (
            dec_ok.accepted is True
            and dec_lat.accepted is False
            and dec_lat.reason == "spurious_script_switch"
            and nfc_gate
        )
        probes.append({
            "name": "CalibratedRepairGuard.for_ocr",
            "status": "pass" if ok else "fail",
            "elapsed_ms": _safe_round((time.perf_counter() - t0) * 1000.0, 3),
            "detail": f"accept={dec_ok.reason}, reject={dec_lat.reason}, bad-nfc-route=ok" if ok else "OCR guard check failed",
        })
    except Exception as exc:
        probes.append({
            "name": "CalibratedRepairGuard.for_ocr",
            "status": "fail",
            "elapsed_ms": _safe_round((time.perf_counter() - t0) * 1000.0, 3),
            "detail": f"error: {exc}",
        })

    return probes


def run_doctor(
    models_dir: str | Path | None = None,
    *,
    verify_sha256: bool = True,
    check_onnx_ops: bool = True,
    json_output: bool = False,
) -> dict[str, Any]:
    """Inspect runtime environment, verify all 7 v1.0.0 ONNX shards + metadata, and run zero-dep probes."""
    t_start = time.perf_counter()
    env = _inspect_environment()
    resolved_dir, dir_source = resolve_models_dir(models_dir)
    explicit_missing = (models_dir is not None) and (not resolved_dir.is_dir())

    catalog, max_file_bytes = _load_expected_v1_catalog()
    manifest_info = _check_manifest_parity(resolved_dir, catalog)

    audit_fn = None
    if check_onnx_ops:
        from shobdo_interp.cross_modal import audit_onnx_graph_anatomy

        audit_fn = audit_onnx_graph_anatomy

    artifacts: list[dict[str, Any]] = []
    missing_bundles: list[str] = []
    corrupted_files: list[str] = []

    for spec in catalog:
        fname = spec["file"]
        kind = spec["kind"]
        fpath = resolved_dir / fname
        exists = fpath.is_file()
        actual_bytes = int(fpath.stat().st_size) if exists else None
        size_ok = (actual_bytes == spec["expected_bytes"]) if exists else False
        under_30mb = (actual_bytes < max_file_bytes) if (exists and actual_bytes is not None) else False

        actual_sha: str | None = None
        sha_ok: bool | None
        sha_status: str
        if not exists:
            sha_ok = False
            sha_status = "missing"
        elif verify_sha256:
            actual_sha = sha256_file(fpath)
            sha_ok = actual_sha == spec["expected_sha256"]
            sha_status = "pass" if sha_ok else "fail"
        else:
            sha_ok = None
            sha_status = "skipped"

        rec: dict[str, Any] = {
            "file": fname,
            "kind": kind,
            "family": spec["family"],
            "variant": spec["variant"],
            "path": str(fpath),
            "exists": exists,
            "expected_bytes": spec["expected_bytes"],
            "actual_bytes": actual_bytes,
            "size_mb": _safe_round(actual_bytes / 1e6, 2) if actual_bytes is not None else None,
            "size_ok": size_ok,
            "under_30mb": under_30mb,
            "expected_sha256": spec["expected_sha256"],
            "actual_sha256": actual_sha,
            "sha256_ok": sha_ok,
            "sha256_status": sha_status,
        }

        if kind == "onnx":
            if exists and check_onnx_ops and audit_fn is not None:
                try:
                    anat = audit_fn(fpath, max_edge_bytes=max_file_bytes)
                    op_count = int(anat["op_count"])
                    conv_int = int(anat["conv_integer_count"])
                    zero_ci = bool(anat["zero_conv_integer"])
                    onnx_ok = bool(zero_ci and anat["under_30mb"] and op_count > 0)
                    rec.update({
                        "parser_backend": str(anat["parser_backend"]),
                        "ir_version": int(anat["ir_version"]),
                        "op_count": op_count,
                        "unique_op_types": int(anat["unique_op_types"]),
                        "parameter_count": int(anat["parameter_count"]),
                        "conv_integer_count": conv_int,
                        "zero_conv_integer": zero_ci,
                        "quant_ops": int(anat["quant_op_counts"]["total_quant_ops"]),
                        "onnx_ok": onnx_ok,
                        "onnx_error": None,
                    })
                except Exception as exc:
                    rec.update({
                        "parser_backend": "error",
                        "ir_version": None,
                        "op_count": None,
                        "unique_op_types": None,
                        "parameter_count": None,
                        "conv_integer_count": None,
                        "zero_conv_integer": False,
                        "quant_ops": None,
                        "onnx_ok": False,
                        "onnx_error": str(exc),
                    })
            elif exists:
                rec.update({
                    "parser_backend": "skipped",
                    "ir_version": None,
                    "op_count": None,
                    "unique_op_types": None,
                    "parameter_count": None,
                    "conv_integer_count": None,
                    "zero_conv_integer": None,
                    "quant_ops": None,
                    "onnx_ok": None,
                    "onnx_error": None,
                })
            else:
                rec.update({
                    "parser_backend": None,
                    "ir_version": None,
                    "op_count": None,
                    "unique_op_types": None,
                    "parameter_count": None,
                    "conv_integer_count": None,
                    "zero_conv_integer": False,
                    "quant_ops": None,
                    "onnx_ok": False,
                    "onnx_error": "missing",
                })
        else:
            if exists:
                try:
                    json.loads(fpath.read_text(encoding="utf-8"))
                    rec["json_valid"] = True
                    rec["json_error"] = None
                except Exception as exc:
                    rec["json_valid"] = False
                    rec["json_error"] = str(exc)
            else:
                rec["json_valid"] = False
                rec["json_error"] = "missing"

        # Determine artifact status (fail closed on any integrity violation)
        if not exists:
            rec["status"] = "missing"
            bundle_id = f"{spec['family']}:{spec['variant']}"
            if bundle_id not in missing_bundles:
                missing_bundles.append(bundle_id)
        else:
            failed = (
                (not size_ok)
                or (not under_30mb)
                or (sha_status == "fail")
                or (kind == "onnx" and check_onnx_ops and not rec.get("onnx_ok"))
                or (kind == "metadata" and not rec.get("json_valid"))
            )
            rec["status"] = "fail" if failed else "pass"
            if failed:
                corrupted_files.append(fname)

        artifacts.append(rec)

    probes = _run_sanity_probes()

    onnx_recs = [a for a in artifacts if a["kind"] == "onnx"]
    meta_recs = [a for a in artifacts if a["kind"] == "metadata"]

    onnx_present = sum(1 for a in onnx_recs if a["exists"])
    onnx_passed = sum(1 for a in onnx_recs if a["status"] == "pass")
    onnx_sha_passed = sum(1 for a in onnx_recs if a["sha256_ok"] is True)
    onnx_under_30mb = sum(1 for a in onnx_recs if a["under_30mb"] is True)
    onnx_zero_ci = sum(1 for a in onnx_recs if a["zero_conv_integer"] is True)
    total_onnx_bytes = sum(int(a["actual_bytes"]) for a in onnx_recs if a["actual_bytes"] is not None)

    meta_present = sum(1 for a in meta_recs if a["exists"])
    meta_passed = sum(1 for a in meta_recs if a["status"] == "pass")

    probes_passed = sum(1 for p in probes if p["status"] == "pass")
    all_probes_ok = probes_passed == len(probes)
    manifest_failed = manifest_info["parity_ok"] is False

    has_integrity_error = (
        explicit_missing
        or bool(corrupted_files)
        or manifest_failed
        or (not all_probes_ok)
    )
    all_models_present = (onnx_present == len(onnx_recs)) and (meta_present == len(meta_recs))
    ort_installed = bool(env["runtimes"]["onnxruntime"]["installed"])
    np_installed = bool(env["runtimes"]["numpy"]["installed"])
    pil_installed = bool(env["runtimes"]["pillow"]["installed"])
    onnx_inference_ready = ort_installed and np_installed and all_models_present and (not has_integrity_error)

    hints: list[str] = []
    if explicit_missing:
        hints.append(f"Models directory does not exist: {resolved_dir}. Pass a valid --models-dir or fetch models with `shobdo models --fetch voice:v2-lite-int8`.")
    if corrupted_files:
        hints.append(
            f"Integrity check failed for {', '.join(corrupted_files)}. Re-fetch verified bundles via `shobdo models --fetch <family:variant>` or restore from official release."
        )
    if manifest_failed:
        hints.append("manifest.v2.json disagrees with shobdo/registry.v2.json. Re-sync model manifest before deployment.")
    if not all_probes_ok:
        failed_p = [p["name"] for p in probes if p["status"] != "pass"]
        hints.append(f"Deterministic probe failure ({', '.join(failed_p)}). Reinstall shobdo or verify package integrity.")
    if missing_bundles and not explicit_missing:
        sample_cmd = f"shobdo models --fetch {missing_bundles[0]}"
        hints.append(f"Missing model bundle(s): {', '.join(missing_bundles)}. Download verified artifacts via `{sample_cmd}`.")
    if not ort_installed or not np_installed:
        hints.append("Install ONNX Runtime and NumPy for local neural inference: `pip install onnxruntime numpy` (or `pip install 'shobdo[onnx]'`).")
    if not pil_installed:
        hints.append("Install Pillow for Shobdo Read OCR image decoding: `pip install Pillow` (or `pip install 'shobdo[ocr]'`).")

    if has_integrity_error:
        overall_status = "error"
    elif onnx_inference_ready and pil_installed:
        overall_status = "healthy"
    else:
        overall_status = "degraded"

    return {
        "schema_version": 1,
        "status": overall_status,
        "integrity_ok": not has_integrity_error,
        "all_models_present": all_models_present,
        "onnx_inference_ready": onnx_inference_ready,
        "json_output": bool(json_output),
        "elapsed_ms": _safe_round((time.perf_counter() - t_start) * 1000.0, 2),
        **env,
        "models_dir": str(resolved_dir),
        "models_dir_source": dir_source,
        "verify_sha256": bool(verify_sha256),
        "check_onnx_ops": bool(check_onnx_ops),
        "max_file_bytes": max_file_bytes,
        "manifest": manifest_info,
        "summary": {
            "onnx_total": len(onnx_recs),
            "onnx_present": onnx_present,
            "onnx_passed": onnx_passed,
            "onnx_sha256_passed": onnx_sha_passed,
            "onnx_under_30mb_passed": onnx_under_30mb,
            "onnx_zero_conv_integer_passed": onnx_zero_ci,
            "metadata_total": len(meta_recs),
            "metadata_present": meta_present,
            "metadata_passed": meta_passed,
            "total_onnx_bytes": total_onnx_bytes,
            "total_onnx_mb": _safe_round(total_onnx_bytes / 1e6, 2),
            "probes_total": len(probes),
            "probes_passed": probes_passed,
        },
        "artifacts": artifacts,
        "probes": probes,
        "hints": hints,
    }


def _render_ascii_table(headers: Sequence[str], rows: Sequence[Sequence[str]], alignments: Sequence[str] | None = None) -> str:
    cols = len(headers)
    widths = [len(str(h)) for h in headers]
    for row in rows:
        for i in range(cols):
            widths[i] = max(widths[i], len(str(row[i])))
    aligns = list(alignments) if alignments is not None else ["<"] * cols

    def _fmt_row(cells: Sequence[str]) -> str:
        parts = [f" {str(cells[i]):{aligns[i]}{widths[i]}} " for i in range(cols)]
        return "|" + "|".join(parts) + "|"

    border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    lines = [border, _fmt_row(headers), border]
    for row in rows:
        lines.append(_fmt_row(row))
    lines.append(border)
    return "\n".join(lines)


def format_doctor_report(report: dict[str, Any]) -> str:
    """Format a run_doctor() report as a clean ASCII diagnostic table."""
    lines: list[str] = []
    status_tag = str(report.get("status", "unknown")).upper()
    lines.append(
        f"Shobdo Doctor v{report.get('shobdo_version', __version__)} | "
        f"Status: {status_tag} | Integrity: {'OK' if report.get('integrity_ok') else 'FAIL'} | "
        f"Elapsed: {report.get('elapsed_ms', 0.0):.1f} ms"
    )
    lines.append("")

    py = report["python"]
    sys_info = report["system"]
    rt = report["runtimes"]
    ort_rt = rt["onnxruntime"]
    ort_providers = ", ".join(ort_rt.get("providers") or []) or "none"
    env_rows = [
        ("Python", f"{py['version']} ({py['implementation']})", "OK" if py["supported"] else "UNSUPPORTED"),
        ("Platform", f"{sys_info['os']} {sys_info['arch']} ({sys_info['cpu_count']} CPUs)", "OK"),
        ("onnxruntime", ort_rt["version"] or "not installed", f"providers: {ort_providers}" if ort_rt["installed"] else "optional (pip install onnxruntime)"),
        ("numpy", rt["numpy"]["version"] or "not installed", "OK" if rt["numpy"]["installed"] else "optional (pip install numpy)"),
        ("Pillow", rt["pillow"]["version"] or "not installed", "OK" if rt["pillow"]["installed"] else "optional (OCR images)"),
        ("soundfile", rt["soundfile"]["version"] or "not installed", "OK" if rt["soundfile"]["installed"] else "optional (non-WAV audio)"),
        ("onnx", rt["onnx"]["version"] or "not installed", "OK" if rt["onnx"]["installed"] else "pure-Python protobuf parser active"),
    ]
    lines.append("[Environment & Runtimes]")
    lines.append(_render_ascii_table(("Component", "Version / Info", "Status / Notes"), env_rows))
    lines.append("")

    summ = report["summary"]
    lines.append(f"[Model Artifacts] dir={report['models_dir']} (source={report['models_dir_source']})")
    art_rows: list[tuple[str, ...]] = []
    for a in report["artifacts"]:
        ab = a.get("actual_bytes")
        if ab is None:
            size_s = "-"
        elif ab >= 1_000_000:
            size_s = f"{ab / 1e6:.2f} MB"
        else:
            size_s = f"{ab / 1e3:.2f} KB"
        gate_s = "PASS" if a["under_30mb"] else ("FAIL" if a["exists"] else "-")
        sha_s = str(a["sha256_status"]).upper()
        if a["kind"] == "onnx":
            if a.get("op_count") is not None:
                ci_cnt = a.get("conv_integer_count")
                ops_s = f"{a['op_count']} ops / {ci_cnt} ConvInt"
            elif a.get("onnx_error"):
                ops_s = f"ERR: {str(a['onnx_error'])[:22]}"
            else:
                ops_s = str(a.get("parser_backend") or "-")
        else:
            ops_s = "valid JSON" if a.get("json_valid") else ("bad JSON" if a["exists"] else "-")
        art_rows.append((
            a["file"],
            f"{a['family']}:{a['variant']}",
            size_s,
            gate_s,
            sha_s,
            ops_s,
            str(a["status"]).upper(),
        ))
    lines.append(
        _render_ascii_table(
            ("Artifact", "Bundle", "Size", "<30MB", "SHA-256", "Graph / Meta", "Status"),
            art_rows,
            alignments=("<", "<", ">", "<", "<", "<", "<"),
        )
    )
    lines.append(
        f"Summary: ONNX {summ['onnx_passed']}/{summ['onnx_total']} PASS "
        f"(SHA-256 {summ['onnx_sha256_passed']}/{summ['onnx_total']}, "
        f"<30MB {summ['onnx_under_30mb_passed']}/{summ['onnx_total']}, "
        f"0 ConvInteger {summ['onnx_zero_conv_integer_passed']}/{summ['onnx_total']}, "
        f"total {summ['total_onnx_mb']:.2f} MB) | "
        f"Metadata {summ['metadata_passed']}/{summ['metadata_total']} PASS"
    )
    lines.append("")

    lines.append("[Zero-Dep Linguistic & Guardrail Probes]")
    probe_rows = [
        (p["name"], str(p["status"]).upper(), f"{p['elapsed_ms']:.2f} ms", str(p["detail"]))
        for p in report["probes"]
    ]
    lines.append(_render_ascii_table(("Probe", "Status", "Time", "Detail"), probe_rows, alignments=("<", "<", ">", "<")))

    hints = report.get("hints") or []
    if hints:
        lines.append("")
        lines.append("[Remediation Hints]")
        for idx, hint in enumerate(hints, 1):
            lines.append(f"  {idx}. {hint}")

    return "\n".join(lines)


def _normalize_modalities(modalities: Sequence[str] | str) -> tuple[str, ...]:
    if isinstance(modalities, str):
        raw = [m.strip().lower() for m in modalities.split(",") if m.strip()]
    else:
        raw = [str(m).strip().lower() for m in modalities if str(m).strip()]
    if not raw:
        return VALID_MODALITIES
    out: list[str] = []
    for m in raw:
        if m not in VALID_MODALITIES:
            raise ValueError(f"Unknown modality {m!r}; expected subset of {VALID_MODALITIES}")
        if m not in out:
            out.append(m)
    return tuple(out)


def _time_callable(fn, repeats: int) -> tuple[list[float], float, float]:
    fn()  # warmup
    samples_ms: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
    mean_ms = statistics.fmean(samples_ms)
    p50_ms = statistics.median(samples_ms)
    return [_safe_round(x, 3) for x in samples_ms], _safe_round(mean_ms, 3), _safe_round(p50_ms, 3)


def _benchmark_frontends(repeats: int, np_mod: Any | None) -> dict[str, Any]:
    from shobdo.pipeline import CalibratedRepairGuard
    from shobdo_norm import normalize_text
    from shobdo_voice import text as voice_text

    # 1. shobdo_norm throughput (chars/s)
    norm_loops = 40
    norm_chars_per_run = sum(len(s) for s in _BENCH_NORM_CORPUS) * norm_loops

    def _run_norm() -> None:
        for _ in range(norm_loops):
            for sent in _BENCH_NORM_CORPUS:
                normalize_text(sent)

    norm_samples, norm_mean, norm_p50 = _time_callable(_run_norm, repeats)
    norm_cps = norm_chars_per_run / max(norm_mean / 1000.0, 1e-9)

    # 2. Phonology v2 uncached throughput (words/s)
    phon_loops = 10
    phon_words_per_run = len(_BENCH_PHONOLOGY_WORDS) * phon_loops
    word_cached = getattr(voice_text, "_word_cached", None)

    def _run_phon() -> None:
        for _ in range(phon_loops):
            if word_cached is not None and callable(getattr(word_cached, "cache_clear", None)):
                word_cached.cache_clear()
            for w in _BENCH_PHONOLOGY_WORDS:
                voice_text.word_to_phonemes(w, rules="v2", schema=2)

    phon_samples, phon_mean, phon_p50 = _time_callable(_run_phon, repeats)
    phon_wps = phon_words_per_run / max(phon_mean / 1000.0, 1e-9)

    # 3. CalibratedRepairGuard throughput (checks/s)
    g_asr = CalibratedRepairGuard.for_asr()
    g_ocr = CalibratedRepairGuard.for_ocr()
    guard_loops = 50
    guard_checks_per_run = len(_BENCH_GUARD_PAIRS) * guard_loops

    def _run_guard() -> None:
        for _ in range(guard_loops):
            for raw, cand, conf, kind in _BENCH_GUARD_PAIRS:
                guard = g_asr if kind == "asr" else g_ocr
                guard.evaluate_rewrite(raw, cand, confidence=conf)

    guard_samples, guard_mean, guard_p50 = _time_callable(_run_guard, repeats)
    guard_cps = guard_checks_per_run / max(guard_mean / 1000.0, 1e-9)

    # 4. Ear log-mel extraction (when numpy is installed)
    if np_mod is not None:
        from shobdo_ear.frontend import SR, extract_log_mel

        audio_sec = 1.0
        n_samples = int(SR * audio_sec)
        t_axis = np_mod.arange(n_samples, dtype=np_mod.float32) / float(SR)
        pcm = (0.25 * np_mod.sin(2.0 * math.pi * 220.0 * t_axis)).tolist()
        mel_frames_count = 0

        def _run_mel() -> None:
            nonlocal mel_frames_count
            frames, _ = extract_log_mel(pcm)
            mel_frames_count = len(frames)

        mel_samples, mel_mean, mel_p50 = _time_callable(_run_mel, repeats)
        mel_rtf = (mel_mean / 1000.0) / audio_sec
        ear_mel_bench: dict[str, Any] = {
            "status": "ok",
            "audio_sec": audio_sec,
            "frames": mel_frames_count,
            "repeats": repeats,
            "latencies_ms": mel_samples,
            "mean_ms": mel_mean,
            "p50_ms": mel_p50,
            "rtf": _safe_round(mel_rtf, 4),
        }
    else:
        ear_mel_bench = {
            "status": "skipped",
            "reason": "numpy_not_installed",
            "audio_sec": None,
            "frames": None,
            "repeats": 0,
            "latencies_ms": [],
            "mean_ms": None,
            "p50_ms": None,
            "rtf": None,
        }

    return {
        "shobdo_norm": {
            "status": "ok",
            "repeats": repeats,
            "chars_per_run": norm_chars_per_run,
            "latencies_ms": norm_samples,
            "mean_ms": norm_mean,
            "p50_ms": norm_p50,
            "chars_per_sec": _safe_round(norm_cps, 1),
        },
        "phonology_v2": {
            "status": "ok",
            "repeats": repeats,
            "words_per_run": phon_words_per_run,
            "latencies_ms": phon_samples,
            "mean_ms": phon_mean,
            "p50_ms": phon_p50,
            "words_per_sec": _safe_round(phon_wps, 1),
        },
        "repair_guard": {
            "status": "ok",
            "repeats": repeats,
            "checks_per_run": guard_checks_per_run,
            "latencies_ms": guard_samples,
            "mean_ms": guard_mean,
            "p50_ms": guard_p50,
            "checks_per_sec": _safe_round(guard_cps, 1),
        },
        "ear_mel_frontend": ear_mel_bench,
    }


def _skipped_onnx_entry(reason: str, model: str | None = None) -> dict[str, Any]:
    return {
        "status": "skipped",
        "reason": reason,
        "model": model,
        "repeats": 0,
        "latencies_ms": [],
        "mean_ms": None,
        "p50_ms": None,
        "rtf": None,
    }


def run_benchmark(
    models_dir: str | Path | None = None,
    *,
    threads: int = 1,
    repeats: int = 3,
    modalities: Sequence[str] | str = VALID_MODALITIES,
    json_output: bool = False,
) -> dict[str, Any]:
    """Run deterministic pure-Python frontend benchmarks and optional live ONNX Runtime benchmarks."""
    eff_threads = max(1, int(threads))
    eff_repeats = max(1, int(repeats))
    eff_modalities = _normalize_modalities(modalities)

    env = _inspect_environment()
    resolved_dir, dir_source = resolve_models_dir(models_dir)

    np_mod = None
    if env["runtimes"]["numpy"]["installed"]:
        import numpy as _np

        np_mod = _np

    frontends = _benchmark_frontends(eff_repeats, np_mod)

    ort_info = env["runtimes"]["onnxruntime"]
    onnx_benchmarks: dict[str, dict[str, Any]] = {}

    if not ort_info["installed"]:
        onnx_runtime_status = "not_installed"
        for mod in eff_modalities:
            onnx_benchmarks[mod] = _skipped_onnx_entry("onnxruntime_not_installed")
    elif np_mod is None:
        onnx_runtime_status = str(ort_info["version"] or "installed")
        for mod in eff_modalities:
            onnx_benchmarks[mod] = _skipped_onnx_entry("numpy_not_installed")
    else:
        onnx_runtime_status = str(ort_info["version"] or "installed")
        from shobdo import EarONNX, ReadONNX, SenseONNX, VoiceONNX

        for mod in eff_modalities:
            if mod == "voice":
                candidates = (
                    resolved_dir / "shobdo-voice-v2-lite-int8.onnx",
                    resolved_dir / "shobdo-voice-v2-pro-int8.onnx",
                    resolved_dir / "shobdo-voice-v0.1.onnx",
                )
                vpath = next((p for p in candidates if p.is_file() and p.with_suffix(".json").is_file()), None)
                if vpath is None:
                    onnx_benchmarks[mod] = _skipped_onnx_entry("model_files_missing")
                    continue
                try:
                    eng = VoiceONNX(vpath, threads=eff_threads)
                    sample_text = "আমি বাংলায় গান গাই, বাংলা আমার ভাষা।"
                    last_dur = 0.0

                    def _run_voice() -> None:
                        nonlocal last_dur
                        pcm, sr = eng.speak(sample_text, voice="female")
                        last_dur = len(pcm) / float(sr)

                    lats, mean_ms, p50_ms = _time_callable(_run_voice, eff_repeats)
                    rtf = (mean_ms / 1000.0) / max(last_dur, 1e-9)
                    onnx_benchmarks[mod] = {
                        "status": "ok",
                        "model": vpath.name,
                        "repeats": eff_repeats,
                        "latencies_ms": lats,
                        "mean_ms": mean_ms,
                        "p50_ms": p50_ms,
                        "audio_sec": _safe_round(last_dur, 3),
                        "rtf": _safe_round(rtf, 4),
                    }
                except Exception as exc:
                    onnx_benchmarks[mod] = {
                        **_skipped_onnx_entry("runtime_error", model=vpath.name),
                        "status": "error",
                        "error": str(exc),
                    }

            elif mod == "sense":
                enc_p = resolved_dir / "shobdo-sense-encoder-int8.onnx"
                dec_p = resolved_dir / "shobdo-sense-decoder-int8.onnx"
                meta_p = resolved_dir / "shobdo-sense-meta.json"
                tok_p = resolved_dir / "shobdo-sense-tokenizer.json"
                if not (enc_p.is_file() and dec_p.is_file() and meta_p.is_file() and tok_p.is_file()):
                    onnx_benchmarks[mod] = _skipped_onnx_entry("model_files_missing")
                    continue
                try:
                    eng = SenseONNX(resolved_dir, threads=eff_threads)
                    sample_in = "ami banglay gan gai"
                    last_out = ""

                    def _run_sense() -> None:
                        nonlocal last_out
                        last_out = eng.run(sample_in, mode="<bn>", max_new_tokens=64)

                    lats, mean_ms, p50_ms = _time_callable(_run_sense, eff_repeats)
                    onnx_benchmarks[mod] = {
                        "status": "ok",
                        "model": f"{enc_p.name}+{dec_p.name}",
                        "repeats": eff_repeats,
                        "latencies_ms": lats,
                        "mean_ms": mean_ms,
                        "p50_ms": p50_ms,
                        "output_chars": len(last_out),
                        "rtf": None,
                    }
                except Exception as exc:
                    onnx_benchmarks[mod] = {
                        **_skipped_onnx_entry("runtime_error", model=enc_p.name),
                        "status": "error",
                        "error": str(exc),
                    }

            elif mod == "ear":
                epath = resolved_dir / "shobdo-ear-fc22-int8.onnx"
                if not epath.is_file():
                    onnx_benchmarks[mod] = _skipped_onnx_entry("model_files_missing")
                    continue
                try:
                    eng = EarONNX(epath, threads=eff_threads)
                    audio_sec = 1.0
                    pcm = [0.0] * int(16000 * audio_sec)

                    def _run_ear() -> None:
                        eng.transcribe(pcm, sample_rate=16000, beam_size=1)

                    lats, mean_ms, p50_ms = _time_callable(_run_ear, eff_repeats)
                    rtf = (mean_ms / 1000.0) / audio_sec
                    onnx_benchmarks[mod] = {
                        "status": "ok",
                        "model": epath.name,
                        "repeats": eff_repeats,
                        "latencies_ms": lats,
                        "mean_ms": mean_ms,
                        "p50_ms": p50_ms,
                        "audio_sec": audio_sec,
                        "rtf": _safe_round(rtf, 4),
                    }
                except Exception as exc:
                    onnx_benchmarks[mod] = {
                        **_skipped_onnx_entry("runtime_error", model=epath.name),
                        "status": "error",
                        "error": str(exc),
                    }

            elif mod == "read":
                det_p = resolved_dir / "shobdo-read-det-int8.onnx"
                rec_p = resolved_dir / "shobdo-read-rec-int8.onnx"
                if not (det_p.is_file() and rec_p.is_file()):
                    onnx_benchmarks[mod] = _skipped_onnx_entry("model_files_missing")
                    continue
                if not env["runtimes"]["pillow"]["installed"]:
                    onnx_benchmarks[mod] = _skipped_onnx_entry("pillow_not_installed", model=f"{det_p.name}+{rec_p.name}")
                    continue
                try:
                    from PIL import Image

                    eng = ReadONNX(resolved_dir, threads=eff_threads)
                    img = Image.new("RGB", (320, 64), color=(255, 255, 255))

                    def _run_read() -> None:
                        eng.read_image(img)

                    lats, mean_ms, p50_ms = _time_callable(_run_read, eff_repeats)
                    onnx_benchmarks[mod] = {
                        "status": "ok",
                        "model": f"{det_p.name}+{rec_p.name}",
                        "repeats": eff_repeats,
                        "latencies_ms": lats,
                        "mean_ms": mean_ms,
                        "p50_ms": p50_ms,
                        "rtf": None,
                    }
                except Exception as exc:
                    onnx_benchmarks[mod] = {
                        **_skipped_onnx_entry("runtime_error", model=det_p.name),
                        "status": "error",
                        "error": str(exc),
                    }

    return {
        "schema_version": 1,
        "shobdo_version": __version__,
        "json_output": bool(json_output),
        "threads": eff_threads,
        "repeats": eff_repeats,
        "modalities": list(eff_modalities),
        "models_dir": str(resolved_dir),
        "models_dir_source": dir_source,
        "python_version": env["python"]["version"],
        "system": env["system"],
        "onnx_runtime": onnx_runtime_status,
        "frontends": frontends,
        "onnx_benchmarks": onnx_benchmarks,
    }


def format_benchmark_report(report: dict[str, Any]) -> str:
    """Format a run_benchmark() report as ASCII tables."""
    lines: list[str] = []
    sys_info = report["system"]
    lines.append(
        f"Shobdo Bench v{report.get('shobdo_version', __version__)} | "
        f"Threads: {report['threads']} | Repeats: {report['repeats']} | "
        f"ORT: {report['onnx_runtime']} | CPU: {sys_info['cpu_count']} ({sys_info['arch']})"
    )
    lines.append("")

    fe = report["frontends"]
    fe_rows = [
        (
            "shobdo_norm (10-stage)",
            fe["shobdo_norm"]["status"].upper(),
            f"{fe['shobdo_norm']['p50_ms']:.2f} ms",
            f"{fe['shobdo_norm']['mean_ms']:.2f} ms",
            f"{fe['shobdo_norm']['chars_per_sec']:,.1f} chars/s",
        ),
        (
            "phonology_v2 (uncached)",
            fe["phonology_v2"]["status"].upper(),
            f"{fe['phonology_v2']['p50_ms']:.2f} ms",
            f"{fe['phonology_v2']['mean_ms']:.2f} ms",
            f"{fe['phonology_v2']['words_per_sec']:,.1f} words/s",
        ),
        (
            "CalibratedRepairGuard",
            fe["repair_guard"]["status"].upper(),
            f"{fe['repair_guard']['p50_ms']:.2f} ms",
            f"{fe['repair_guard']['mean_ms']:.2f} ms",
            f"{fe['repair_guard']['checks_per_sec']:,.1f} checks/s",
        ),
    ]
    mel = fe["ear_mel_frontend"]
    if mel["status"] == "ok":
        fe_rows.append((
            "ear_mel_frontend (1.0s)",
            "OK",
            f"{mel['p50_ms']:.2f} ms",
            f"{mel['mean_ms']:.2f} ms",
            f"RTF {mel['rtf']:.4f} ({mel['frames']} frames)",
        ))
    else:
        fe_rows.append((
            "ear_mel_frontend",
            "SKIPPED",
            "-",
            "-",
            str(mel.get("reason", "skipped")),
        ))

    lines.append("[Pure-Python Frontend Throughput]")
    lines.append(
        _render_ascii_table(
            ("Benchmark", "Status", "p50", "Mean", "Throughput / Note"),
            fe_rows,
            alignments=("<", "<", ">", ">", "<"),
        )
    )
    lines.append("")

    onnx_rows: list[tuple[str, ...]] = []
    for mod in report["modalities"]:
        rec = report["onnx_benchmarks"].get(mod, {})
        st = str(rec.get("status", "skipped")).upper()
        p50 = f"{rec['p50_ms']:.2f} ms" if rec.get("p50_ms") is not None else "-"
        mean = f"{rec['mean_ms']:.2f} ms" if rec.get("mean_ms") is not None else "-"
        rtf = f"{rec['rtf']:.4f}" if rec.get("rtf") is not None else "-"
        note = str(rec.get("model") or rec.get("reason") or rec.get("error") or "-")
        onnx_rows.append((mod, st, p50, mean, rtf, note))

    lines.append(f"[ONNX Runtime Inference] dir={report['models_dir']}")
    lines.append(
        _render_ascii_table(
            ("Modality", "Status", "p50", "Mean", "RTF", "Model / Note"),
            onnx_rows,
            alignments=("<", "<", ">", ">", ">", "<"),
        )
    )
    return "\n".join(lines)


def run_demo(
    models_dir: str | Path | None = None,
    *,
    text: str = DEFAULT_DEMO_TEXT,
    json_output: bool = False,
) -> dict[str, Any]:
    """Run an end-to-end deterministic Shobdo demo across all linguistic layers and optional live ONNX."""
    from shobdo.pipeline import CalibratedRepairGuard
    from shobdo_ear import route_to_sense_mode
    from shobdo_norm import normalize_text
    from shobdo_voice.ssml import parse_ssml
    from shobdo_voice.text import trace_text

    env = _inspect_environment()
    resolved_dir, dir_source = resolve_models_dir(models_dir)

    # 1. 10-stage Bangla normalization
    norm_out = normalize_text(text)

    # 2. Phonology v2 IPA / phoneme trace
    trace = trace_text(text, rules="v2", schema=2, normalize=True)
    word_traces = [
        {
            "word": w["word"],
            "naive": list(w["naive"]),
            "phonological": list(w["phonological"]),
            "changed": bool(w["changed"]),
            "rules": [str(r["detail"]) for r in w["rules"]],
        }
        for w in trace["words"]
    ]

    # 3. SSML-Lite segment AST
    ssml_sample = (
        f"<prosody rate='1.05' pitch='+1st'><emphasis>নমস্কার!</emphasis></prosody>"
        f"<break time='250ms'/> {norm_out} "
        f"<phoneme ph='a f S o s'>আফশোস</phoneme>"
    )
    ssml_segments = [seg.to_dict() for seg in parse_ssml(ssml_sample)]

    # 4. Sense mode routing
    routing_inputs: tuple[tuple[str, bool], ...] = (
        (text, False),
        ("kal amar office e meeting ache", False),
        ("আমার office-এ meeting আছে", False),
        ("আইজকা বাজারে যামু", True),
        ("আমি বাংলায় গান গাই।", False),
    )
    sense_routing = [
        {
            "input": sample,
            "dialect_hint": hint,
            "mode": route_to_sense_mode(sample, dialect_hint=hint),
        }
        for sample, hint in routing_inputs
    ]

    # 5. CalibratedRepairGuard accept / reject / bypass examples
    g_asr = CalibratedRepairGuard.for_asr()
    g_ocr = CalibratedRepairGuard.for_ocr()
    repair_examples = {
        "asr_accept": asdict(
            g_asr.evaluate_rewrite("আমি বাংলায় গান গাই", "আমি বাংলায় গান গাই।", confidence=0.72)
        ),
        "asr_reject_loop": asdict(
            g_asr.evaluate_rewrite("আমি বাংলায় গান গাই", "আমি বাংলায় গান গান গান গান গাই", confidence=0.72)
        ),
        "ocr_accept": asdict(
            g_ocr.evaluate_rewrite("বাংলাদেস সুন্দর", "বাংলাদেশ সুন্দর", confidence=0.80)
        ),
        "ocr_reject_script": asdict(
            g_ocr.evaluate_rewrite("বাংলাদেশ সুন্দর", "Bangladesh sundor", confidence=0.80)
        ),
        "ocr_bypass": asdict(
            g_ocr.repair("বাংলাদেশ সুন্দর।", lambda s: s, confidence=0.98)
        ),
    }

    # 6. Optional live ONNX Voice & Sense inference (only when onnxruntime + numpy + models exist)
    ort_info = env["runtimes"]["onnxruntime"]
    np_installed = bool(env["runtimes"]["numpy"]["installed"])
    onnx_live: dict[str, Any]
    if not ort_info["installed"]:
        onnx_live = {
            "status": "skipped",
            "onnx_runtime": "not_installed",
            "reason": "onnxruntime_not_installed",
            "voice": None,
            "sense": None,
        }
    elif not np_installed:
        onnx_live = {
            "status": "skipped",
            "onnx_runtime": str(ort_info["version"]),
            "reason": "numpy_not_installed",
            "voice": None,
            "sense": None,
        }
    else:
        from shobdo import SenseONNX, VoiceONNX

        voice_res: dict[str, Any] | None = None
        sense_res: dict[str, Any] | None = None
        v_cands = (
            resolved_dir / "shobdo-voice-v2-lite-int8.onnx",
            resolved_dir / "shobdo-voice-v2-pro-int8.onnx",
            resolved_dir / "shobdo-voice-v0.1.onnx",
        )
        vpath = next((p for p in v_cands if p.is_file() and p.with_suffix(".json").is_file()), None)
        if vpath is not None:
            try:
                t0 = time.perf_counter()
                pcm, sr = VoiceONNX(vpath, threads=1).speak(text, voice="female")
                dt_ms = (time.perf_counter() - t0) * 1000.0
                dur_s = len(pcm) / float(sr)
                voice_res = {
                    "status": "ok",
                    "model": vpath.name,
                    "sample_rate": int(sr),
                    "num_samples": int(len(pcm)),
                    "audio_sec": _safe_round(dur_s, 3),
                    "latency_ms": _safe_round(dt_ms, 2),
                }
            except Exception as exc:
                voice_res = {"status": "error", "model": vpath.name, "error": str(exc)}

        enc_p = resolved_dir / "shobdo-sense-encoder-int8.onnx"
        dec_p = resolved_dir / "shobdo-sense-decoder-int8.onnx"
        if enc_p.is_file() and dec_p.is_file() and (resolved_dir / "shobdo-sense-meta.json").is_file():
            try:
                t0 = time.perf_counter()
                sense_in = "ami banglay gan gai"
                sense_out = SenseONNX(resolved_dir, threads=1).run(sense_in, mode="<bn>", max_new_tokens=64)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                sense_res = {
                    "status": "ok",
                    "model": f"{enc_p.name}+{dec_p.name}",
                    "mode": "<bn>",
                    "input": sense_in,
                    "output": sense_out,
                    "latency_ms": _safe_round(dt_ms, 2),
                }
            except Exception as exc:
                sense_res = {"status": "error", "model": enc_p.name, "error": str(exc)}

        onnx_live = {
            "status": "ok" if (voice_res or sense_res) else "skipped",
            "onnx_runtime": str(ort_info["version"]),
            "reason": None if (voice_res or sense_res) else "model_files_missing",
            "voice": voice_res,
            "sense": sense_res,
        }

    return {
        "schema_version": 1,
        "shobdo_version": __version__,
        "json_output": bool(json_output),
        "models_dir": str(resolved_dir),
        "models_dir_source": dir_source,
        "input_text": text,
        "normalization": {
            "input": text,
            "output": norm_out,
            "changed": norm_out != text,
        },
        "phonology_v2": {
            "normalized": trace["normalized"],
            "symbols": list(trace["symbols"]),
            "symbol_count": len(trace["symbols"]),
            "rules_triggered": sum(1 for w in word_traces if w["changed"]),
            "words": word_traces,
        },
        "ssml_lite": {
            "input": ssml_sample,
            "segment_count": len(ssml_segments),
            "segments": ssml_segments,
        },
        "sense_routing": sense_routing,
        "repair_guard": repair_examples,
        "onnx_live": onnx_live,
    }


def format_demo_report(report: dict[str, Any]) -> str:
    """Format a run_demo() report for terminal inspection."""
    lines: list[str] = []
    lines.append(f"Shobdo Live Demo v{report.get('shobdo_version', __version__)}")
    lines.append("")

    norm = report["normalization"]
    lines.append("[1. 10-Stage Bangla Normalization]")
    lines.append(f"  Input : {norm['input']}")
    lines.append(f"  Output: {norm['output']}")
    lines.append("")

    ph = report["phonology_v2"]
    lines.append(
        f"[2. Phonology v2 Sequence] ({ph['symbol_count']} symbols, "
        f"{ph['rules_triggered']}/{len(ph['words'])} words transformed)"
    )
    lines.append(f"  Symbols: {' '.join(ph['symbols'])}")
    for w in ph["words"]:
        mark = "*" if w["changed"] else " "
        rules_s = "; ".join(w["rules"]) if w["rules"] else "direct"
        lines.append(
            f"  {mark} {w['word']:<14} naive={' '.join(w['naive']):<18} "
            f"phon={' '.join(w['phonological']):<18} [{rules_s}]"
        )
    lines.append("")

    ssml = report["ssml_lite"]
    lines.append(f"[3. SSML-Lite Segment AST] ({ssml['segment_count']} segments)")
    for idx, seg in enumerate(ssml["segments"], 1):
        if seg["break_ms"]:
            lines.append(f"  {idx}. <break time='{seg['break_ms']}ms'/>")
        elif seg["phonemes"]:
            lines.append(f"  {idx}. <phoneme ph='{' '.join(seg['phonemes'])}'>{seg['text']}</phoneme>")
        else:
            lines.append(
                f"  {idx}. text={seg['text']!r} "
                f"(rate={seg['rate']}, pitch={seg['pitch_st']:+.1f}st, emphasis={seg['emphasis']})"
            )
    lines.append("")

    lines.append("[4. Sense Auto-Mode Routing]")
    route_rows = [
        (r["input"], "yes" if r["dialect_hint"] else "no", r["mode"])
        for r in report["sense_routing"]
    ]
    lines.append(_render_ascii_table(("Input", "Dialect Hint", "Routed Mode"), route_rows))
    lines.append("")

    lines.append("[5. CalibratedRepairGuard Decisions]")
    guard_rows = [
        (
            name,
            "ACCEPT" if dec["accepted"] else ("BYPASS" if dec["bypassed"] else "REJECT"),
            dec["reason"],
            f"edit={dec['edit_ratio']:.3f}, len={dec['length_ratio']:.3f}",
        )
        for name, dec in report["repair_guard"].items()
    ]
    lines.append(_render_ascii_table(("Case", "Decision", "Reason", "Metrics"), guard_rows))
    lines.append("")

    ol = report["onnx_live"]
    lines.append(f"[6. Live ONNX Inference] (onnxruntime={ol['onnx_runtime']}, status={ol['status']})")
    if ol["status"] == "skipped":
        lines.append(f"  Skipped ({ol['reason']}). Install `pip install onnxruntime numpy` to run live ONNX synthesis.")
    else:
        if ol.get("voice"):
            v = ol["voice"]
            if v["status"] == "ok":
                lines.append(
                    f"  Voice ({v['model']}): {v['audio_sec']:.2f}s @ {v['sample_rate']} Hz in {v['latency_ms']:.1f} ms"
                )
            else:
                lines.append(f"  Voice error: {v.get('error')}")
        if ol.get("sense"):
            s = ol["sense"]
            if s["status"] == "ok":
                lines.append(
                    f"  Sense ({s['model']}, {s['mode']}): {s['input']!r} -> {s['output']!r} in {s['latency_ms']:.1f} ms"
                )
            else:
                lines.append(f"  Sense error: {s.get('error')}")

    return "\n".join(lines)


__all__ = [
    "DEFAULT_DEMO_TEXT",
    "V1_METADATA_FILES",
    "V1_ONNX_SHARDS",
    "VALID_MODALITIES",
    "format_benchmark_report",
    "format_demo_report",
    "format_doctor_report",
    "resolve_models_dir",
    "run_benchmark",
    "run_demo",
    "run_doctor",
]
