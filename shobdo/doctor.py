"""Shobdo production diagnostics (`doctor`), standardized benchmark (`bench`), and live demo (`demo`)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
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
V1_REGISTRY_TARGETS: tuple[tuple[str, str], ...] = (("voice", "v2-lite-int8"), ("voice", "v2-pro-int8"), ("sense", "v2-pure-int8"), ("ear", "fc22-int8"), ("read", "default"))
V2_OPTIONAL_REGISTRY_TARGETS: tuple[tuple[str, str], ...] = (
    ("pulse", "v1-int8"), ("embed", "v1-int8"), ("guard", "v1-int8"),
    ("clear", "v1-int8"), ("echo", "v1-int8"), ("bridge", "v1-int8"),
    ("vibe", "v1-int8"), ("rank", "v1-int8"),
)
V1_ONNX_SHARDS: tuple[str, ...] = (
    "shobdo-voice-v2-lite-int8.onnx", "shobdo-voice-v2-pro-int8.onnx",
    "shobdo-sense-encoder-int8.onnx", "shobdo-sense-decoder-int8.onnx",
    "shobdo-ear-fc22-int8.onnx", "shobdo-read-det-int8.onnx", "shobdo-read-rec-int8.onnx",
)
V1_METADATA_FILES: tuple[str, ...] = (
    "shobdo-voice-v2-lite-int8.json", "shobdo-voice-v2-pro-int8.json",
    "shobdo-sense-tokenizer.json", "shobdo-sense-meta.json", "shobdo-ear-meta.json", "shobdo-read-meta.json",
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
    "বাংলাদেশ", "বিজ্ঞান", "স্বাধীন", "লক্ষ্মী", "আহ্বান", "পঞ্চম", "বিশ্ববিদ্যালয়", "অনুষ্ঠান",
    "অধ্যাপক", "সংস্কৃতি", "প্রকৃতি", "ব্যাকরণ", "সম্মান", "আত্মীয়", "কণ্ঠস্বর", "উচ্চারণ",
    "সন্ধ্যার", "অন্ধকার", "বিদ্যুৎ", "তৎসম", "চট্টগ্রাম", "সিলেট", "রাজশাহী", "খুলনা",
    "বরিশাল", "রংপুর", "ময়মনসিংহ", "কক্সবাজার", "সুন্দরবন", "পদ্মা", "মেঘনা", "যমুনা",
    "ছোট", "বড়", "ভালো", "কেন", "এখন", "একটা", "নদী", "আকাশ",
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
        return {"installed": False, "version": None, **({"providers": []} if include_providers else {})}
    ver = getattr(mod, "__version__", None)
    info: dict[str, Any] = {"installed": True, "version": str(ver) if ver is not None else "unknown"}
    if include_providers:
        getter = getattr(mod, "get_available_providers", None)
        try:
            info["providers"] = [str(p) for p in (list(getter()) if callable(getter) else [])]
        except Exception:
            info["providers"] = []
    return info


def _inspect_environment() -> dict[str, Any]:
    return {
        "shobdo_version": __version__,
        "model_schema_version": __model_schema_version__,
        "python": {"version": platform.python_version(), "implementation": platform.python_implementation(),
                   "executable": sys.executable, "supported": sys.version_info >= (3, 10)},
        "system": {"platform": platform.platform(), "os": platform.system(),
                   "arch": platform.machine(), "cpu_count": int(os.cpu_count() or 1)},
        "runtimes": {
            "onnxruntime": _probe_module("onnxruntime", include_providers=True),
            "numpy": _probe_module("numpy"), "pillow": _probe_module("PIL"),
            "soundfile": _probe_module("soundfile"), "onnx": _probe_module("onnx"),
        },
    }


def resolve_models_dir(models_dir: str | Path | None = None) -> tuple[Path, str]:
    """Resolve local models directory from explicit path, web/models, or ModelHub cache."""
    if models_dir is not None:
        return Path(models_dir).expanduser().resolve(), "explicit"
    repo_web = Path(__file__).resolve().parents[1] / "web" / "models"
    for cand, tag in ((Path.cwd() / "web" / "models", "cwd_web_models"), (repo_web, "repo_web_models"), (DEFAULT_CACHE_DIR, "hub_cache")):
        if cand.is_dir() and ((cand / "manifest.v2.json").is_file() or any(cand.glob("shobdo-*.onnx"))):
            return cand.resolve(), tag
    return (repo_web.resolve(), "repo_web_models") if repo_web.is_dir() else (DEFAULT_CACHE_DIR.resolve(), "hub_cache")


def _load_registry_targets(targets: Sequence[tuple[str, str]]) -> tuple[list[dict[str, Any]], int]:
    reg = json.loads(DEFAULT_REGISTRY_PATH.read_text(encoding="utf-8"))
    max_file_bytes = int(reg.get("max_file_bytes", MAX_FILE_BYTES))
    families = reg.get("families", {})
    by_filename: dict[str, dict[str, Any]] = {}
    for family, variant in targets:
        for fobj in families.get(family, {}).get(variant, {}).get("files", []):
            fname = str(fobj["file"])
            if fname not in by_filename:
                by_filename[fname] = {
                    "file": fname, "kind": "onnx" if fname.endswith(".onnx") else "metadata",
                    "family": family, "variant": variant,
                    "expected_bytes": int(fobj["bytes"]), "expected_sha256": str(fobj["sha256"]).strip().lower(),
                }
    return list(by_filename.values()), max_file_bytes


def _load_expected_v1_catalog() -> tuple[list[dict[str, Any]], int]:
    entries, max_file_bytes = _load_registry_targets(V1_REGISTRY_TARGETS)
    by_filename = {rec["file"]: rec for rec in entries}
    known = set((*V1_ONNX_SHARDS, *V1_METADATA_FILES))
    ordered = [by_filename[f] for f in (*V1_ONNX_SHARDS, *V1_METADATA_FILES) if f in by_filename]
    ordered.extend(rec for f, rec in by_filename.items() if f not in known)
    return ordered, max_file_bytes


def _load_optional_v2_catalog() -> list[dict[str, Any]]:
    entries, _ = _load_registry_targets(V2_OPTIONAL_REGISTRY_TARGETS)
    return entries


def _check_manifest_parity(models_dir: Path, catalog: Sequence[dict[str, Any]]) -> dict[str, Any]:
    manifest_path = models_dir / "manifest.v2.json"
    if not manifest_path.is_file():
        return {"present": False, "path": str(manifest_path), "valid_json": None, "parity_ok": None, "drifts": []}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"present": True, "path": str(manifest_path), "valid_json": False, "parity_ok": False, "drifts": [f"manifest.v2.json JSON parse error: {exc}"]}
    manifest_files: dict[str, dict[str, Any]] = {}
    for fam in (manifest.get("families") or {}).values():
        if not isinstance(fam, dict): continue
        for var_obj in fam.values():
            if not isinstance(var_obj, dict): continue
            for fobj in var_obj.get("files", []):
                if fname := str(fobj.get("filename") or fobj.get("file") or ""):
                    manifest_files[fname] = fobj
    drifts: list[str] = []
    for spec in catalog:
        fname = spec["file"]
        if (m_entry := manifest_files.get(fname)) is None:
            drifts.append(f"manifest.v2.json missing {fname}"); continue
        if (mb := int(m_entry.get("bytes", -1))) != spec["expected_bytes"]:
            drifts.append(f"{fname}: manifest bytes={mb} != registry bytes={spec['expected_bytes']}")
        if str(m_entry.get("sha256", "")).strip().lower() != spec["expected_sha256"]:
            drifts.append(f"{fname}: manifest sha256 mismatch with registry.v2.json")
    return {"present": True, "path": str(manifest_path), "valid_json": True, "parity_ok": not drifts, "drifts": drifts}


def _run_probe(name: str, fn: Callable[[], tuple[bool, str]]) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        ok, detail = fn()
        status = "pass" if ok else "fail"
    except Exception as exc:
        status, detail = "fail", f"error: {exc}"
    return {"name": name, "status": status, "elapsed_ms": _safe_round((time.perf_counter() - t0) * 1000.0, 3), "detail": detail}


def _run_sanity_probes() -> list[dict[str, Any]]:
    def _p_norm():
        from shobdo_norm import normalize_text
        out = normalize_text("৳২৫,০০০ এবং ডা. করিম ৫ম তলায় থাকেন।")
        ok = bool(out) and all(k in out for k in ("পঁচিশ হাজার", "ডাক্তার", "পঞ্চম"))
        return ok, f"expanded currency/title/ordinal ({len(out)} chars)" if ok else f"unexpected output: {out!r}"

    def _p_phon():
        from shobdo_voice.text import word_to_phonemes
        ph_b, wt_b, unk_b = word_to_phonemes("বিজ্ঞান", rules="v2", schema=2)
        ph_s, wt_s, unk_s = word_to_phonemes("স্বাধীন", rules="v2", schema=2)
        ok = bool(ph_b) and len(ph_b) == len(wt_b) and not unk_b and "g" in ph_b and bool(ph_s) and len(ph_s) == len(wt_s) and not unk_s
        return ok, f"বিজ্ঞান=/{' '.join(ph_b)}/, স্বাধীন=/{' '.join(ph_s)}/" if ok else "phonology invariant failed"

    def _p_ssml():
        from shobdo_voice.ssml import parse_ssml
        segs = parse_ssml("নরমাল <prosody rate='1.1' pitch='+2st'><emphasis>বাংলা</emphasis></prosody><break time='250ms'/><phoneme ph='a f S o s'>আফশোস</phoneme>")
        ok = len(segs) == 4 and abs(segs[1].rate - 1.1) < 1e-6 and abs(segs[1].pitch_st - 2.0) < 1e-6 and segs[1].emphasis is True and segs[2].break_ms == 250 and segs[3].phonemes == ("a", "f", "S", "o", "s")
        return ok, f"parsed {len(segs)} SSML-Lite segments (prosody/emphasis/break/phoneme)" if ok else "SSML AST mismatch"

    def _p_asr():
        from shobdo.pipeline import CalibratedRepairGuard
        g = CalibratedRepairGuard.for_asr()
        d1 = g.evaluate_rewrite("আমি বাংলায় গান গাই", "আমি বাংলায় গান গাই।", confidence=0.72)
        d2 = g.evaluate_rewrite("আমি বাংলায় গান গাই", "আমি বাংলায় গান গান গান গান গাই", confidence=0.72)
        ok = d1.accepted is True and d2.accepted is False and d2.reason == "degenerate_repetition" and g.should_route("আমি বাংলায় গান গাই।", confidence=0.95) is False
        return ok, f"accept={d1.reason}, reject={d2.reason}, hi-conf-bypass=ok" if ok else "ASR guard check failed"

    def _p_ocr():
        from shobdo.pipeline import CalibratedRepairGuard
        g = CalibratedRepairGuard.for_ocr()
        d1 = g.evaluate_rewrite("বাংলাদেস সুন্দর", "বাংলাদেশ সুন্দর", confidence=0.80)
        d2 = g.evaluate_rewrite("বাংলাদেশ সুন্দর", "Bangladesh sundor", confidence=0.80)
        ok = d1.accepted is True and d2.accepted is False and d2.reason == "spurious_script_switch" and g.should_route("\u09bfবাংলা", confidence=0.99) is True
        return ok, f"accept={d1.reason}, reject={d2.reason}, bad-nfc-route=ok" if ok else "OCR guard check failed"

    return [_run_probe(n, fn) for n, fn in (
        ("shobdo_norm.normalize_text", _p_norm),
        ("shobdo_voice.text.word_to_phonemes", _p_phon),
        ("shobdo_voice.ssml.parse_ssml", _p_ssml),
        ("CalibratedRepairGuard.for_asr", _p_asr),
        ("CalibratedRepairGuard.for_ocr", _p_ocr),
    )]


def _onnx_placeholder(backend: Any, *, zero_ci: bool | None = None, onnx_ok: bool | None = None, err: str | None = None) -> dict[str, Any]:
    return {"parser_backend": backend, "ir_version": None, "op_count": None, "unique_op_types": None,
            "parameter_count": None, "conv_integer_count": None, "zero_conv_integer": zero_ci,
            "quant_ops": None, "onnx_ok": onnx_ok, "onnx_error": err}


def _audit_artifact_spec(
    spec: dict[str, Any], resolved_dir: Path, *, max_file_bytes: int, verify_sha256: bool,
    check_onnx_ops: bool, audit_fn: Callable[..., dict[str, Any]] | None,
) -> dict[str, Any]:
    fname, kind = spec["file"], spec["kind"]
    fpath = resolved_dir / fname
    exists = fpath.is_file()
    act_b = int(fpath.stat().st_size) if exists else None
    size_ok = (act_b == spec["expected_bytes"]) if exists else False
    under_30mb = (act_b is not None and act_b < max_file_bytes) if exists else False
    act_sha = sha256_file(fpath) if (exists and verify_sha256) else None
    sha_ok, sha_st = ((None, "skipped") if not verify_sha256 else ((act_sha == spec["expected_sha256"], "pass" if act_sha == spec["expected_sha256"] else "fail"))) if exists else (False, "missing")
    rec: dict[str, Any] = {
        "file": fname, "kind": kind, "family": spec["family"], "variant": spec["variant"], "path": str(fpath),
        "exists": exists, "expected_bytes": spec["expected_bytes"], "actual_bytes": act_b,
        "size_mb": _safe_round(act_b / 1e6, 2) if act_b is not None else None, "size_ok": size_ok,
        "under_30mb": under_30mb, "expected_sha256": spec["expected_sha256"],
        "actual_sha256": act_sha, "sha256_ok": sha_ok, "sha256_status": sha_st,
    }
    if kind == "onnx":
        if exists and check_onnx_ops and audit_fn is not None:
            try:
                an = audit_fn(fpath, max_edge_bytes=max_file_bytes)
                op_c, ci_c, zci = int(an["op_count"]), int(an["conv_integer_count"]), bool(an["zero_conv_integer"])
                rec.update({"parser_backend": str(an["parser_backend"]), "ir_version": int(an["ir_version"]), "op_count": op_c,
                            "unique_op_types": int(an["unique_op_types"]), "parameter_count": int(an["parameter_count"]),
                            "conv_integer_count": ci_c, "zero_conv_integer": zci,
                            "quant_ops": int(an["quant_op_counts"]["total_quant_ops"]),
                            "onnx_ok": bool(zci and an["under_30mb"] and op_c > 0), "onnx_error": None})
            except Exception as exc:
                rec.update(_onnx_placeholder("error", zero_ci=False, onnx_ok=False, err=str(exc)))
        elif exists:
            rec.update(_onnx_placeholder("skipped"))
        else:
            rec.update(_onnx_placeholder(None, zero_ci=False, onnx_ok=False, err="missing"))
    else:
        if exists:
            try:
                json.loads(fpath.read_text(encoding="utf-8")); rec.update({"json_valid": True, "json_error": None})
            except Exception as exc:
                rec.update({"json_valid": False, "json_error": str(exc)})
        else:
            rec.update({"json_valid": False, "json_error": "missing"})
    if not exists:
        rec["status"] = "missing"
    else:
        failed = (not size_ok) or (not under_30mb) or (sha_st == "fail") or (kind == "onnx" and check_onnx_ops and not rec.get("onnx_ok")) or (kind == "metadata" and not rec.get("json_valid"))
        rec["status"] = "fail" if failed else "pass"
    return rec


def _summarize_artifacts(artifacts: Sequence[dict[str, Any]]) -> tuple[dict[str, Any], bool]:
    onnx_recs = [a for a in artifacts if a["kind"] == "onnx"]
    meta_recs = [a for a in artifacts if a["kind"] == "metadata"]
    onnx_pres = sum(1 for a in onnx_recs if a["exists"])
    meta_pres = sum(1 for a in meta_recs if a["exists"])
    tot_bytes = sum(int(a["actual_bytes"]) for a in onnx_recs if a["actual_bytes"] is not None)
    all_present = (onnx_pres == len(onnx_recs)) and (meta_pres == len(meta_recs))
    summary = {
        "onnx_total": len(onnx_recs), "onnx_present": onnx_pres,
        "onnx_passed": sum(1 for a in onnx_recs if a["status"] == "pass"),
        "onnx_sha256_passed": sum(1 for a in onnx_recs if a["sha256_ok"] is True),
        "onnx_under_30mb_passed": sum(1 for a in onnx_recs if a["under_30mb"] is True),
        "onnx_zero_conv_integer_passed": sum(1 for a in onnx_recs if a["zero_conv_integer"] is True),
        "metadata_total": len(meta_recs), "metadata_present": meta_pres,
        "metadata_passed": sum(1 for a in meta_recs if a["status"] == "pass"),
        "total_onnx_bytes": tot_bytes, "total_onnx_mb": _safe_round(tot_bytes / 1e6, 2),
    }
    return summary, all_present


def run_doctor(
    models_dir: str | Path | None = None, *, verify_sha256: bool = True, check_onnx_ops: bool = True, json_output: bool = False,
) -> dict[str, Any]:
    """Inspect runtime environment, verify core v1 + optional Modalities #5-#12 ONNX shards + metadata, and run zero-dep probes."""
    t_start = time.perf_counter()
    env = _inspect_environment()
    resolved_dir, dir_source = resolve_models_dir(models_dir)
    explicit_missing = (models_dir is not None) and (not resolved_dir.is_dir())
    catalog, max_file_bytes = _load_expected_v1_catalog()
    optional_catalog = _load_optional_v2_catalog()
    manifest_info = _check_manifest_parity(resolved_dir, [*catalog, *optional_catalog])
    audit_fn = __import__("shobdo_interp.cross_modal", fromlist=["audit_onnx_graph_anatomy"]).audit_onnx_graph_anatomy if check_onnx_ops else None

    artifacts, missing_bundles, corrupted_files = [], [], []
    for spec in catalog:
        rec = _audit_artifact_spec(
            spec, resolved_dir, max_file_bytes=max_file_bytes, verify_sha256=verify_sha256,
            check_onnx_ops=check_onnx_ops, audit_fn=audit_fn,
        )
        if rec["status"] == "missing":
            if (bid := f"{spec['family']}:{spec['variant']}") not in missing_bundles:
                missing_bundles.append(bid)
        elif rec["status"] == "fail":
            corrupted_files.append(spec["file"])
        artifacts.append(rec)

    opt_artifacts: list[dict[str, Any]] = []
    for spec in optional_catalog:
        rec = _audit_artifact_spec(
            spec, resolved_dir, max_file_bytes=max_file_bytes, verify_sha256=verify_sha256,
            check_onnx_ops=check_onnx_ops, audit_fn=audit_fn,
        )
        if rec["status"] == "fail":
            corrupted_files.append(spec["file"])
        opt_artifacts.append(rec)

    probes = _run_sanity_probes()
    core_summary, all_present = _summarize_artifacts(artifacts)
    opt_summary, opt_all_present = _summarize_artifacts(opt_artifacts)
    probes_ok = sum(1 for p in probes if p["status"] == "pass")
    has_err = explicit_missing or bool(corrupted_files) or (manifest_info["parity_ok"] is False) or (probes_ok != len(probes))
    ort_ok, np_ok, pil_ok = bool(env["runtimes"]["onnxruntime"]["installed"]), bool(env["runtimes"]["numpy"]["installed"]), bool(env["runtimes"]["pillow"]["installed"])
    onnx_ready = ort_ok and np_ok and all_present and (not has_err)

    hints: list[str] = []
    if explicit_missing: hints.append(f"Models directory does not exist: {resolved_dir}. Pass a valid --models-dir or fetch models with `shobdo models --fetch voice:v2-lite-int8`.")
    if corrupted_files: hints.append(f"Integrity check failed for {', '.join(corrupted_files)}. Re-fetch verified bundles via `shobdo models --fetch <family:variant>` or restore from official release.")
    if manifest_info["parity_ok"] is False: hints.append("manifest.v2.json disagrees with shobdo/registry.v2.json. Re-sync model manifest before deployment.")
    if probes_ok != len(probes): hints.append(f"Deterministic probe failure ({', '.join(p['name'] for p in probes if p['status'] != 'pass')}). Reinstall shobdo or verify package integrity.")
    if missing_bundles and not explicit_missing: hints.append(f"Missing model bundle(s): {', '.join(missing_bundles)}. Download verified artifacts via `shobdo models --fetch {missing_bundles[0]}`.")
    if not ort_ok or not np_ok: hints.append("Install ONNX Runtime and NumPy for local neural inference: `pip install onnxruntime numpy` (or `pip install 'shobdo[onnx]'`).")
    if not pil_ok: hints.append("Install Pillow for Shobdo Read OCR image decoding: `pip install Pillow` (or `pip install 'shobdo[ocr]'`).")

    return {
        "schema_version": 1, "status": "error" if has_err else ("healthy" if (onnx_ready and pil_ok) else "degraded"),
        "integrity_ok": not has_err, "all_models_present": all_present, "onnx_inference_ready": onnx_ready,
        "json_output": bool(json_output), "elapsed_ms": _safe_round((time.perf_counter() - t_start) * 1000.0, 2),
        **env, "models_dir": str(resolved_dir), "models_dir_source": dir_source,
        "verify_sha256": bool(verify_sha256), "check_onnx_ops": bool(check_onnx_ops),
        "max_file_bytes": max_file_bytes, "manifest": manifest_info,
        "summary": {
            **core_summary,
            "probes_total": len(probes), "probes_passed": probes_ok,
        },
        "artifacts": artifacts,
        "optional_modalities": {
            "families": [fam for fam, _ in V2_OPTIONAL_REGISTRY_TARGETS],
            "all_present": opt_all_present,
            "summary": opt_summary,
            "artifacts": opt_artifacts,
        },
        "probes": probes, "hints": hints,
    }


def _render_ascii_table(headers: Sequence[str], rows: Sequence[Sequence[str]], alignments: Sequence[str] | None = None) -> str:
    cols = len(headers)
    widths = [max([len(str(headers[i])), *(len(str(r[i])) for r in rows)]) for i in range(cols)]
    aligns = list(alignments) if alignments is not None else ["<"] * cols
    fmt_row = lambda cells: "|" + "|".join(f" {str(cells[i]):{aligns[i]}{widths[i]}} " for i in range(cols)) + "|"
    border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    return "\n".join([border, fmt_row(headers), border, *(fmt_row(r) for r in rows), border])


def _artifact_table_rows(artifacts: Sequence[dict[str, Any]]) -> list[tuple[str, ...]]:
    art_rows = []
    for a in artifacts:
        ab = a.get("actual_bytes")
        sz = "-" if ab is None else (f"{ab / 1e6:.2f} MB" if ab >= 1_000_000 else f"{ab / 1e3:.2f} KB")
        ops_s = ((f"{a['op_count']} ops / {a.get('conv_integer_count')} ConvInt" if a.get("op_count") is not None else (f"ERR: {str(a['onnx_error'])[:22]}" if a.get("onnx_error") else str(a.get("parser_backend") or "-")))
                 if a["kind"] == "onnx" else ("valid JSON" if a.get("json_valid") else ("bad JSON" if a["exists"] else "-")))
        art_rows.append((a["file"], f"{a['family']}:{a['variant']}", sz, "PASS" if a["under_30mb"] else ("FAIL" if a["exists"] else "-"), str(a["sha256_status"]).upper(), ops_s, str(a["status"]).upper()))
    return art_rows


def format_doctor_report(report: dict[str, Any]) -> str:
    py, si, rt, summ = report["python"], report["system"], report["runtimes"], report["summary"]
    ort_rt = rt["onnxruntime"]
    env_rows = [
        ("Python", f"{py['version']} ({py['implementation']})", "OK" if py["supported"] else "UNSUPPORTED"),
        ("Platform", f"{si['os']} {si['arch']} ({si['cpu_count']} CPUs)", "OK"),
        ("onnxruntime", ort_rt["version"] or "not installed", f"providers: {', '.join(ort_rt.get('providers') or []) or 'none'}" if ort_rt["installed"] else "optional (pip install onnxruntime)"),
        ("numpy", rt["numpy"]["version"] or "not installed", "OK" if rt["numpy"]["installed"] else "optional (pip install numpy)"),
        ("Pillow", rt["pillow"]["version"] or "not installed", "OK" if rt["pillow"]["installed"] else "optional (OCR images)"),
        ("soundfile", rt["soundfile"]["version"] or "not installed", "OK" if rt["soundfile"]["installed"] else "optional (non-WAV audio)"),
        ("onnx", rt["onnx"]["version"] or "not installed", "OK" if rt["onnx"]["installed"] else "pure-Python protobuf parser active"),
    ]
    art_rows = _artifact_table_rows(report["artifacts"])
    lines = [
        f"Shobdo Doctor v{report.get('shobdo_version', __version__)} | Status: {str(report.get('status', 'unknown')).upper()} | Integrity: {'OK' if report.get('integrity_ok') else 'FAIL'} | Elapsed: {report.get('elapsed_ms', 0.0):.1f} ms",
        "", "[Environment & Runtimes]", _render_ascii_table(("Component", "Version / Info", "Status / Notes"), env_rows), "",
        f"[Model Artifacts] dir={report['models_dir']} (source={report['models_dir_source']})",
        _render_ascii_table(("Artifact", "Bundle", "Size", "<30MB", "SHA-256", "Graph / Meta", "Status"), art_rows, alignments=("<", "<", ">", "<", "<", "<", "<")),
        f"Summary: ONNX {summ['onnx_passed']}/{summ['onnx_total']} PASS (SHA-256 {summ['onnx_sha256_passed']}/{summ['onnx_total']}, <30MB {summ['onnx_under_30mb_passed']}/{summ['onnx_total']}, 0 ConvInteger {summ['onnx_zero_conv_integer_passed']}/{summ['onnx_total']}, total {summ['total_onnx_mb']:.2f} MB) | Metadata {summ['metadata_passed']}/{summ['metadata_total']} PASS",
    ]
    if (opt := report.get("optional_modalities")) and opt.get("artifacts"):
        osumm = opt["summary"]
        lines.extend([
            "", "[Optional Frontier Modalities (#5-#12)]",
            _render_ascii_table(("Artifact", "Bundle", "Size", "<30MB", "SHA-256", "Graph / Meta", "Status"), _artifact_table_rows(opt["artifacts"]), alignments=("<", "<", ">", "<", "<", "<", "<")),
            f"Optional Summary: ONNX {osumm['onnx_passed']}/{osumm['onnx_total']} PASS (present {osumm['onnx_present']}/{osumm['onnx_total']}, total {osumm['total_onnx_mb']:.2f} MB) | Metadata {osumm['metadata_passed']}/{osumm['metadata_total']} PASS",
        ])
    lines.extend([
        "", "[Zero-Dep Linguistic & Guardrail Probes]",
        _render_ascii_table(("Probe", "Status", "Time", "Detail"), [(p["name"], str(p["status"]).upper(), f"{p['elapsed_ms']:.2f} ms", str(p["detail"])) for p in report["probes"]], alignments=("<", "<", ">", "<")),
    ])
    if hints := report.get("hints"):
        lines.extend(["", "[Remediation Hints]", *(f"  {i}. {h}" for i, h in enumerate(hints, 1))])
    return "\n".join(lines)


def _normalize_modalities(modalities: Sequence[str] | str) -> tuple[str, ...]:
    raw = [m.strip().lower() for m in (modalities.split(",") if isinstance(modalities, str) else (str(x) for x in modalities)) if m.strip()]
    if not raw: return VALID_MODALITIES
    for m in raw:
        if m not in VALID_MODALITIES: raise ValueError(f"Unknown modality {m!r}; expected subset of {VALID_MODALITIES}")
    return tuple(dict.fromkeys(raw))


def _time_callable(fn: Callable[[], Any], repeats: int) -> tuple[list[float], float, float]:
    fn()
    s = [((time.perf_counter() - t0) * 1000.0) for _ in range(repeats) for t0 in (time.perf_counter(),) if not fn() or True]
    return [_safe_round(x, 3) for x in s], _safe_round(statistics.fmean(s), 3), _safe_round(statistics.median(s), 3)


def _find_voice_onnx(models_dir: Path) -> Path | None:
    return next((p for p in (models_dir / f for f in ("shobdo-voice-v2-lite-int8.onnx", "shobdo-voice-v2-pro-int8.onnx", "shobdo-voice-v0.1.onnx")) if p.is_file() and p.with_suffix(".json").is_file()), None)


def _benchmark_frontends(repeats: int, np_mod: Any | None) -> dict[str, Any]:
    from shobdo.pipeline import CalibratedRepairGuard
    from shobdo_norm import normalize_text
    from shobdo_voice import text as voice_text

    norm_chars = sum(len(s) for s in _BENCH_NORM_CORPUS) * 40
    ns, nm, np50 = _time_callable(lambda: [normalize_text(s) for _ in range(40) for s in _BENCH_NORM_CORPUS], repeats)
    phon_words, wc = len(_BENCH_PHONOLOGY_WORDS) * 10, getattr(voice_text, "_word_cached", None)
    def _run_phon():
        for _ in range(10):
            if wc is not None and callable(getattr(wc, "cache_clear", None)): wc.cache_clear()
            for w in _BENCH_PHONOLOGY_WORDS: voice_text.word_to_phonemes(w, rules="v2", schema=2)
    ps, pm, pp50 = _time_callable(_run_phon, repeats)
    g_asr, g_ocr = CalibratedRepairGuard.for_asr(), CalibratedRepairGuard.for_ocr()
    guard_n = len(_BENCH_GUARD_PAIRS) * 50
    gs, gm, gp50 = _time_callable(lambda: [(g_asr if k == "asr" else g_ocr).evaluate_rewrite(r, c, confidence=cf) for _ in range(50) for r, c, cf, k in _BENCH_GUARD_PAIRS], repeats)

    if np_mod is not None:
        from shobdo_ear.frontend import SR, extract_log_mel
        pcm = (0.25 * np_mod.sin(2.0 * math.pi * 220.0 * (np_mod.arange(int(SR), dtype=np_mod.float32) / float(SR)))).tolist()
        mel_frames = [0]
        def _run_mel(): mel_frames[0] = len(extract_log_mel(pcm)[0])
        ms, mm, mp50 = _time_callable(_run_mel, repeats)
        ear_mel = {"status": "ok", "audio_sec": 1.0, "frames": mel_frames[0], "repeats": repeats, "latencies_ms": ms, "mean_ms": mm, "p50_ms": mp50, "rtf": _safe_round(mm / 1000.0, 4)}
    else:
        ear_mel = {"status": "skipped", "reason": "numpy_not_installed", "audio_sec": None, "frames": None, "repeats": 0, "latencies_ms": [], "mean_ms": None, "p50_ms": None, "rtf": None}
    return {
        "shobdo_norm": {"status": "ok", "repeats": repeats, "chars_per_run": norm_chars, "latencies_ms": ns, "mean_ms": nm, "p50_ms": np50, "chars_per_sec": _safe_round(norm_chars / max(nm / 1000.0, 1e-9), 1)},
        "phonology_v2": {"status": "ok", "repeats": repeats, "words_per_run": phon_words, "latencies_ms": ps, "mean_ms": pm, "p50_ms": pp50, "words_per_sec": _safe_round(phon_words / max(pm / 1000.0, 1e-9), 1)},
        "repair_guard": {"status": "ok", "repeats": repeats, "checks_per_run": guard_n, "latencies_ms": gs, "mean_ms": gm, "p50_ms": gp50, "checks_per_sec": _safe_round(guard_n / max(gm / 1000.0, 1e-9), 1)},
        "ear_mel_frontend": ear_mel,
    }


def _skipped_onnx_entry(reason: str, model: str | None = None) -> dict[str, Any]:
    return {"status": "skipped", "reason": reason, "model": model, "repeats": 0, "latencies_ms": [], "mean_ms": None, "p50_ms": None, "rtf": None}


def run_benchmark(
    models_dir: str | Path | None = None, *, threads: int = 1, repeats: int = 3,
    modalities: Sequence[str] | str = VALID_MODALITIES, json_output: bool = False,
) -> dict[str, Any]:
    eff_t, eff_r, eff_mods = max(1, int(threads)), max(1, int(repeats)), _normalize_modalities(modalities)
    env, (res_dir, dir_src) = _inspect_environment(), resolve_models_dir(models_dir)
    np_mod = __import__("numpy") if env["runtimes"]["numpy"]["installed"] else None
    frontends = _benchmark_frontends(eff_r, np_mod)
    ort_info = env["runtimes"]["onnxruntime"]
    onnx_benchmarks: dict[str, dict[str, Any]] = {}
    if not ort_info["installed"] or np_mod is None:
        ort_st = "not_installed" if not ort_info["installed"] else str(ort_info["version"] or "installed")
        reason = "onnxruntime_not_installed" if not ort_info["installed"] else "numpy_not_installed"
        onnx_benchmarks = {m: _skipped_onnx_entry(reason) for m in eff_mods}
    else:
        ort_st = str(ort_info["version"] or "installed")
        from shobdo import EarONNX, ReadONNX, SenseONNX, VoiceONNX
        for mod in eff_mods:
            mname = None
            try:
                if mod == "voice":
                    if (vp := _find_voice_onnx(res_dir)) is None: onnx_benchmarks[mod] = _skipped_onnx_entry("model_files_missing"); continue
                    mname, eng, dur = vp.name, VoiceONNX(vp, threads=eff_t), [0.0]
                    def _rv(): pcm, sr = eng.speak("আমি বাংলায় গান গাই, বাংলা আমার ভাষা।", voice="female"); dur[0] = len(pcm) / float(sr)
                    lats, mm, p50 = _time_callable(_rv, eff_r)
                    onnx_benchmarks[mod] = {"status": "ok", "model": mname, "repeats": eff_r, "latencies_ms": lats, "mean_ms": mm, "p50_ms": p50, "audio_sec": _safe_round(dur[0], 3), "rtf": _safe_round((mm / 1000.0) / max(dur[0], 1e-9), 4)}
                elif mod == "sense":
                    ep, dp = res_dir / "shobdo-sense-encoder-int8.onnx", res_dir / "shobdo-sense-decoder-int8.onnx"
                    if not all((res_dir / f).is_file() for f in (ep.name, dp.name, "shobdo-sense-meta.json", "shobdo-sense-tokenizer.json")):
                        onnx_benchmarks[mod] = _skipped_onnx_entry("model_files_missing"); continue
                    mname, eng, out = f"{ep.name}+{dp.name}", SenseONNX(res_dir, threads=eff_t), [""]
                    def _rs(): out[0] = eng.run("ami banglay gan gai", mode="<bn>", max_new_tokens=64)
                    lats, mm, p50 = _time_callable(_rs, eff_r)
                    onnx_benchmarks[mod] = {"status": "ok", "model": mname, "repeats": eff_r, "latencies_ms": lats, "mean_ms": mm, "p50_ms": p50, "output_chars": len(out[0]), "rtf": None}
                elif mod == "ear":
                    ep = res_dir / "shobdo-ear-fc22-int8.onnx"
                    if not ep.is_file(): onnx_benchmarks[mod] = _skipped_onnx_entry("model_files_missing"); continue
                    mname, eng, pcm = ep.name, EarONNX(ep, threads=eff_t), [0.0] * 16000
                    lats, mm, p50 = _time_callable(lambda: eng.transcribe(pcm, sample_rate=16000, beam_size=1), eff_r)
                    onnx_benchmarks[mod] = {"status": "ok", "model": mname, "repeats": eff_r, "latencies_ms": lats, "mean_ms": mm, "p50_ms": p50, "audio_sec": 1.0, "rtf": _safe_round(mm / 1000.0, 4)}
                elif mod == "read":
                    dp, rp = res_dir / "shobdo-read-det-int8.onnx", res_dir / "shobdo-read-rec-int8.onnx"
                    if not (dp.is_file() and rp.is_file()): onnx_benchmarks[mod] = _skipped_onnx_entry("model_files_missing"); continue
                    mname = f"{dp.name}+{rp.name}"
                    if not env["runtimes"]["pillow"]["installed"]: onnx_benchmarks[mod] = _skipped_onnx_entry("pillow_not_installed", model=mname); continue
                    from PIL import Image
                    eng, img = ReadONNX(res_dir, threads=eff_t), Image.new("RGB", (320, 64), color=(255, 255, 255))
                    lats, mm, p50 = _time_callable(lambda: eng.read_image(img), eff_r)
                    onnx_benchmarks[mod] = {"status": "ok", "model": mname, "repeats": eff_r, "latencies_ms": lats, "mean_ms": mm, "p50_ms": p50, "rtf": None}
            except Exception as exc:
                onnx_benchmarks[mod] = {**_skipped_onnx_entry("runtime_error", model=mname), "status": "error", "error": str(exc)}

    return {
        "schema_version": 1, "shobdo_version": __version__, "json_output": bool(json_output),
        "threads": eff_t, "repeats": eff_r, "modalities": list(eff_mods),
        "models_dir": str(res_dir), "models_dir_source": dir_src, "python_version": env["python"]["version"],
        "system": env["system"], "onnx_runtime": ort_st, "frontends": frontends, "onnx_benchmarks": onnx_benchmarks,
    }


def format_benchmark_report(report: dict[str, Any]) -> str:
    fe, si = report["frontends"], report["system"]
    fe_rows = [
        ("shobdo_norm (10-stage)", fe["shobdo_norm"]["status"].upper(), f"{fe['shobdo_norm']['p50_ms']:.2f} ms", f"{fe['shobdo_norm']['mean_ms']:.2f} ms", f"{fe['shobdo_norm']['chars_per_sec']:,.1f} chars/s"),
        ("phonology_v2 (uncached)", fe["phonology_v2"]["status"].upper(), f"{fe['phonology_v2']['p50_ms']:.2f} ms", f"{fe['phonology_v2']['mean_ms']:.2f} ms", f"{fe['phonology_v2']['words_per_sec']:,.1f} words/s"),
        ("CalibratedRepairGuard", fe["repair_guard"]["status"].upper(), f"{fe['repair_guard']['p50_ms']:.2f} ms", f"{fe['repair_guard']['mean_ms']:.2f} ms", f"{fe['repair_guard']['checks_per_sec']:,.1f} checks/s"),
        (("ear_mel_frontend (1.0s)", "OK", f"{fe['ear_mel_frontend']['p50_ms']:.2f} ms", f"{fe['ear_mel_frontend']['mean_ms']:.2f} ms", f"RTF {fe['ear_mel_frontend']['rtf']:.4f} ({fe['ear_mel_frontend']['frames']} frames)")
         if fe["ear_mel_frontend"]["status"] == "ok" else ("ear_mel_frontend", "SKIPPED", "-", "-", str(fe["ear_mel_frontend"].get("reason", "skipped")))),
    ]
    onnx_rows = [(mod, str(r.get("status", "skipped")).upper(), f"{r['p50_ms']:.2f} ms" if r.get("p50_ms") is not None else "-",
                  f"{r['mean_ms']:.2f} ms" if r.get("mean_ms") is not None else "-", f"{r['rtf']:.4f}" if r.get("rtf") is not None else "-",
                  str(r.get("model") or r.get("reason") or r.get("error") or "-")) for mod in report["modalities"] for r in (report["onnx_benchmarks"].get(mod, {}),)]
    return "\n".join([
        f"Shobdo Bench v{report.get('shobdo_version', __version__)} | Threads: {report['threads']} | Repeats: {report['repeats']} | ORT: {report['onnx_runtime']} | CPU: {si['cpu_count']} ({si['arch']})",
        "", "[Pure-Python Frontend Throughput]", _render_ascii_table(("Benchmark", "Status", "p50", "Mean", "Throughput / Note"), fe_rows, alignments=("<", "<", ">", ">", "<")),
        "", f"[ONNX Runtime Inference] dir={report['models_dir']}", _render_ascii_table(("Modality", "Status", "p50", "Mean", "RTF", "Model / Note"), onnx_rows, alignments=("<", "<", ">", ">", ">", "<")),
    ])


def run_demo(models_dir: str | Path | None = None, *, text: str = DEFAULT_DEMO_TEXT, json_output: bool = False) -> dict[str, Any]:
    from shobdo.pipeline import CalibratedRepairGuard
    from shobdo_ear import route_to_sense_mode
    from shobdo_norm import normalize_text
    from shobdo_voice.ssml import parse_ssml
    from shobdo_voice.text import trace_text

    env, (res_dir, dir_src) = _inspect_environment(), resolve_models_dir(models_dir)
    norm_out, trace = normalize_text(text), trace_text(text, rules="v2", schema=2, normalize=True)
    word_traces = [{"word": w["word"], "naive": list(w["naive"]), "phonological": list(w["phonological"]), "changed": bool(w["changed"]), "rules": [str(r["detail"]) for r in w["rules"]]} for w in trace["words"]]
    ssml_sample = f"<prosody rate='1.05' pitch='+1st'><emphasis>নমস্কার!</emphasis></prosody><break time='250ms'/> {norm_out} <phoneme ph='a f S o s'>আফশোস</phoneme>"
    ssml_segs = [seg.to_dict() for seg in parse_ssml(ssml_sample)]
    routing = [{"input": s, "dialect_hint": h, "mode": route_to_sense_mode(s, dialect_hint=h)}
               for s, h in ((text, False), ("kal amar office e meeting ache", False), ("আমার office-এ meeting আছে", False), ("আইজকা বাজারে যামু", True), ("আমি বাংলায় গান গাই।", False))]
    g_asr, g_ocr = CalibratedRepairGuard.for_asr(), CalibratedRepairGuard.for_ocr()
    repair_ex = {
        "asr_accept": asdict(g_asr.evaluate_rewrite("আমি বাংলায় গান গাই", "আমি বাংলায় গান গাই।", confidence=0.72)),
        "asr_reject_loop": asdict(g_asr.evaluate_rewrite("আমি বাংলায় গান গাই", "আমি বাংলায় গান গান গান গান গাই", confidence=0.72)),
        "ocr_accept": asdict(g_ocr.evaluate_rewrite("বাংলাদেস সুন্দর", "বাংলাদেশ সুন্দর", confidence=0.80)),
        "ocr_reject_script": asdict(g_ocr.evaluate_rewrite("বাংলাদেশ সুন্দর", "Bangladesh sundor", confidence=0.80)),
        "ocr_bypass": asdict(g_ocr.repair("বাংলাদেশ সুন্দর।", lambda s: s, confidence=0.98)),
    }
    ort_info, np_ok = env["runtimes"]["onnxruntime"], bool(env["runtimes"]["numpy"]["installed"])
    if not ort_info["installed"] or not np_ok:
        onnx_live = {"status": "skipped", "onnx_runtime": str(ort_info["version"]) if ort_info["installed"] else "not_installed",
                     "reason": "numpy_not_installed" if ort_info["installed"] else "onnxruntime_not_installed", "voice": None, "sense": None}
    else:
        from shobdo import SenseONNX, VoiceONNX
        voice_res = sense_res = None
        if (vp := _find_voice_onnx(res_dir)) is not None:
            try:
                t0 = time.perf_counter(); pcm, sr = VoiceONNX(vp, threads=1).speak(text, voice="female")
                voice_res = {"status": "ok", "model": vp.name, "sample_rate": int(sr), "num_samples": int(len(pcm)),
                             "audio_sec": _safe_round(len(pcm) / float(sr), 3), "latency_ms": _safe_round((time.perf_counter() - t0) * 1000.0, 2)}
            except Exception as exc:
                voice_res = {"status": "error", "model": vp.name, "error": str(exc)}
        ep, dp = res_dir / "shobdo-sense-encoder-int8.onnx", res_dir / "shobdo-sense-decoder-int8.onnx"
        if ep.is_file() and dp.is_file() and (res_dir / "shobdo-sense-meta.json").is_file():
            try:
                t0 = time.perf_counter(); sout = SenseONNX(res_dir, threads=1).run("ami banglay gan gai", mode="<bn>", max_new_tokens=64)
                sense_res = {"status": "ok", "model": f"{ep.name}+{dp.name}", "mode": "<bn>", "input": "ami banglay gan gai",
                             "output": sout, "latency_ms": _safe_round((time.perf_counter() - t0) * 1000.0, 2)}
            except Exception as exc:
                sense_res = {"status": "error", "model": ep.name, "error": str(exc)}
        onnx_live = {"status": "ok" if (voice_res or sense_res) else "skipped", "onnx_runtime": str(ort_info["version"]),
                     "reason": None if (voice_res or sense_res) else "model_files_missing", "voice": voice_res, "sense": sense_res}

    return {
        "schema_version": 1, "shobdo_version": __version__, "json_output": bool(json_output),
        "models_dir": str(res_dir), "models_dir_source": dir_src, "input_text": text,
        "normalization": {"input": text, "output": norm_out, "changed": norm_out != text},
        "phonology_v2": {"normalized": trace["normalized"], "symbols": list(trace["symbols"]), "symbol_count": len(trace["symbols"]),
                         "rules_triggered": sum(1 for w in word_traces if w["changed"]), "words": word_traces},
        "ssml_lite": {"input": ssml_sample, "segment_count": len(ssml_segs), "segments": ssml_segs},
        "sense_routing": routing, "repair_guard": repair_ex, "onnx_live": onnx_live,
    }


def format_demo_report(report: dict[str, Any]) -> str:
    norm, ph, ssml, ol = report["normalization"], report["phonology_v2"], report["ssml_lite"], report["onnx_live"]
    lines = [
        f"Shobdo Live Demo v{report.get('shobdo_version', __version__)}", "",
        "[1. 10-Stage Bangla Normalization]", f"  Input : {norm['input']}", f"  Output: {norm['output']}", "",
        f"[2. Phonology v2 Sequence] ({ph['symbol_count']} symbols, {ph['rules_triggered']}/{len(ph['words'])} words transformed)",
        f"  Symbols: {' '.join(ph['symbols'])}",
        *[f"  {'*' if w['changed'] else ' '} {w['word']:<14} naive={' '.join(w['naive']):<18} phon={' '.join(w['phonological']):<18} [{'; '.join(w['rules']) or 'direct'}]" for w in ph["words"]],
        "", f"[3. SSML-Lite Segment AST] ({ssml['segment_count']} segments)",
        *[(f"  {i}. <break time='{s['break_ms']}ms'/>" if s["break_ms"] else
           (f"  {i}. <phoneme ph='{' '.join(s['phonemes'])}'>{s['text']}</phoneme>" if s["phonemes"] else
            f"  {i}. text={s['text']!r} (rate={s['rate']}, pitch={s['pitch_st']:+.1f}st, emphasis={s['emphasis']})"))
          for i, s in enumerate(ssml["segments"], 1)],
        "", "[4. Sense Auto-Mode Routing]",
        _render_ascii_table(("Input", "Dialect Hint", "Routed Mode"), [(r["input"], "yes" if r["dialect_hint"] else "no", r["mode"]) for r in report["sense_routing"]]),
        "", "[5. CalibratedRepairGuard Decisions]",
        _render_ascii_table(("Case", "Decision", "Reason", "Metrics"), [(n, "ACCEPT" if d["accepted"] else ("BYPASS" if d["bypassed"] else "REJECT"), d["reason"], f"edit={d['edit_ratio']:.3f}, len={d['length_ratio']:.3f}") for n, d in report["repair_guard"].items()]),
        "", f"[6. Live ONNX Inference] (onnxruntime={ol['onnx_runtime']}, status={ol['status']})",
    ]
    if ol["status"] == "skipped":
        lines.append(f"  Skipped ({ol['reason']}). Install `pip install onnxruntime numpy` to run live ONNX synthesis.")
    else:
        if v := ol.get("voice"):
            lines.append(f"  Voice ({v['model']}): {v['audio_sec']:.2f}s @ {v['sample_rate']} Hz in {v['latency_ms']:.1f} ms" if v["status"] == "ok" else f"  Voice error: {v.get('error')}")
        if s := ol.get("sense"):
            lines.append(f"  Sense ({s['model']}, {s['mode']}): {s['input']!r} -> {s['output']!r} in {s['latency_ms']:.1f} ms" if s["status"] == "ok" else f"  Sense error: {s.get('error')}")
    return "\n".join(lines)


__all__ = [
    "DEFAULT_DEMO_TEXT", "V1_METADATA_FILES", "V1_ONNX_SHARDS", "V2_OPTIONAL_REGISTRY_TARGETS", "VALID_MODALITIES",
    "format_benchmark_report", "format_demo_report", "format_doctor_report",
    "resolve_models_dir", "run_benchmark", "run_demo", "run_doctor",
]
