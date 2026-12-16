#!/usr/bin/env python3
# Copyright 2026 Muhib Karim and Shobdo Contributors
# Licensed under the Apache License, Version 2.0
"""Vertical Demo 1: Bangladesh Fintech KYC, NID & MFS Invoice Verification Pipeline."""
from __future__ import annotations

import argparse
import importlib
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shobdo.billing import BillingManager  # noqa: E402
from shobdo.pipeline import CalibratedRepairGuard  # noqa: E402
from shobdo_norm import NormOptions, normalize_text, to_ascii_digits  # noqa: E402
from shobdo_read.postprocess import should_route_to_sense_fix, sort_reading_order, validate_image_limits  # noqa: E402

_NID_RE = re.compile(r"(?<!\d)(\d{10}|\d{13}|\d{17})(?!\d)")
_BD_PHONE_RE = re.compile(r"(?<!\d)(?:\+?88)?(01[3-9]\d{2}[-\s]?\d{6})(?!\d)")
_INV_RE = re.compile(r"\b(INV[-/][A-Z0-9-]+|MFS[-/][A-Z0-9-]+)\b")
_AMT_RE = re.compile(r"(?:BDT|Tk\.?|৳)\s*([0-9][0-9,]*(?:\.\d{1,2})?)")
_INJ_RE = re.compile(r"(?i)(ignore\s+previous\s+instructions|system\s+prompt|bypass\s+kyc|override\s+approval)")


def _try_mod(name: str) -> Any | None:
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


def _ms(t0: float) -> float:
    e = (time.perf_counter() - t0) * 1000.0
    if not math.isfinite(e):
        raise ValueError(f"Non-finite latency: {e!r}")
    return round(e, 3)


_mask_nid = lambda n: f"{'*' * max(0, len(n) - 4)}{n[-4:]}" if len(n) >= 4 else "****"
_mask_phone = lambda p: f"{p[:3]}****{p[-4:]}" if len(p) >= 7 else "****"


def _extract_kyc_and_invoice(lines: list[str]) -> dict[str, Any]:
    dm = _try_mod("shobdo_doc")
    if dm is not None and hasattr(dm, "extract_fintech_kyc"):
        return dict(dm.extract_fintech_kyc(lines))
    joined = to_ascii_digits("\n".join(lines))
    nid_m, ph_m, inv_m = _NID_RE.search(joined), _BD_PHONE_RE.search(joined), _INV_RE.search(joined)
    sub = vat = tot = 0.0
    for ln in lines:
        al = to_ascii_digits(ln)
        am = _AMT_RE.search(al)
        if not am:
            continue
        v, lo = float(am.group(1).replace(",", "")), al.lower()
        if "subtotal" in lo or "মূল" in al:
            sub = v
        elif "vat" in lo or "ভ্যাট" in al:
            vat = v
        elif "total" in lo or "মোট" in al:
            tot = v
    nid_v, ph_v = (nid_m.group(1) if nid_m else ""), (re.sub(r"\D", "", ph_m.group(1)) if ph_m else "")
    return {
        "extractor_backend": "builtin_deterministic", "nid_valid": len(nid_v) in (10, 13, 17), "nid_length": len(nid_v),
        "nid_raw": nid_v, "phone_valid": bool(ph_v), "phone_raw": ph_v, "invoice_id": inv_m.group(1) if inv_m else "",
        "subtotal_bdt": round(sub, 2), "vat_bdt": round(vat, 2), "total_bdt": round(tot, 2),
        "arithmetic_reconciled": abs((sub + vat) - tot) < 0.01 and tot > 0.0,
    }


def _run_compliance_guard(lines: list[str], ext: dict[str, Any]) -> dict[str, Any]:
    joined, gm = "\n".join(lines), _try_mod("shobdo_guard")
    if gm is not None and hasattr(gm, "detect_prompt_injection") and hasattr(gm, "redact_text"):
        inj, (red, spans), bk = bool(gm.detect_prompt_injection(joined).get("is_injection", False)), gm.redact_text(joined), "shobdo_guard"
    else:
        inj, red, spans, bk = bool(_INJ_RE.search(joined)), joined, [], "builtin_deterministic"
    findings = [{"type": str(s.get("type", "PII")), "masked": str(s.get("redacted_tag", "[REDACTED]"))} for s in spans]
    ra = to_ascii_digits(red)
    for raw_k, tname, fn in (("nid_raw", "BD_NID", _mask_nid), ("phone_raw", "BD_MSISDN", _mask_phone)):
        if ext.get(raw_k) and ext[raw_k] in ra:
            mk = fn(ext[raw_k]); findings.append({"type": tname, "masked": mk}); ra = ra.replace(ext[raw_k], mk)
    return {"guard_backend": bk, "safe": not inj, "injection_detected": inj, "pii_redacted_count": len(findings), "pii_findings": findings, "redacted_preview": ra}


def run_fintech_kyc_pipeline(*, dry_run: bool = True, models_dir: Path | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    t_ocr = time.perf_counter()
    validate_image_limits(1600, 1200, 420_000)
    oversize_blocked = False
    try:
        validate_image_limits(5000, 4000, 1_000_000)
    except ValueError:
        oversize_blocked = True
    raw_boxes = [
        {"box": [40, 260, 540, 295], "text": "মোট (Total): ৳১২,৬৫০.০০", "conf": 0.96},
        {"box": [40, 40, 520, 75], "text": "জাতীয় পরিচয়পত্র NID: ১৯৯২২৬৯১০৪৫১২৩৪৫৬", "conf": 0.94},
        {"box": [40, 180, 540, 215], "text": "মূল মূল্য Subtotal: ৳১১,০০০.০০", "conf": 0.95},
        {"box": [40, 95, 520, 130], "text": "মোবাইল: ০১৭১২৩৪৫৬৭৮ | চালান INV-BKASH-2026-089", "conf": 0.87},
        {"box": [40, 220, 540, 255], "text": "ভ্যাট VAT (১৫%): ৳১,৬৫০.০০", "conf": 0.93},
    ]
    if not dry_run and models_dir is not None and (models_dir / "shobdo-read-det-int8.onnx").is_file():
        from shobdo import ReadONNX; _ = ReadONNX
    guard, rep_lines, decs = CalibratedRepairGuard.for_ocr(), [], []
    for it in sort_reading_order(raw_boxes):
        rt, cf = str(it["text"]), float(it["conf"])
        if should_route_to_sense_fix(rt, cf, threshold=0.92):
            d = guard.repair(rt, lambda s: s.replace("|", " "), confidence=cf)
            rep_lines.append(d.text); decs.append({"raw": rt, "repaired": d.text, "reason": d.reason, "accepted": d.accepted})
        else:
            rep_lines.append(rt); decs.append({"raw": rt, "repaired": rt, "reason": "high_conf_bypass", "accepted": False})
    loop_blk = guard.evaluate_rewrite("চালান নম্বর ১০০", "চালান নম্বর চালান নম্বর চালান নম্বর চালান নম্বর", confidence=0.60)
    ocr_ms = _ms(t_ocr)

    t_norm = time.perf_counter()
    spoken = normalize_text("চালান INV-BKASH-2026-089 অনুযায়ী মোট ৳১২,৬৫০.০০ এবং তারিখ ১৬ই ডিসেম্বর ২০২৬।", NormOptions(expand_latin=True, year_century_style=True))
    norm_ms = _ms(t_norm)
    t_ext = time.perf_counter(); ext = _extract_kyc_and_invoice(rep_lines); ext_ms = _ms(t_ext)
    t_grd = time.perf_counter(); grd = _run_compliance_guard(rep_lines, ext); grd_ms = _ms(t_grd)

    t_bil = time.perf_counter()
    with BillingManager(":memory:") as bm:
        bm.create_tenant("bd-fintech-kyc-demo", name="Dhaka MFS Sandbox", plan="starter")
        k = bm.issue_key("bd-fintech-kyc-demo", label="kyc-pipeline")["api_key"]
        auths = [bm.authorize_request(k, m, q, record=True) for m, q in (("ocr_pages", 1.0), ("sense_1k_tokens", 0.35), ("doc_extractions", 1.0), ("guard_scans", 1.0))]
        summary, events = bm.get_usage_summary("bd-fintech-kyc-demo"), bm.export_stripe_meter_events("bd-fintech-kyc-demo")
    bill_ms = _ms(t_bil)

    ok = bool(oversize_blocked and not loop_blk.accepted and ext["nid_valid"] and ext["phone_valid"] and ext["arithmetic_reconciled"] and grd["safe"] and grd["pii_redacted_count"] == 2 and all(a["allowed"] for a in auths))
    return {
        "schema_version": 1, "pipeline": "bd_fintech_kyc_pipeline", "dry_run": bool(dry_run), "passed": ok, "kyc_verified": ok,
        "oversize_image_blocked": oversize_blocked, "ocr_lines_sorted": len(rep_lines), "loop_attack_blocked": not loop_blk.accepted,
        "loop_block_reason": loop_blk.reason, "repair_decisions": decs, "spoken_bangla_summary": spoken,
        "extracted_fields": {"nid_valid": ext["nid_valid"], "nid_length": ext["nid_length"], "nid_masked": _mask_nid(ext["nid_raw"]), "phone_valid": ext["phone_valid"], "phone_masked": _mask_phone(ext["phone_raw"]), "invoice_id": ext["invoice_id"], "subtotal_bdt": ext["subtotal_bdt"], "vat_bdt": ext["vat_bdt"], "total_bdt": ext["total_bdt"], "arithmetic_reconciled": ext["arithmetic_reconciled"]},
        "guard_report": grd, "billing_meter": {"plan": summary["plan"], "subtotal_usd": summary["subtotal_usd"], "subtotal_bdt": summary["subtotal_bdt"], "gross_margin_pct": summary["gross_margin_pct"], "stripe_meter_events_count": len(events)},
        "latency_ms": {"ocr_and_guard": ocr_ms, "bangla_norm": norm_ms, "doc_extraction": ext_ms, "compliance_guard": grd_ms, "billing_meter": bill_ms, "total": _ms(t0)},
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Bangladesh Fintech KYC, NID & MFS Invoice Verification Demo (Shobdo Enterprise).")
    p.add_argument("--dry-run", action="store_true"); p.add_argument("--json", action="store_true"); p.add_argument("--models-dir", type=Path, default=None)
    args = p.parse_args(argv)
    res = run_fintech_kyc_pipeline(dry_run=args.dry_run or args.models_dir is None, models_dir=args.models_dir)
    print(json.dumps(res, ensure_ascii=False, allow_nan=False, indent=2))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
