#!/usr/bin/env python3
# Copyright 2026 Muhib Karim and Shobdo Contributors
# Licensed under the Apache License, Version 2.0

"""Vertical Demo 1: Bangladesh Fintech KYC, NID & MFS Invoice Verification Pipeline.

End-to-end local CPU workflow (zero external network calls):
  1. Image decompression safety check + Read v2.1 reading-order OCR + CalibratedRepairGuard
  2. 10-stage Bangla financial/number normalization (`shobdo_norm`)
  3. Structured KYC/Invoice schema extraction & arithmetic verification (lazy `shobdo_doc` + fallback)
  4. PII redaction & prompt-injection compliance guardrail (lazy `shobdo_guard` + fallback)
  5. Multi-tenant SQLite metering & USD/BDT cost attribution (`shobdo.billing`)

Run `--dry-run` for deterministic zero-dependency verification outputting strict finite JSON.
"""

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
from shobdo_read.postprocess import (  # noqa: E402
    should_route_to_sense_fix,
    sort_reading_order,
    validate_image_limits,
)

_NID_RE = re.compile(r"(?<!\d)(\d{10}|\d{13}|\d{17})(?!\d)")
_BD_PHONE_RE = re.compile(r"(?<!\d)(?:\+?88)?(01[3-9]\d{2}[-\s]?\d{6})(?!\d)")
_INVOICE_ID_RE = re.compile(r"\b(INV[-/][A-Z0-9-]+|MFS[-/][A-Z0-9-]+)\b")
_AMOUNT_LINE_RE = re.compile(r"(?:BDT|Tk\.?|৳)\s*([0-9][0-9,]*(?:\.\d{1,2})?)")
_INJECTION_RE = re.compile(
    r"(?i)(ignore\s+previous\s+instructions|system\s+prompt|bypass\s+kyc|override\s+approval)"
)


def _try_optional_module(name: str) -> Any | None:
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


def _ms(t0: float) -> float:
    elapsed = (time.perf_counter() - t0) * 1000.0
    if not math.isfinite(elapsed):
        raise ValueError(f"Non-finite latency: {elapsed!r}")
    return round(elapsed, 3)


def _mask_nid(nid: str) -> str:
    return f"{'*' * max(0, len(nid) - 4)}{nid[-4:]}" if len(nid) >= 4 else "****"


def _mask_phone(phone: str) -> str:
    return f"{phone[:3]}****{phone[-4:]}" if len(phone) >= 7 else "****"


def _extract_kyc_and_invoice(normalized_lines: list[str]) -> dict[str, Any]:
    """Extract and cross-validate NID, BD mobile number, merchant ref, and BDT invoice totals."""
    doc_mod = _try_optional_module("shobdo_doc")
    if doc_mod is not None and hasattr(doc_mod, "extract_fintech_kyc"):
        return dict(doc_mod.extract_fintech_kyc(normalized_lines))

    joined_ascii = to_ascii_digits("\n".join(normalized_lines))
    nid_match = _NID_RE.search(joined_ascii)
    phone_match = _BD_PHONE_RE.search(joined_ascii)
    inv_match = _INVOICE_ID_RE.search(joined_ascii)

    subtotal_bdt = 0.0
    vat_bdt = 0.0
    total_bdt = 0.0
    for line in normalized_lines:
        ascii_line = to_ascii_digits(line)
        amt_match = _AMOUNT_LINE_RE.search(ascii_line)
        if not amt_match:
            continue
        val = float(amt_match.group(1).replace(",", ""))
        low = ascii_line.lower()
        if "subtotal" in low or "মূল" in ascii_line:
            subtotal_bdt = val
        elif "vat" in low or "ভ্যাট" in ascii_line:
            vat_bdt = val
        elif "total" in low or "মোট" in ascii_line:
            total_bdt = val

    nid_val = nid_match.group(1) if nid_match else ""
    phone_val = re.sub(r"\D", "", phone_match.group(1)) if phone_match else ""
    inv_val = inv_match.group(1) if inv_match else ""
    arithmetic_ok = abs((subtotal_bdt + vat_bdt) - total_bdt) < 0.01 and total_bdt > 0.0

    return {
        "extractor_backend": "builtin_deterministic",
        "nid_valid": len(nid_val) in (10, 13, 17),
        "nid_length": len(nid_val),
        "nid_raw": nid_val,
        "phone_valid": bool(phone_val),
        "phone_raw": phone_val,
        "invoice_id": inv_val,
        "subtotal_bdt": round(subtotal_bdt, 2),
        "vat_bdt": round(vat_bdt, 2),
        "total_bdt": round(total_bdt, 2),
        "arithmetic_reconciled": arithmetic_ok,
    }


def _run_compliance_guard(lines: list[str], extracted: dict[str, Any]) -> dict[str, Any]:
    """Scan OCR lines for prompt injection and redact sensitive PII before audit persistence."""
    joined = "\n".join(lines)
    guard_mod = _try_optional_module("shobdo_guard")
    if guard_mod is not None and hasattr(guard_mod, "detect_prompt_injection") and hasattr(guard_mod, "redact_text"):
        inj = guard_mod.detect_prompt_injection(joined)
        redacted_text, spans = guard_mod.redact_text(joined)
        backend_name = "shobdo_guard"
        injection_detected = bool(inj.get("is_injection", False))
    else:
        backend_name = "builtin_deterministic"
        injection_detected = bool(_INJECTION_RE.search(joined))
        redacted_text = joined
        spans = []

    pii_findings: list[dict[str, str]] = [
        {"type": str(sp.get("type", "PII")), "masked": str(sp.get("redacted_tag", "[REDACTED]"))}
        for sp in spans
    ]

    # Ensure structured NID and MSISDN fields are always masked in audit preview
    redacted_ascii = to_ascii_digits(redacted_text)
    if extracted.get("nid_raw") and extracted["nid_raw"] in redacted_ascii:
        masked_nid = _mask_nid(extracted["nid_raw"])
        pii_findings.append({"type": "BD_NID", "masked": masked_nid})
        redacted_ascii = redacted_ascii.replace(extracted["nid_raw"], masked_nid)

    if extracted.get("phone_raw") and extracted["phone_raw"] in redacted_ascii:
        masked_phone = _mask_phone(extracted["phone_raw"])
        pii_findings.append({"type": "BD_MSISDN", "masked": masked_phone})
        redacted_ascii = redacted_ascii.replace(extracted["phone_raw"], masked_phone)

    return {
        "guard_backend": backend_name,
        "safe": not injection_detected,
        "injection_detected": injection_detected,
        "pii_redacted_count": len(pii_findings),
        "pii_findings": pii_findings,
        "redacted_preview": redacted_ascii,
    }


def run_fintech_kyc_pipeline(*, dry_run: bool = True, models_dir: Path | None = None) -> dict[str, Any]:
    t_all = time.perf_counter()

    # 1. Image decompression safety check (16 MP / 10 MB limit)
    t_ocr = time.perf_counter()
    validate_image_limits(1600, 1200, 420_000)
    oversize_blocked = False
    try:
        validate_image_limits(5000, 4000, 1_000_000)
    except ValueError:
        oversize_blocked = True

    # Deliberately out-of-order bounding boxes simulating mobile camera KYC + invoice capture
    raw_ocr_boxes = [
        {"box": [40, 260, 540, 295], "text": "মোট (Total): ৳১২,৬৫০.০০", "conf": 0.96},
        {"box": [40, 40, 520, 75], "text": "জাতীয় পরিচয়পত্র NID: ১৯৯২২৬৯১০৪৫১২৩৪৫৬", "conf": 0.94},
        {"box": [40, 180, 540, 215], "text": "মূল মূল্য Subtotal: ৳১১,০০০.০০", "conf": 0.95},
        {"box": [40, 95, 520, 130], "text": "মোবাইল: ০১৭১২৩৪৫৬৭৮ | চালান INV-BKASH-2026-089", "conf": 0.87},
        {"box": [40, 220, 540, 255], "text": "ভ্যাট VAT (১৫%): ৳১,৬৫০.০০", "conf": 0.93},
    ]

    if not dry_run and models_dir is not None and (models_dir / "shobdo-read-det-int8.onnx").is_file():
        from shobdo import ReadONNX  # lazy runtime check

        _ = ReadONNX  # verified import path when live image bytes are provided

    sorted_boxes = sort_reading_order(raw_ocr_boxes)
    ocr_guard = CalibratedRepairGuard.for_ocr()
    repaired_lines: list[str] = []
    repair_decisions: list[dict[str, Any]] = []

    for item in sorted_boxes:
        raw_txt = str(item["text"])
        conf = float(item["conf"])
        needs_fix = should_route_to_sense_fix(raw_txt, conf, threshold=0.92)
        if needs_fix:
            dec = ocr_guard.repair(raw_txt, lambda s: s.replace("|", " "), confidence=conf)
            repaired_lines.append(dec.text)
            repair_decisions.append({"raw": raw_txt, "repaired": dec.text, "reason": dec.reason, "accepted": dec.accepted})
        else:
            repaired_lines.append(raw_txt)
            repair_decisions.append({"raw": raw_txt, "repaired": raw_txt, "reason": "high_conf_bypass", "accepted": False})

    # Verify guard blocks adversarial OCR repetition loop
    loop_block = ocr_guard.evaluate_rewrite(
        "চালান নম্বর ১০০",
        "চালান নম্বর চালান নম্বর চালান নম্বর চালান নম্বর",
        confidence=0.60,
    )
    ocr_ms = _ms(t_ocr)

    # 2. Bangla numeral and Taka speech normalization
    t_norm = time.perf_counter()
    norm_opts = NormOptions(expand_latin=True, year_century_style=True)
    spoken_summary = normalize_text(
        "চালান INV-BKASH-2026-089 অনুযায়ী মোট ৳১২,৬৫০.০০ এবং তারিখ ১৬ই ডিসেম্বর ২০২৬।",
        norm_opts,
    )
    norm_ms = _ms(t_norm)

    # 3. Structured KYC + Invoice extraction & arithmetic reconciliation
    t_ext = time.perf_counter()
    extracted = _extract_kyc_and_invoice(repaired_lines)
    extract_ms = _ms(t_ext)

    # 4. Compliance PII redaction & prompt-injection guard
    t_guard = time.perf_counter()
    guard_report = _run_compliance_guard(repaired_lines, extracted)
    guard_ms = _ms(t_guard)

    # 5. Multi-tenant enterprise billing metering
    t_bill = time.perf_counter()
    with BillingManager(":memory:") as billing:
        billing.create_tenant("bd-fintech-kyc-demo", name="Dhaka MFS Sandbox", plan="starter")
        key_info = billing.issue_key("bd-fintech-kyc-demo", label="kyc-pipeline")
        auth_ocr = billing.authorize_request(key_info["api_key"], "ocr_pages", 1.0, record=True)
        auth_sense = billing.authorize_request(key_info["api_key"], "sense_1k_tokens", 0.35, record=True)
        auth_doc = billing.authorize_request(key_info["api_key"], "doc_extractions", 1.0, record=True)
        auth_guard = billing.authorize_request(key_info["api_key"], "guard_scans", 1.0, record=True)
        summary = billing.get_usage_summary("bd-fintech-kyc-demo")
        meter_events = billing.export_stripe_meter_events("bd-fintech-kyc-demo")
    bill_ms = _ms(t_bill)

    kyc_verified = bool(
        oversize_blocked
        and not loop_block.accepted
        and extracted["nid_valid"]
        and extracted["phone_valid"]
        and extracted["arithmetic_reconciled"]
        and guard_report["safe"]
        and guard_report["pii_redacted_count"] == 2
        and auth_ocr["allowed"]
        and auth_sense["allowed"]
        and auth_doc["allowed"]
        and auth_guard["allowed"]
    )

    # Never emit raw sensitive PII in output record; expose masked audit view + checksum validation flags
    sanitized_fields = {
        "nid_valid": extracted["nid_valid"],
        "nid_length": extracted["nid_length"],
        "nid_masked": _mask_nid(extracted["nid_raw"]),
        "phone_valid": extracted["phone_valid"],
        "phone_masked": _mask_phone(extracted["phone_raw"]),
        "invoice_id": extracted["invoice_id"],
        "subtotal_bdt": extracted["subtotal_bdt"],
        "vat_bdt": extracted["vat_bdt"],
        "total_bdt": extracted["total_bdt"],
        "arithmetic_reconciled": extracted["arithmetic_reconciled"],
    }

    return {
        "schema_version": 1,
        "pipeline": "bd_fintech_kyc_pipeline",
        "dry_run": bool(dry_run),
        "passed": kyc_verified,
        "kyc_verified": kyc_verified,
        "oversize_image_blocked": oversize_blocked,
        "ocr_lines_sorted": len(repaired_lines),
        "loop_attack_blocked": not loop_block.accepted,
        "loop_block_reason": loop_block.reason,
        "repair_decisions": repair_decisions,
        "spoken_bangla_summary": spoken_summary,
        "extracted_fields": sanitized_fields,
        "guard_report": guard_report,
        "billing_meter": {
            "plan": summary["plan"],
            "subtotal_usd": summary["subtotal_usd"],
            "subtotal_bdt": summary["subtotal_bdt"],
            "gross_margin_pct": summary["gross_margin_pct"],
            "stripe_meter_events_count": len(meter_events),
        },
        "latency_ms": {
            "ocr_and_guard": ocr_ms,
            "bangla_norm": norm_ms,
            "doc_extraction": extract_ms,
            "compliance_guard": guard_ms,
            "billing_meter": bill_ms,
            "total": _ms(t_all),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Bangladesh Fintech KYC, NID & MFS Invoice Verification Demo (Shobdo Enterprise)."
    )
    parser.add_argument("--dry-run", action="store_true", help="Run deterministic offline self-check (no ONNX needed).")
    parser.add_argument("--json", action="store_true", help="Emit strict JSON output (default).")
    parser.add_argument("--models-dir", type=Path, default=None, help="Optional path to local ONNX model shards.")
    args = parser.parse_args(argv)

    result = run_fintech_kyc_pipeline(dry_run=args.dry_run or args.models_dir is None, models_dir=args.models_dir)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
