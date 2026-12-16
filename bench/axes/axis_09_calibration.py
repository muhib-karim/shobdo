"""Axis 9: Cross-Modal Confidence Calibration & Selective Edit-Guarded Repair (EXP-CHAIN-001)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from shobdo.pipeline import CalibratedRepairGuard
from shobdo_ear.decode import ctc_confidence_metrics
from ._common import all_finite as _all_finite, load_json_or_telemetry, strict_json_finite

AXIS_ID = 9
AXIS_NAME = "cross_modal_calibration"
TELEMETRY_FILE = "chain_calibration_v1.json"
EXPECTED_GRID_CELLS = 35
EXPECTED_SPLITS: tuple[tuple[str, str], ...] = (
    ("ear_to_sense", "subakko_bd_test"), ("ear_to_sense", "fleurs_bn_test"),
    ("read_to_sense", "printed_multifont"), ("read_to_sense", "bengali_ocr_synthetic_test"),
)


def _probs_to_log_probs(rows: list[list[float]]) -> list[list[float]]:
    return [[math.log(max(p, 1e-12)) for p in row] for row in rows]


def _run_guard_and_ctc_probes() -> dict[str, Any]:
    crisp_lp = _probs_to_log_probs([[0.98, 0.005, 0.005, 0.005, 0.005], [0.01, 0.96, 0.01, 0.01, 0.01], [0.01, 0.01, 0.96, 0.01, 0.01]])
    crisp = ctc_confidence_metrics(crisp_lp, blank_id=0, temperature=1.0)
    unif_row = [0.0999] + [0.1001] + [0.1] * 8
    unif = ctc_confidence_metrics(_probs_to_log_probs([unif_row] * 4), blank_id=0, temperature=1.0)
    t_lp = _probs_to_log_probs([[0.95, 0.02, 0.02, 0.01], [0.05, 0.85, 0.07, 0.03], [0.05, 0.04, 0.82, 0.09]])
    sharp, base, soft = (ctc_confidence_metrics(t_lp, temperature=t) for t in (0.5, 1.0, 2.0))
    all_blank = ctc_confidence_metrics(_probs_to_log_probs([[0.99, 0.005, 0.005]] * 5), blank_id=0)

    ocr_guard = CalibratedRepairGuard.for_ocr(conf_threshold=0.92, max_edit_ratio=0.18)
    invocations: list[str] = []
    dec_hi = ocr_guard.repair("আমি আজ সকালে বাড়ি যাব", lambda txt: (invocations.append(txt), txt + "।")[1], confidence=0.96)
    dec_nfc = ocr_guard.repair("\u09bfবাংলাদেশ", lambda _t: "বাংলাদেশ", confidence=0.99)
    asr_guard = CalibratedRepairGuard.for_asr(conf_threshold=0.85, max_edit_ratio=0.22)
    fix_asr = "আমি আজ সকালে বাড়ি যাব।"
    dec_fix = asr_guard.repair("আমি আজ সকালে বারি যাব", lambda _t: fix_asr, confidence=0.72)
    dec_red = asr_guard.repair("ধীরে ধীরে হেঁটে বারি যাব", lambda _t: "ধীরে ধীরে হেঁটে বাড়ি যাব।", confidence=0.70)
    strict = CalibratedRepairGuard(conf_threshold=0.90, max_edit_ratio=0.20)
    dec_loop = strict.repair("আমি আজ সকালে বাড়ি যাব", lambda _t: "আমি আজ সকালে বাড়ি যাব যাব যাব", confidence=0.65)
    dec_kar = strict.repair("সম্মানসূচক ডিগ্রি প্রদান", lambda _t: "সম্মানসুূূক ডিগ্রি প্রদান", confidence=0.65)
    dec_ed = strict.repair("বাংলাদেশ সুন্দর দেশ", lambda _t: "কলকাতা শহরের বাজার", confidence=0.65)
    dec_len = strict.repair("আমি আজ সকালে ঢাকা থেকে চট্টগ্রাম যাব", lambda _t: "আমি আজ ঢাকা যাব", confidence=0.65)
    dec_lat = strict.repair("বাংলাদেশ সুন্দর দেশ", lambda _t: "bangladesh is nice", confidence=0.65)

    checks = {
        "ctc_spiky_high_confidence": bool(crisp["num_emitted_spans"] == 2 and float(crisp["calibrated_confidence"]) > 0.90 and float(crisp["mean_frame_entropy"]) < 0.20),
        "ctc_uniform_low_confidence": bool(float(unif["mean_frame_entropy"]) > 0.95 and float(unif["calibrated_confidence"]) < 0.15),
        "ctc_shift_invariance": ctc_confidence_metrics([[v + 9.25 for v in row] for row in crisp_lp], blank_id=0, temperature=1.0) == crisp,
        "ctc_temperature_monotonicity": bool(float(sharp["calibrated_confidence"]) > float(base["calibrated_confidence"]) > float(soft["calibrated_confidence"])),
        "ctc_all_blank_zero_confidence": bool(float(all_blank["blank_ratio"]) == 1.0 and int(all_blank["num_emitted_spans"]) == 0 and float(all_blank["calibrated_confidence"]) == 0.0),
        "guard_high_conf_bypass_0ms": bool(dec_hi.bypassed and not dec_hi.accepted and dec_hi.reason == "high_confidence_bypass" and dec_hi.text == "আমি আজ সকালে বাড়ি যাব" and not invocations),
        "guard_malformed_nfc_forces_route": bool(not dec_nfc.bypassed and dec_nfc.accepted and dec_nfc.text == "বাংলাদেশ"),
        "guard_accepts_surgical_nukta_fix": bool(not dec_fix.bypassed and dec_fix.accepted and dec_fix.reason == "accepted" and dec_fix.text == fix_asr),
        "guard_allows_bengali_reduplication": bool(dec_red.accepted and dec_red.text == "ধীরে ধীরে হেঁটে বাড়ি যাব।"),
        "guard_rejects_degenerate_repetition": bool(not dec_loop.accepted and dec_loop.reason == "degenerate_repetition" and dec_loop.text == "আমি আজ সকালে বাড়ি যাব" and not dec_kar.accepted and dec_kar.reason == "degenerate_repetition" and dec_kar.text == "সম্মানসূচক ডিগ্রি প্রদান"),
        "guard_rejects_excessive_edit_ratio": bool(not dec_ed.accepted and dec_ed.reason == "edit_ratio_exceeded" and dec_ed.text == "বাংলাদেশ সুন্দর দেশ"),
        "guard_rejects_truncation_and_script_switch": bool(not dec_len.accepted and dec_len.reason == "length_ratio_out_of_bounds" and not dec_lat.accepted and dec_lat.reason == "spurious_script_switch"),
    }
    passed = sum(1 for ok in checks.values() if ok)
    return {"passed": passed, "total": len(checks), "all_passed": passed == len(checks), "checks": checks}


def _load_source(telemetry_path: Path | None) -> dict[str, Any] | None:
    return load_json_or_telemetry(telemetry_path, TELEMETRY_FILE)


def run(telemetry_path: Path | None = None) -> dict[str, Any]:
    probes = _run_guard_and_ctc_probes()
    data = _load_source(telemetry_path)
    if data is None:
        metrics: dict[str, Any] = {"experiment_id": "EXP-CHAIN-001", "splits_audited": 0, "expected_splits": len(EXPECTED_SPLITS),
                                    "grid_expected_cells_per_split": EXPECTED_GRID_CELLS, "grid_total_cells": 0, "splits": {}, "pooled_by_modality": {}, "guard_unit_probes": probes}
        return {"axis": AXIS_ID, "name": AXIS_NAME, "status": "pending_colab_telemetry", "telemetry_file": f"results/telemetry/{TELEMETRY_FILE}",
                "gates": {"grid_complete_35_cells_all_splits": False, "optimal_beats_unconditional_all_splits": False,
                          "guard_unit_probes_ok": bool(probes["all_passed"]), "strict_json_finite": bool(_all_finite(metrics))}, "metrics": metrics}

    modalities, splits_out, pooled_out = data.get("modalities") or {}, {}, {}
    for mod, sp in EXPECTED_SPLITS:
        sd = ((modalities.get(mod) or {}).get("splits") or {}).get(sp)
        if not isinstance(sd, dict):
            continue
        raw, uncond, opt, grid, boot = (sd.get(k) or {} for k in ("raw", "unconditional_sense_fix", "optimal_guard", "grid", "paired_bootstrap_ci"))
        raw_c, unc_c, opt_c = float(raw["cer_pct"]), float(uncond["cer_pct"]), float(opt["cer_pct"])
        splits_out[f"{mod}/{sp}"] = {
            "modality": mod, "split": sp, "n": int(sd.get("n", opt.get("n", 0))), "grid_cells": len(grid), "grid_complete_35_cells": len(grid) == EXPECTED_GRID_CELLS,
            "raw_cer_pct": raw_c, "raw_wer_pct": raw.get("wer_pct"), "raw_exact_pct": raw.get("exact_pct"), "raw_ms_per_item": raw.get("amortized_ms_per_item"),
            "unconditional_cer_pct": unc_c, "unconditional_wer_pct": uncond.get("wer_pct"), "unconditional_exact_pct": uncond.get("exact_pct"), "unconditional_ms_per_item": uncond.get("amortized_ms_per_item"),
            "optimal_conf_threshold": opt.get("conf_threshold"), "optimal_max_edit_ratio": opt.get("max_edit_ratio"), "optimal_cer_pct": opt_c,
            "optimal_wer_pct": opt.get("wer_pct"), "optimal_exact_pct": opt.get("exact_pct"),
            "delta_cer_vs_unconditional_pct": float(opt.get("delta_cer_vs_unconditional_pct", round(opt_c - unc_c, 4))),
            "recovery_pp_vs_unconditional": round(unc_c - opt_c, 4), "delta_cer_vs_raw_pct": float(opt.get("delta_cer_vs_raw_pct", round(opt_c - raw_c, 4))),
            "bypass_rate_pct": opt.get("bypass_rate_pct"), "routed_rate_pct": opt.get("routed_rate_pct"), "accepted_rate_pct": opt.get("accepted_rate_pct"),
            "rejection_rate_pct": opt.get("rejection_rate_pct"), "rejection_rate_of_routed_pct": opt.get("rejection_rate_of_routed_pct"),
            "rejection_reasons": opt.get("rejection_reasons") or {}, "amortized_ms_per_item": opt.get("amortized_ms_per_item"),
            "speedup_vs_unconditional_x": opt.get("speedup_vs_unconditional_x"), "optimal_beats_unconditional": bool(opt_c < unc_c),
            "paired_bootstrap_ci_vs_unconditional_cer": boot.get("optimal_vs_unconditional_cer_pct"),
        }

    for mod in ("ear_to_sense", "read_to_sense"):
        p = (modalities.get(mod) or {}).get("pooled_optimal")
        if isinstance(p, dict):
            pr, pu, po = float(p["raw_cer_pct"]), float(p["unconditional_cer_pct"]), float(p["guarded_cer_pct"])
            pooled_out[mod] = {"n": int(p.get("n", 0)), "conf_threshold": p.get("conf_threshold"), "max_edit_ratio": p.get("max_edit_ratio"),
                               "raw_cer_pct": pr, "unconditional_cer_pct": pu, "optimal_cer_pct": po, "recovery_pp_vs_unconditional": round(pu - po, 4),
                               "delta_cer_vs_raw_pct": round(po - pr, 4), "bypass_rate_pct": p.get("bypass_rate_pct"), "rejection_rate_pct": p.get("rejection_rate_pct"),
                               "amortized_ms_per_item": p.get("amortized_ms_per_item"), "speedup_vs_unconditional_x": p.get("speedup_vs_unconditional_x"),
                               "paired_bootstrap_ci_vs_unconditional_cer": (p.get("paired_bootstrap_ci") or {}).get("optimal_vs_unconditional_cer_pct")}

    metrics = {
        "experiment_id": data.get("experiment_id", "EXP-CHAIN-001"), "dry_run": bool(data.get("dry_run", False)), "elapsed_s": data.get("elapsed_s"),
        "total_items_evaluated": sum(int(s["n"]) for s in splits_out.values()), "splits_audited": len(splits_out), "expected_splits": len(EXPECTED_SPLITS),
        "grid_expected_cells_per_split": EXPECTED_GRID_CELLS, "grid_total_cells": sum(int(s["grid_cells"]) for s in splits_out.values()),
        "mean_recovery_pp_vs_unconditional": round(sum(float(s["recovery_pp_vs_unconditional"]) for s in splits_out.values()) / len(splits_out), 4) if splits_out else 0.0,
        "grid_spec": data.get("grid_spec") or {}, "splits": splits_out, "pooled_by_modality": pooled_out, "guard_unit_probes": probes,
    }
    gates = {
        "grid_complete_35_cells_all_splits": bool(len(splits_out) == len(EXPECTED_SPLITS) and all(s["grid_complete_35_cells"] for s in splits_out.values())),
        "optimal_beats_unconditional_all_splits": bool(len(splits_out) == len(EXPECTED_SPLITS) and all(s["optimal_beats_unconditional"] for s in splits_out.values())),
        "guard_unit_probes_ok": bool(probes["all_passed"]),
        "strict_json_finite": bool((data.get("gates") or {}).get("strict_json_finite", True) and strict_json_finite(metrics, data)),
    }
    return {"axis": AXIS_ID, "name": AXIS_NAME, "status": "ok" if (not data.get("dry_run", False)) and all(gates.values()) else "degraded",
            "telemetry_file": f"results/telemetry/{TELEMETRY_FILE}", "gates": gates, "metrics": metrics}
