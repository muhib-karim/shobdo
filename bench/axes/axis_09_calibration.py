"""Axis 9: Cross-Modal Confidence Calibration & Selective Edit-Guarded Repair (EXP-CHAIN-001)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from shobdo.pipeline import CalibratedRepairGuard
from shobdo_ear.decode import ctc_confidence_metrics
from ._common import _load_telemetry

AXIS_ID = 9
AXIS_NAME = "cross_modal_calibration"
TELEMETRY_FILE = "chain_calibration_v1.json"
EXPECTED_GRID_CELLS = 35
EXPECTED_SPLITS: tuple[tuple[str, str], ...] = (
    ("ear_to_sense", "subakko_bd_test"),
    ("ear_to_sense", "fleurs_bn_test"),
    ("read_to_sense", "printed_multifont"),
    ("read_to_sense", "bengali_ocr_synthetic_test"),
)


def _all_finite(obj: Any) -> bool:
    """Return True iff every numeric leaf in obj is strictly finite (RFC-8259 JSON safe)."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (str, int)):
        return True
    if isinstance(obj, float):
        return math.isfinite(obj)
    if isinstance(obj, dict):
        return all(isinstance(k, str) and _all_finite(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return all(_all_finite(v) for v in obj)
    return False


def _probs_to_log_probs(rows: list[list[float]]) -> list[list[float]]:
    return [[math.log(max(p, 1e-12)) for p in row] for row in rows]


def _run_guard_and_ctc_probes() -> dict[str, Any]:
    """Run deterministic pure-Python CalibratedRepairGuard & ctc_confidence_metrics probes."""
    checks: dict[str, bool] = {}

    # 1. Crisp spiky CTC log-probs yield high calibrated confidence and low entropy
    crisp_lp = _probs_to_log_probs(
        [
            [0.98, 0.005, 0.005, 0.005, 0.005],
            [0.01, 0.96, 0.01, 0.01, 0.01],
            [0.01, 0.01, 0.96, 0.01, 0.01],
        ]
    )
    crisp = ctc_confidence_metrics(crisp_lp, blank_id=0, temperature=1.0)
    checks["ctc_spiky_high_confidence"] = bool(
        crisp["num_emitted_spans"] == 2
        and float(crisp["calibrated_confidence"]) > 0.90
        and float(crisp["mean_frame_entropy"]) < 0.20
    )

    # 2. Uniform near-flat non-blank distribution yields high entropy and low confidence
    vocab = 10
    unif_row = [1.0 / vocab] * vocab
    unif_row[1] += 1e-4
    unif_row[0] -= 1e-4
    unif = ctc_confidence_metrics(_probs_to_log_probs([unif_row] * 4), blank_id=0, temperature=1.0)
    checks["ctc_uniform_low_confidence"] = bool(
        float(unif["mean_frame_entropy"]) > 0.95 and float(unif["calibrated_confidence"]) < 0.15
    )

    # 3. Shift invariance on unnormalized logits
    shifted = [[v + 9.25 for v in row] for row in crisp_lp]
    checks["ctc_shift_invariance"] = ctc_confidence_metrics(shifted, blank_id=0, temperature=1.0) == crisp

    # 4. Temperature monotonicity: sharper T=0.5 > base T=1.0 > softer T=2.0
    t_lp = _probs_to_log_probs(
        [
            [0.95, 0.02, 0.02, 0.01],
            [0.05, 0.85, 0.07, 0.03],
            [0.05, 0.04, 0.82, 0.09],
        ]
    )
    sharp = ctc_confidence_metrics(t_lp, temperature=0.5)
    base = ctc_confidence_metrics(t_lp, temperature=1.0)
    soft = ctc_confidence_metrics(t_lp, temperature=2.0)
    checks["ctc_temperature_monotonicity"] = bool(
        float(sharp["calibrated_confidence"])
        > float(base["calibrated_confidence"])
        > float(soft["calibrated_confidence"])
    )

    # 5. All-blank sequence yields blank_ratio=1.0, 0 emitted spans, 0.0 confidence
    all_blank = ctc_confidence_metrics(_probs_to_log_probs([[0.99, 0.005, 0.005]] * 5), blank_id=0)
    checks["ctc_all_blank_zero_confidence"] = bool(
        float(all_blank["blank_ratio"]) == 1.0
        and int(all_blank["num_emitted_spans"]) == 0
        and float(all_blank["calibrated_confidence"]) == 0.0
    )

    # 6. High-confidence valid Bengali NFC bypasses Sense at 0 ms overhead
    ocr_guard = CalibratedRepairGuard.for_ocr(conf_threshold=0.92, max_edit_ratio=0.18)
    invocations: list[str] = []

    def _sense_stub(txt: str) -> str:
        invocations.append(txt)
        return txt + "।"

    dec_hi = ocr_guard.repair("আমি আজ সকালে বাড়ি যাব", _sense_stub, confidence=0.96)
    checks["guard_high_conf_bypass_0ms"] = bool(
        dec_hi.bypassed
        and not dec_hi.accepted
        and dec_hi.reason == "high_confidence_bypass"
        and dec_hi.text == "আমি আজ সকালে বাড়ি যাব"
        and len(invocations) == 0
    )

    # 7. Malformed Bengali NFC (leading vowel sign) forces routing even at 0.99 confidence
    dec_nfc = ocr_guard.repair("\u09bfবাংলাদেশ", lambda _t: "বাংলাদেশ", confidence=0.99)
    checks["guard_malformed_nfc_forces_route"] = bool(
        not dec_nfc.bypassed and dec_nfc.accepted and dec_nfc.text == "বাংলাদেশ"
    )

    # 8. Surgical Bengali nukta + danda spelling fix accepted under ASR guard
    asr_guard = CalibratedRepairGuard.for_asr(conf_threshold=0.85, max_edit_ratio=0.22)
    raw_asr = "আমি আজ সকালে বারি যাব"
    fix_asr = "আমি আজ সকালে বাড়ি যাব।"
    dec_fix = asr_guard.repair(raw_asr, lambda _t: fix_asr, confidence=0.72)
    checks["guard_accepts_surgical_nukta_fix"] = bool(
        not dec_fix.bypassed and dec_fix.accepted and dec_fix.reason == "accepted" and dec_fix.text == fix_asr
    )

    # 9. Natural Bengali reduplication is preserved (not false-flagged as a loop)
    dec_red = asr_guard.repair(
        "ধীরে ধীরে হেঁটে বারি যাব",
        lambda _t: "ধীরে ধীরে হেঁটে বাড়ি যাব।",
        confidence=0.70,
    )
    checks["guard_allows_bengali_reduplication"] = bool(
        dec_red.accepted and dec_red.text == "ধীরে ধীরে হেঁটে বাড়ি যাব।"
    )

    # 10. Degenerate repetition (word loop and Wave-C vowel-sign loop) rejected
    strict_guard = CalibratedRepairGuard(conf_threshold=0.90, max_edit_ratio=0.20)
    dec_loop = strict_guard.repair(
        "আমি আজ সকালে বাড়ি যাব",
        lambda _t: "আমি আজ সকালে বাড়ি যাব যাব যাব",
        confidence=0.65,
    )
    dec_kar = strict_guard.repair(
        "সম্মানসূচক ডিগ্রি প্রদান",
        lambda _t: "সম্মানসুূূক ডিগ্রি প্রদান",
        confidence=0.65,
    )
    checks["guard_rejects_degenerate_repetition"] = bool(
        not dec_loop.accepted
        and dec_loop.reason == "degenerate_repetition"
        and dec_loop.text == "আমি আজ সকালে বাড়ি যাব"
        and not dec_kar.accepted
        and dec_kar.reason == "degenerate_repetition"
        and dec_kar.text == "সম্মানসূচক ডিগ্রি প্রদান"
    )

    # 11. Excessive Levenshtein edit ratio rejected
    dec_ed = strict_guard.repair("বাংলাদেশ সুন্দর দেশ", lambda _t: "কলকাতা শহরের বাজার", confidence=0.65)
    checks["guard_rejects_excessive_edit_ratio"] = bool(
        not dec_ed.accepted and dec_ed.reason == "edit_ratio_exceeded" and dec_ed.text == "বাংলাদেশ সুন্দর দেশ"
    )

    # 12. Severe truncation and spurious script switch rejected
    dec_len = strict_guard.repair(
        "আমি আজ সকালে ঢাকা থেকে চট্টগ্রাম যাব",
        lambda _t: "আমি আজ ঢাকা যাব",
        confidence=0.65,
    )
    dec_lat = strict_guard.repair("বাংলাদেশ সুন্দর দেশ", lambda _t: "bangladesh is nice", confidence=0.65)
    checks["guard_rejects_truncation_and_script_switch"] = bool(
        not dec_len.accepted
        and dec_len.reason == "length_ratio_out_of_bounds"
        and not dec_lat.accepted
        and dec_lat.reason == "spurious_script_switch"
    )

    passed = sum(1 for ok in checks.values() if ok)
    total = len(checks)
    return {
        "passed": passed,
        "total": total,
        "all_passed": passed == total,
        "checks": checks,
    }


def _load_source(telemetry_path: Path | None) -> dict[str, Any] | None:
    if telemetry_path is not None:
        return json.loads(telemetry_path.read_text(encoding="utf-8")) if telemetry_path.is_file() else None
    return _load_telemetry(TELEMETRY_FILE)


def run(telemetry_path: Path | None = None) -> dict[str, Any]:
    """Execute Axis 9: EXP-CHAIN-001 cross-modal calibration audit + live pure-Python guard probes."""
    probes = _run_guard_and_ctc_probes()
    data = _load_source(telemetry_path)

    if data is None:
        metrics: dict[str, Any] = {
            "experiment_id": "EXP-CHAIN-001",
            "splits_audited": 0,
            "expected_splits": len(EXPECTED_SPLITS),
            "grid_expected_cells_per_split": EXPECTED_GRID_CELLS,
            "grid_total_cells": 0,
            "splits": {},
            "pooled_by_modality": {},
            "guard_unit_probes": probes,
        }
        gates = {
            "grid_complete_35_cells_all_splits": False,
            "optimal_beats_unconditional_all_splits": False,
            "guard_unit_probes_ok": bool(probes["all_passed"]),
            "strict_json_finite": bool(_all_finite(metrics)),
        }
        return {
            "axis": AXIS_ID,
            "name": AXIS_NAME,
            "status": "pending_colab_telemetry",
            "telemetry_file": f"results/telemetry/{TELEMETRY_FILE}",
            "gates": gates,
            "metrics": metrics,
        }

    modalities = data.get("modalities") or {}
    splits_out: dict[str, dict[str, Any]] = {}
    pooled_out: dict[str, dict[str, Any]] = {}

    for modality, split_name in EXPECTED_SPLITS:
        mod_data = modalities.get(modality) or {}
        split_data = (mod_data.get("splits") or {}).get(split_name)
        if not isinstance(split_data, dict):
            continue
        raw = split_data.get("raw") or {}
        uncond = split_data.get("unconditional_sense_fix") or {}
        opt = split_data.get("optimal_guard") or {}
        grid = split_data.get("grid") or []
        boot = split_data.get("paired_bootstrap_ci") or {}

        raw_cer = float(raw["cer_pct"])
        uncond_cer = float(uncond["cer_pct"])
        opt_cer = float(opt["cer_pct"])
        delta_vs_uncond = float(opt.get("delta_cer_vs_unconditional_pct", round(opt_cer - uncond_cer, 4)))
        recovery_pp = round(uncond_cer - opt_cer, 4)
        delta_vs_raw = float(opt.get("delta_cer_vs_raw_pct", round(opt_cer - raw_cer, 4)))

        key = f"{modality}/{split_name}"
        splits_out[key] = {
            "modality": modality,
            "split": split_name,
            "n": int(split_data.get("n", opt.get("n", 0))),
            "grid_cells": len(grid),
            "grid_complete_35_cells": len(grid) == EXPECTED_GRID_CELLS,
            "raw_cer_pct": raw_cer,
            "raw_wer_pct": raw.get("wer_pct"),
            "raw_exact_pct": raw.get("exact_pct"),
            "raw_ms_per_item": raw.get("amortized_ms_per_item"),
            "unconditional_cer_pct": uncond_cer,
            "unconditional_wer_pct": uncond.get("wer_pct"),
            "unconditional_exact_pct": uncond.get("exact_pct"),
            "unconditional_ms_per_item": uncond.get("amortized_ms_per_item"),
            "optimal_conf_threshold": opt.get("conf_threshold"),
            "optimal_max_edit_ratio": opt.get("max_edit_ratio"),
            "optimal_cer_pct": opt_cer,
            "optimal_wer_pct": opt.get("wer_pct"),
            "optimal_exact_pct": opt.get("exact_pct"),
            "delta_cer_vs_unconditional_pct": delta_vs_uncond,
            "recovery_pp_vs_unconditional": recovery_pp,
            "delta_cer_vs_raw_pct": delta_vs_raw,
            "bypass_rate_pct": opt.get("bypass_rate_pct"),
            "routed_rate_pct": opt.get("routed_rate_pct"),
            "accepted_rate_pct": opt.get("accepted_rate_pct"),
            "rejection_rate_pct": opt.get("rejection_rate_pct"),
            "rejection_rate_of_routed_pct": opt.get("rejection_rate_of_routed_pct"),
            "rejection_reasons": opt.get("rejection_reasons") or {},
            "amortized_ms_per_item": opt.get("amortized_ms_per_item"),
            "speedup_vs_unconditional_x": opt.get("speedup_vs_unconditional_x"),
            "optimal_beats_unconditional": bool(opt_cer < uncond_cer),
            "paired_bootstrap_ci_vs_unconditional_cer": boot.get("optimal_vs_unconditional_cer_pct"),
        }

    for modality in ("ear_to_sense", "read_to_sense"):
        pooled = (modalities.get(modality) or {}).get("pooled_optimal")
        if isinstance(pooled, dict):
            p_raw = float(pooled["raw_cer_pct"])
            p_unc = float(pooled["unconditional_cer_pct"])
            p_opt = float(pooled["guarded_cer_pct"])
            pooled_out[modality] = {
                "n": int(pooled.get("n", 0)),
                "conf_threshold": pooled.get("conf_threshold"),
                "max_edit_ratio": pooled.get("max_edit_ratio"),
                "raw_cer_pct": p_raw,
                "unconditional_cer_pct": p_unc,
                "optimal_cer_pct": p_opt,
                "recovery_pp_vs_unconditional": round(p_unc - p_opt, 4),
                "delta_cer_vs_raw_pct": round(p_opt - p_raw, 4),
                "bypass_rate_pct": pooled.get("bypass_rate_pct"),
                "rejection_rate_pct": pooled.get("rejection_rate_pct"),
                "amortized_ms_per_item": pooled.get("amortized_ms_per_item"),
                "speedup_vs_unconditional_x": pooled.get("speedup_vs_unconditional_x"),
                "paired_bootstrap_ci_vs_unconditional_cer": (pooled.get("paired_bootstrap_ci") or {}).get(
                    "optimal_vs_unconditional_cer_pct"
                ),
            }

    total_items = sum(int(s["n"]) for s in splits_out.values())
    total_grid_cells = sum(int(s["grid_cells"]) for s in splits_out.values())
    mean_recovery_pp = (
        round(sum(float(s["recovery_pp_vs_unconditional"]) for s in splits_out.values()) / len(splits_out), 4)
        if splits_out
        else 0.0
    )

    metrics = {
        "experiment_id": data.get("experiment_id", "EXP-CHAIN-001"),
        "dry_run": bool(data.get("dry_run", False)),
        "elapsed_s": data.get("elapsed_s"),
        "total_items_evaluated": total_items,
        "splits_audited": len(splits_out),
        "expected_splits": len(EXPECTED_SPLITS),
        "grid_expected_cells_per_split": EXPECTED_GRID_CELLS,
        "grid_total_cells": total_grid_cells,
        "mean_recovery_pp_vs_unconditional": mean_recovery_pp,
        "grid_spec": data.get("grid_spec") or {},
        "splits": splits_out,
        "pooled_by_modality": pooled_out,
        "guard_unit_probes": probes,
    }

    telemetry_finite = bool(_all_finite(data) and (data.get("gates") or {}).get("strict_json_finite", True))
    metrics_finite = _all_finite(metrics)
    if metrics_finite:
        try:
            json.dumps(metrics, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError):
            metrics_finite = False

    gates = {
        "grid_complete_35_cells_all_splits": bool(
            len(splits_out) == len(EXPECTED_SPLITS)
            and all(bool(s["grid_complete_35_cells"]) for s in splits_out.values())
        ),
        "optimal_beats_unconditional_all_splits": bool(
            len(splits_out) == len(EXPECTED_SPLITS)
            and all(bool(s["optimal_beats_unconditional"]) for s in splits_out.values())
        ),
        "guard_unit_probes_ok": bool(probes["all_passed"]),
        "strict_json_finite": bool(telemetry_finite and metrics_finite),
    }

    is_ok = (not bool(data.get("dry_run", False))) and all(gates.values())
    return {
        "axis": AXIS_ID,
        "name": AXIS_NAME,
        "status": "ok" if is_ok else "degraded",
        "telemetry_file": f"results/telemetry/{TELEMETRY_FILE}",
        "gates": gates,
        "metrics": metrics,
    }
