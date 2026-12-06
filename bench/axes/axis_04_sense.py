"""Axis 4: 10-Mode Sense, 5-Region Vashantor Dialects & Zero-Shot Rambler-Bangla."""

from __future__ import annotations

import json
from ._common import REPO_ROOT, _load_telemetry

BANGLAT5_VASHANTOR_CER = {
    "Chittagong": 20.4,
    "Noakhali": 18.6,
    "Sylhet": 17.2,
    "Barishal": 15.0,
    "Mymensingh": 8.2,
}


def run() -> dict:
    s2 = _load_telemetry("sense_v2.json") or {}
    wc = _load_telemetry("wave_c_release_eval.json") or {}
    ram_wc = wc.get("rambler_zero_shot_beam4") or wc.get("rambler_zero_shot_greedy") or {}
    ram_tel = _load_telemetry("rambler_eval.json") or {}
    ram_p = REPO_ROOT / "results" / "rambler_eval.json"
    ram_leg = json.loads(ram_p.read_text(encoding="utf-8")) if ram_p.is_file() else {}
    ram = ram_wc or ram_tel or ram_leg
    vash = (s2.get("benchmarks") or {}).get("vashantor_dialect_bn") or {}
    by_reg = vash.get("by_region") or {}
    beats_t5 = {
        r: bool(by_reg.get(r, {}).get("cer_pct", 999.0) < ref_cer)
        for r, ref_cer in BANGLAT5_VASHANTOR_CER.items()
        if r in by_reg
    }
    gates = {
        "zero_leakage": int(s2.get("leakage_violations", 0)) == 0,
        "loop2_region_acc_ge_80": float(s2.get("loop2_region_id_acc_pct", 0.0)) >= 80.0,
        "beats_banglat5_regions": beats_t5,
    }
    return {
        "axis": 4,
        "name": "sense_multitask_and_dialects",
        "status": "ok" if s2 else "pending_colab_telemetry",
        "gates": gates,
        "metrics": {
            "gpu": s2.get("gpu"),
            "training_mode": s2.get("training_mode", "region_head"),
            "params": s2.get("params"),
            "loop2_region_id_acc_pct": s2.get("loop2_region_id_acc_pct"),
            "loop2_per_region_pct": s2.get("loop2_region_per_region_pct"),
            "benchmarks": s2.get("benchmarks", {}),
            "new_modes_v2_benchmarks": s2.get("new_modes_v2_benchmarks", {}),
            "rambler_zero_shot": {
                "before_wer_pct": ram.get("before_wer_pct"),
                "after_wer_pct": ram.get("after_wer_pct"),
                "after_cer_pct": ram.get("after_cer_pct"),
            },
            "export_pure_int8": s2.get("export_pure_int8", {}),
        },
    }
