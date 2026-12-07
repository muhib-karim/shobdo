#!/usr/bin/env python3
"""Generate and CI-verify results/telemetry/statistical_audit_v1.json from committed Shobdo telemetry.

Zero-fabrication scientific audit combining:
  - Exact Wilson 95% confidence intervals for binomial proportions across Voice, Sense, and Read
  - Two-proportion z-tests, exact IEEE-754 p-values, Newcombe-Wilson 95% CIs, Cohen's h & Holm-Bonferroni
  - Deterministic seeded paired bootstrap 95% CIs & exact sign-flip permutation p-values
  - Log-log power-law scaling fits (Sense looped-encoder depth, training steps, Ear streaming data scale)
  - AutoResearch ledger trajectory efficiency (KEEP/DISCARD rates, GPU budget, progress per GPU-hour)
  - Formal multi-objective Pareto frontiers, hypervolume, cross-modal edge efficiency & FP32->INT8 parity

Usage:
  python3 scripts/run_statistical_audit.py --output results/telemetry/statistical_audit_v1.json
  python3 scripts/run_statistical_audit.py --output results/telemetry/statistical_audit_v1.json --check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.pareto import (  # noqa: E402
    PUBLISHED_BANGLAT5_REF,
    build_cross_modal_edge_profile,
    build_quantization_sensitivity_summary,
)
from bench.statistics import (  # noqa: E402
    analyze_autoresearch_ledger,
    fit_power_law_scaling,
    holm_bonferroni_adjust,
    paired_bootstrap_ci,
    pct_to_count,
    sanitize_finite,
    two_proportion_z_test,
    wilson_ci,
)

DEFAULT_OUTPUT = REPO_ROOT / "results" / "telemetry" / "statistical_audit_v1.json"

CONTRAST_ORDER = (
    "alveolar_r",
    "dental_d",
    "dental_t",
    "retroflex_d",
    "retroflex_flap",
    "retroflex_t",
)
VASHANTOR_REGIONS = ("Barishal", "Chittagong", "Mymensingh", "Noakhali", "Sylhet")
OCR_SPLITS = (
    "ui_screenshots",
    "printed_multifont",
    "bengali_ocr_synthetic_test",
    "bn_htrd_handwritten",
)
INPUT_REL_PATHS = (
    "autoresearch/results.tsv",
    "results/rambler_eval.json",
    "results/sense_summary.json",
    "results/telemetry/ar_read_002/read_v1.json",
    "results/telemetry/ar_sense_003/sense_v2.json",
    "results/telemetry/ar_voice_003/voice_v2.json",
    "results/telemetry/bench_v1.json",
    "results/telemetry/ear_v1.json",
    "results/telemetry/edge_quant.json",
    "results/telemetry/read_v1.json",
    "results/telemetry/sense_v2.json",
    "results/telemetry/voice_v2.json",
    "results/telemetry/voice_v2_reeval.json",
    "results/telemetry/wave_c_release_eval.json",
    "results/voice_summary.json",
    "web/models/manifest.v2.json",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required telemetry artifact missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _contrast_wilson_block(block: dict[str, Any], source: str) -> dict[str, Any]:
    accs = block.get("contrast_accuracy_pct") or {}
    counts = block.get("contrast_counts") or {}
    out: dict[str, Any] = {
        "n_sentences": int(block["n_sentences"]),
        "per_pct": float(block["per_pct"]),
        "cer_pct": float(block["cer_pct"]),
        "wer_pct": float(block["wer_pct"]),
        "source": source,
        "contrasts": {},
    }
    for name in CONTRAST_ORDER:
        if name in accs and name in counts:
            n = int(counts[name])
            k = pct_to_count(float(accs[name]), n)
            ci = wilson_ci(k, n)
            ci["reported_pct"] = float(accs[name])
            out["contrasts"][name] = ci
    return out


def _compare_contrast_blocks(
    block_a: dict[str, Any],
    block_b: dict[str, Any],
    *,
    label_a: str,
    label_b: str,
    source: str,
) -> dict[str, Any]:
    accs_a = block_a.get("contrast_accuracy_pct") or {}
    cnts_a = block_a.get("contrast_counts") or {}
    accs_b = block_b.get("contrast_accuracy_pct") or {}
    cnts_b = block_b.get("contrast_counts") or {}

    keys = [c for c in CONTRAST_ORDER if c in accs_a and c in cnts_a and c in accs_b and c in cnts_b]
    raw_tests: dict[str, dict[str, Any]] = {}
    p_vals: list[float] = []
    for c in keys:
        n1, n2 = int(cnts_a[c]), int(cnts_b[c])
        k1 = pct_to_count(float(accs_a[c]), n1)
        k2 = pct_to_count(float(accs_b[c]), n2)
        res = two_proportion_z_test(k1, n1, k2, n2)
        raw_tests[c] = res
        p_vals.append(float(res["p_value"]))

    adj = holm_bonferroni_adjust(p_vals)
    for c, p_adj in zip(keys, adj):
        raw_tests[c]["p_value_holm_bonferroni"] = p_adj
        raw_tests[c]["significant_05_holm"] = bool(p_adj < 0.05)

    return {
        "arm_a": label_a,
        "arm_b": label_b,
        "source": source,
        "contrasts": raw_tests,
    }


def _apply_holm_to_dict(tests: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    keys = list(tests.keys())
    adj = holm_bonferroni_adjust([float(tests[k]["p_value"]) for k in keys])
    for k, p_adj in zip(keys, adj):
        tests[k]["p_value_holm_bonferroni"] = p_adj
        tests[k]["significant_05_holm"] = bool(p_adj < 0.05)
    return tests


def _region_wilson_block(vash_block: dict[str, Any], source: str) -> dict[str, Any]:
    n_tot = int(vash_block["n"])
    k_tot = pct_to_count(float(vash_block["region_acc_pct"]), n_tot)
    overall_ci = wilson_ci(k_tot, n_tot)
    overall_ci["reported_pct"] = float(vash_block["region_acc_pct"])

    by_reg_ci: dict[str, Any] = {}
    by_reg = vash_block.get("by_region") or {}
    for reg in VASHANTOR_REGIONS:
        if reg in by_reg:
            rn = int(by_reg[reg]["n"])
            rk = pct_to_count(float(by_reg[reg]["region_acc_pct"]), rn)
            rci = wilson_ci(rk, rn)
            rci["reported_pct"] = float(by_reg[reg]["region_acc_pct"])
            rci["cer_pct"] = float(by_reg[reg]["cer_pct"])
            by_reg_ci[reg] = rci
    return {
        "source": source,
        "overall_region_id": overall_ci,
        "by_region": by_reg_ci,
    }


def _ocr_exact_wilson_block(splits_dict: dict[str, Any], source: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for sp in OCR_SPLITS:
        if sp in splits_dict:
            row = splits_dict[sp]
            n = int(row["n"])
            k = pct_to_count(float(row["exact_pct"]), n)
            ci = wilson_ci(k, n)
            ci["reported_pct"] = float(row["exact_pct"])
            ci["cer_pct"] = float(row["cer_pct"])
            ci["source"] = source
            out[sp] = ci
    return out


def build_statistical_audit(repo_root: Path | str = REPO_ROOT) -> dict[str, Any]:
    """Build the complete deterministic statistical, scaling-law, and Pareto audit dictionary."""
    root = Path(repo_root)
    tdir = root / "results" / "telemetry"

    # 1. Deterministic SHA-256 input provenance
    input_provenance: dict[str, dict[str, Any]] = {}
    for rel in sorted(INPUT_REL_PATHS):
        p = root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Expected committed telemetry input missing: {rel}")
        input_provenance[rel] = {
            "bytes": p.stat().st_size,
            "sha256": _sha256_file(p),
        }

    voice_v2 = _load_json(tdir / "voice_v2.json")
    voice_reeval = _load_json(tdir / "voice_v2_reeval.json")
    voice_ar003 = _load_json(tdir / "ar_voice_003" / "voice_v2.json")
    sense_v2 = _load_json(tdir / "sense_v2.json")
    sense_ar003 = _load_json(tdir / "ar_sense_003" / "sense_v2.json")
    ear_v1 = _load_json(tdir / "ear_v1.json")
    read_v1 = _load_json(tdir / "read_v1.json")
    read_ar002 = _load_json(tdir / "ar_read_002" / "read_v1.json")
    wave_c = _load_json(tdir / "wave_c_release_eval.json")
    voice_summary = _load_json(root / "results" / "voice_summary.json")
    sense_summary = _load_json(root / "results" / "sense_summary.json")
    rambler_eval = _load_json(root / "results" / "rambler_eval.json")

    # -------------------------------------------------------------------------
    # 2. Exact Wilson 95% CIs across all binomial proportions
    # -------------------------------------------------------------------------
    v_reeval_asr = voice_reeval["bangla_asr_untruncated"]
    voice_phonology_cis = {
        "voice_v2_reeval_bangla_asr": {
            "human_studio_ref_overall": _contrast_wilson_block(
                v_reeval_asr["human_studio_ref"]["overall"],
                "results/telemetry/voice_v2_reeval.json#bangla_asr_untruncated.human_studio_ref.overall",
            ),
            "lite_v2_safe_int8_overall": _contrast_wilson_block(
                v_reeval_asr["lite_v2_safe_int8"]["overall"],
                "results/telemetry/voice_v2_reeval.json#bangla_asr_untruncated.lite_v2_safe_int8.overall",
            ),
            "pro_a_safe_int8_overall": _contrast_wilson_block(
                v_reeval_asr["pro_a_safe_int8"]["overall"],
                "results/telemetry/voice_v2_reeval.json#bangla_asr_untruncated.pro_a_safe_int8.overall",
            ),
            "pro_a_safe_int8_bn_in": _contrast_wilson_block(
                v_reeval_asr["pro_a_safe_int8"]["by_locale"]["bn-IN"],
                "results/telemetry/voice_v2_reeval.json#bangla_asr_untruncated.pro_a_safe_int8.by_locale.bn-IN",
            ),
            "pro_a_safe_int8_bn_bd": _contrast_wilson_block(
                v_reeval_asr["pro_a_safe_int8"]["by_locale"]["bn-BD"],
                "results/telemetry/voice_v2_reeval.json#bangla_asr_untruncated.pro_a_safe_int8.by_locale.bn-BD",
            ),
            "lite_v2_safe_int8_bn_in": _contrast_wilson_block(
                v_reeval_asr["lite_v2_safe_int8"]["by_locale"]["bn-IN"],
                "results/telemetry/voice_v2_reeval.json#bangla_asr_untruncated.lite_v2_safe_int8.by_locale.bn-IN",
            ),
            "lite_v2_safe_int8_bn_bd": _contrast_wilson_block(
                v_reeval_asr["lite_v2_safe_int8"]["by_locale"]["bn-BD"],
                "results/telemetry/voice_v2_reeval.json#bangla_asr_untruncated.lite_v2_safe_int8.by_locale.bn-BD",
            ),
        },
        "voice_v2_lesion_sweep": {
            "baseline": _contrast_wilson_block(
                voice_v2["lesion_sweep"]["baseline"],
                "results/telemetry/voice_v2.json#lesion_sweep.baseline",
            ),
            "mute_encoder_attentions": _contrast_wilson_block(
                voice_v2["lesion_sweep"]["ablations"]["mute_encoder_attentions"],
                "results/telemetry/voice_v2.json#lesion_sweep.ablations.mute_encoder_attentions",
            ),
            "mute_acoustic_1_to_3_conv_ffn": _contrast_wilson_block(
                voice_v2["lesion_sweep"]["ablations"]["mute_acoustic_1_to_3_conv_ffn"],
                "results/telemetry/voice_v2.json#lesion_sweep.ablations.mute_acoustic_1_to_3_conv_ffn",
            ),
        },
        "ar_voice_003_untruncated": {
            "lite_v2_fp32_overall": _contrast_wilson_block(
                voice_ar003["lite_v2"]["eval"]["bangla_asr_fp32"]["overall"],
                "results/telemetry/ar_voice_003/voice_v2.json#lite_v2.eval.bangla_asr_fp32.overall",
            ),
            "pro_a_fp32_overall": _contrast_wilson_block(
                voice_ar003["pro_a_sf_plus"]["eval"]["bangla_asr_fp32"]["overall"],
                "results/telemetry/ar_voice_003/voice_v2.json#pro_a_sf_plus.eval.bangla_asr_fp32.overall",
            ),
            "lite_v2_safe_int8_matched80": _contrast_wilson_block(
                voice_ar003["lite_v2"]["eval"]["bangla_asr_safe_int8"],
                "results/telemetry/ar_voice_003/voice_v2.json#lite_v2.eval.bangla_asr_safe_int8",
            ),
            "pro_a_safe_int8_matched80": _contrast_wilson_block(
                voice_ar003["pro_a_sf_plus"]["eval"]["bangla_asr_safe_int8"],
                "results/telemetry/ar_voice_003/voice_v2.json#pro_a_sf_plus.eval.bangla_asr_safe_int8",
            ),
        },
        "voice_v01_ablations": {
            key: _contrast_wilson_block(
                voice_summary["asr_eval"][key]["overall"],
                f"results/voice_summary.json#asr_eval.{key}.overall",
            )
            for key in ("human_recordings", "ablation_plain_3k", "ablation_naive_3k", "shobdo_v01_polish")
        },
    }

    # Alignment yields
    kept_counts = voice_summary["import"]["kept"]
    n_train_total = int(sum(kept_counts["train"].values()))
    n_val_total = int(sum(kept_counts["validation"].values()))
    n_test_total = int(sum(kept_counts["test"].values()))
    al_naive = voice_summary["alignment_naive"]["counts"]
    al_v01 = voice_summary["alignment_phonological_v01"]["counts"]
    al_v02 = voice_summary["alignment_phonological"]["counts"]
    v2_lift = voice_v2["phonology_v2_alignment_lift"]
    n_lift = int(v2_lift["n_clips"])
    k_lift_v1 = pct_to_count(float(v2_lift["v1_accept_pct"]), n_lift)
    k_lift_v2 = pct_to_count(float(v2_lift["v2_accept_pct"]), n_lift)

    voice_alignment_cis = {
        "indictts_train": {
            "naive": wilson_ci(int(al_naive["train"]), n_train_total),
            "phonological_v01": wilson_ci(int(al_v01["train"]), n_train_total),
            "phonological_v02": wilson_ci(int(al_v02["train"]), n_train_total),
            "source": "results/voice_summary.json",
        },
        "indictts_validation": {
            "naive": wilson_ci(int(al_naive["validation"]), n_val_total),
            "phonological_v01": wilson_ci(int(al_v01["validation"]), n_val_total),
            "phonological_v02": wilson_ci(int(al_v02["validation"]), n_val_total),
            "source": "results/voice_summary.json",
        },
        "indictts_test": {
            "naive": wilson_ci(int(al_naive["test"]), n_test_total),
            "phonological_v01": wilson_ci(int(al_v01["test"]), n_test_total),
            "phonological_v02": wilson_ci(int(al_v02["test"]), n_test_total),
            "source": "results/voice_summary.json",
        },
        "voice_v2_phonology_lift": {
            "phonology_v1": wilson_ci(k_lift_v1, n_lift),
            "phonology_v2": wilson_ci(k_lift_v2, n_lift),
            "source": "results/telemetry/voice_v2.json#phonology_v2_alignment_lift",
        },
    }

    # Sense region classification & task exact match CIs
    sense_region_cis = {
        "sense_v2_vashantor_bn": _region_wilson_block(
            sense_v2["benchmarks"]["vashantor_dialect_bn"],
            "results/telemetry/sense_v2.json#benchmarks.vashantor_dialect_bn",
        ),
        "sense_v2_vashantor_bl": _region_wilson_block(
            sense_v2["benchmarks"]["vashantor_dialect_bl"],
            "results/telemetry/sense_v2.json#benchmarks.vashantor_dialect_bl",
        ),
        "sense_v2_vashantor_bn_beam4": _region_wilson_block(
            sense_v2["advanced_ablations"]["beam_search_eval"]["vashantor_dialect_bn_beam4"],
            "results/telemetry/sense_v2.json#advanced_ablations.beam_search_eval.vashantor_dialect_bn_beam4",
        ),
        "sense_v03_vashantor_bn": _region_wilson_block(
            sense_summary["benchmarks"]["vashantor_dialect_bn"],
            "results/sense_summary.json#benchmarks.vashantor_dialect_bn",
        ),
        "sense_v03_vashantor_bl": _region_wilson_block(
            sense_summary["benchmarks"]["vashantor_dialect_bl"],
            "results/sense_summary.json#benchmarks.vashantor_dialect_bl",
        ),
        "ar_sense_003_vashantor_bn": _region_wilson_block(
            sense_ar003["benchmarks"]["vashantor_dialect_bn"],
            "results/telemetry/ar_sense_003/sense_v2.json#benchmarks.vashantor_dialect_bn",
        ),
    }

    sense_exact_cis: dict[str, Any] = {}
    for task_k in ("banglatlit_bn", "aksharantar_bn", "code_mix", "asr_fix"):
        blk = sense_v2["benchmarks"][task_k]
        tn = int(blk["n"])
        tk = pct_to_count(float(blk["exact_pct"]), tn)
        ci = wilson_ci(tk, tn)
        ci["reported_pct"] = float(blk["exact_pct"])
        ci["cer_pct"] = float(blk["cer_pct"])
        ci["source"] = f"results/telemetry/sense_v2.json#benchmarks.{task_k}"
        sense_exact_cis[f"sense_v2_{task_k}"] = ci
    for mode_k in ("<punct>", "<norm>"):
        blk = sense_v2["new_modes_v2_benchmarks"][mode_k]
        tn = int(blk["n"])
        tk = pct_to_count(float(blk["exact_pct"]), tn)
        ci = wilson_ci(tk, tn)
        ci["reported_pct"] = float(blk["exact_pct"])
        ci["cer_pct"] = float(blk["cer_pct"])
        ci["source"] = f"results/telemetry/sense_v2.json#new_modes_v2_benchmarks.{mode_k}"
        sense_exact_cis[f"sense_v2_mode_{mode_k.strip('<>')}"] = ci
    ram_n = int(rambler_eval["n"])
    ram_k = pct_to_count(float(rambler_eval["after_exact_pct"]), ram_n)
    ram_ci = wilson_ci(ram_k, ram_n)
    ram_ci["reported_pct"] = float(rambler_eval["after_exact_pct"])
    ram_ci["after_cer_pct"] = float(rambler_eval["after_cer_pct"])
    ram_ci["after_wer_pct"] = float(rambler_eval["after_wer_pct"])
    ram_ci["source"] = "results/rambler_eval.json"
    sense_exact_cis["rambler_zero_shot_beam4"] = ram_ci

    # Read OCR exact match & Wave C cross-modal bypass CIs
    wave_c_r2s = wave_c["cross_modal_read_to_sense"]
    wave_c_ocr_cis: dict[str, Any] = {}
    for sp in ("printed_multifont", "bengali_ocr_synthetic_test"):
        blk = wave_c_r2s[sp]
        nb = int(blk["before"]["n"])
        kb = pct_to_count(float(blk["before"]["exact_pct"]), nb)
        na = int(blk["after_sense_fix"]["n"])
        ka = pct_to_count(float(blk["after_sense_fix"]["exact_pct"]), na)
        n_byp = int(blk["bypassed_count"])
        wave_c_ocr_cis[sp] = {
            "before_exact_match": wilson_ci(kb, nb),
            "after_sense_fix_exact_match": wilson_ci(ka, na),
            "confidence_gate_bypass_rate": wilson_ci(n_byp, nb),
            "source": f"results/telemetry/wave_c_release_eval.json#cross_modal_read_to_sense.{sp}",
        }

    read_ocr_cis = {
        "read_v2_int8": _ocr_exact_wilson_block(
            read_v1["benchmarks_int8"], "results/telemetry/read_v1.json#benchmarks_int8"
        ),
        "read_v2_fp32": _ocr_exact_wilson_block(
            read_v1["benchmarks_fp32"], "results/telemetry/read_v1.json#benchmarks_fp32"
        ),
        "tesseract_5_ben": _ocr_exact_wilson_block(
            read_v1["tesseract_ben_baseline"], "results/telemetry/read_v1.json#tesseract_ben_baseline"
        ),
        "exp_read_002_int8": _ocr_exact_wilson_block(
            read_ar002["benchmarks_int8"], "results/telemetry/ar_read_002/read_v1.json#benchmarks_int8"
        ),
        "wave_c_read_to_sense_n200": wave_c_ocr_cis,
    }

    # -------------------------------------------------------------------------
    # 3. Formal two-proportion z-tests, Newcombe-Wilson CIs, Cohen's h & Holm
    # -------------------------------------------------------------------------
    alignment_tests = {
        "indictts_train_phon_v02_vs_naive": two_proportion_z_test(
            int(al_v02["train"]), n_train_total, int(al_naive["train"]), n_train_total
        ),
        "indictts_train_phon_v02_vs_v01": two_proportion_z_test(
            int(al_v02["train"]), n_train_total, int(al_v01["train"]), n_train_total
        ),
        "indictts_test_phon_v02_vs_naive": two_proportion_z_test(
            int(al_v02["test"]), n_test_total, int(al_naive["test"]), n_test_total
        ),
        "voice_v2_phon_v2_vs_v1_n240": two_proportion_z_test(k_lift_v2, n_lift, k_lift_v1, n_lift),
    }
    _apply_holm_to_dict(alignment_tests)

    # Sense v2 vs v0.3 region ID tests (overall BN, overall BL, + 5 regions)
    s2_vbn = sense_v2["benchmarks"]["vashantor_dialect_bn"]
    s03_vbn = sense_summary["benchmarks"]["vashantor_dialect_bn"]
    s2_vbl = sense_v2["benchmarks"]["vashantor_dialect_bl"]
    s03_vbl = sense_summary["benchmarks"]["vashantor_dialect_bl"]
    sense_region_tests: dict[str, Any] = {
        "overall_vashantor_bn": two_proportion_z_test(
            pct_to_count(float(s2_vbn["region_acc_pct"]), int(s2_vbn["n"])),
            int(s2_vbn["n"]),
            pct_to_count(float(s03_vbn["region_acc_pct"]), int(s03_vbn["n"])),
            int(s03_vbn["n"]),
        ),
        "overall_vashantor_bl": two_proportion_z_test(
            pct_to_count(float(s2_vbl["region_acc_pct"]), int(s2_vbl["n"])),
            int(s2_vbl["n"]),
            pct_to_count(float(s03_vbl["region_acc_pct"]), int(s03_vbl["n"])),
            int(s03_vbl["n"]),
        ),
    }
    sense_region_per_region_tests: dict[str, Any] = {}
    for reg in VASHANTOR_REGIONS:
        n2_r, n03_r = int(s2_vbn["by_region"][reg]["n"]), int(s03_vbn["by_region"][reg]["n"])
        k2_r = pct_to_count(float(s2_vbn["by_region"][reg]["region_acc_pct"]), n2_r)
        k03_r = pct_to_count(float(s03_vbn["by_region"][reg]["region_acc_pct"]), n03_r)
        sense_region_per_region_tests[reg] = two_proportion_z_test(k2_r, n2_r, k03_r, n03_r)
    _apply_holm_to_dict(sense_region_per_region_tests)

    # Read OCR exact match vs Tesseract 5 ben
    read_vs_tess_tests: dict[str, Any] = {}
    for sp in OCR_SPLITS:
        sh = read_v1["benchmarks_int8"][sp]
        ts = read_v1["tesseract_ben_baseline"][sp]
        n1, n2 = int(sh["n"]), int(ts["n"])
        k1, k2 = pct_to_count(float(sh["exact_pct"]), n1), pct_to_count(float(ts["exact_pct"]), n2)
        read_vs_tess_tests[sp] = two_proportion_z_test(k1, n1, k2, n2)
    _apply_holm_to_dict(read_vs_tess_tests)

    # Read v2 (EXP-READ-003) vs EXP-READ-002 exact match improvement
    read_v2_vs_002_tests: dict[str, Any] = {}
    for sp in ("ui_screenshots", "printed_multifont", "bengali_ocr_synthetic_test"):
        r3 = read_v1["benchmarks_int8"][sp]
        r2 = read_ar002["benchmarks_int8"][sp]
        n1, n2 = int(r3["n"]), int(r2["n"])
        k1, k2 = pct_to_count(float(r3["exact_pct"]), n1), pct_to_count(float(r2["exact_pct"]), n2)
        read_v2_vs_002_tests[sp] = two_proportion_z_test(k1, n1, k2, n2)
    _apply_holm_to_dict(read_v2_vs_002_tests)

    # Read v2 INT8 vs FP32 exact-match parity
    read_int8_parity_tests: dict[str, Any] = {}
    for sp in OCR_SPLITS:
        i8 = read_v1["benchmarks_int8"][sp]
        fp = read_v1["benchmarks_fp32"][sp]
        n1, n2 = int(i8["n"]), int(fp["n"])
        k1, k2 = pct_to_count(float(i8["exact_pct"]), n1), pct_to_count(float(fp["exact_pct"]), n2)
        read_int8_parity_tests[sp] = two_proportion_z_test(k1, n1, k2, n2)
    _apply_holm_to_dict(read_int8_parity_tests)

    hypothesis_tests = {
        "voice_alignment_lift": alignment_tests,
        "voice_v2_pro_vs_human_contrasts": _compare_contrast_blocks(
            v_reeval_asr["pro_a_safe_int8"]["overall"],
            v_reeval_asr["human_studio_ref"]["overall"],
            label_a="pro_a_safe_int8",
            label_b="human_studio_ref",
            source="results/telemetry/voice_v2_reeval.json",
        ),
        "voice_v2_lite_vs_human_contrasts": _compare_contrast_blocks(
            v_reeval_asr["lite_v2_safe_int8"]["overall"],
            v_reeval_asr["human_studio_ref"]["overall"],
            label_a="lite_v2_safe_int8",
            label_b="human_studio_ref",
            source="results/telemetry/voice_v2_reeval.json",
        ),
        "voice_v2_pro_vs_lite_contrasts": _compare_contrast_blocks(
            v_reeval_asr["pro_a_safe_int8"]["overall"],
            v_reeval_asr["lite_v2_safe_int8"]["overall"],
            label_a="pro_a_safe_int8",
            label_b="lite_v2_safe_int8",
            source="results/telemetry/voice_v2_reeval.json",
        ),
        "voice_v01_articulatory_vs_plain_contrasts": _compare_contrast_blocks(
            voice_summary["asr_eval"]["shobdo_v01_polish"]["overall"],
            voice_summary["asr_eval"]["ablation_plain_3k"]["overall"],
            label_a="shobdo_v01_polish",
            label_b="ablation_plain_3k",
            source="results/voice_summary.json",
        ),
        "voice_v2_lesion_encoder_attn_vs_baseline": _compare_contrast_blocks(
            voice_v2["lesion_sweep"]["ablations"]["mute_encoder_attentions"],
            voice_v2["lesion_sweep"]["baseline"],
            label_a="mute_encoder_attentions",
            label_b="baseline",
            source="results/telemetry/voice_v2.json#lesion_sweep",
        ),
        "voice_v2_lesion_acoustic_convffn_vs_baseline": _compare_contrast_blocks(
            voice_v2["lesion_sweep"]["ablations"]["mute_acoustic_1_to_3_conv_ffn"],
            voice_v2["lesion_sweep"]["baseline"],
            label_a="mute_acoustic_1_to_3_conv_ffn",
            label_b="baseline",
            source="results/telemetry/voice_v2.json#lesion_sweep",
        ),
        "voice_v2_lite_safe_int8_vs_fp32_parity": _compare_contrast_blocks(
            voice_v2["lite_v2"]["eval"]["bangla_asr_safe_int8"],
            voice_v2["lite_v2"]["eval"]["bangla_asr_fp32_matched80"],
            label_a="lite_v2_safe_int8",
            label_b="lite_v2_fp32_matched80",
            source="results/telemetry/voice_v2.json#lite_v2",
        ),
        "voice_v2_pro_safe_int8_vs_fp32_parity": _compare_contrast_blocks(
            voice_v2["pro_a_sf_plus"]["eval"]["bangla_asr_safe_int8"],
            voice_v2["pro_a_sf_plus"]["eval"]["bangla_asr_fp32_matched80"],
            label_a="pro_a_safe_int8",
            label_b="pro_a_fp32_matched80",
            source="results/telemetry/voice_v2.json#pro_a_sf_plus",
        ),
        "ar_voice_003_lite_safe_int8_vs_fp32_parity": _compare_contrast_blocks(
            voice_ar003["lite_v2"]["eval"]["bangla_asr_safe_int8"],
            voice_ar003["lite_v2"]["eval"]["bangla_asr_fp32_matched80"],
            label_a="ar003_lite_safe_int8",
            label_b="ar003_lite_fp32_matched80",
            source="results/telemetry/ar_voice_003/voice_v2.json#lite_v2",
        ),
        "ar_voice_003_pro_safe_int8_vs_fp32_parity": _compare_contrast_blocks(
            voice_ar003["pro_a_sf_plus"]["eval"]["bangla_asr_safe_int8"],
            voice_ar003["pro_a_sf_plus"]["eval"]["bangla_asr_fp32_matched80"],
            label_a="ar003_pro_safe_int8",
            label_b="ar003_pro_fp32_matched80",
            source="results/telemetry/ar_voice_003/voice_v2.json#pro_a_sf_plus",
        ),
        "sense_v2_vs_v03_region_id": {
            "overall": sense_region_tests,
            "by_region_bn": sense_region_per_region_tests,
            "sources": ["results/telemetry/sense_v2.json", "results/sense_summary.json"],
        },
        "read_v2_vs_tesseract_exact_match": read_vs_tess_tests,
        "read_v2_vs_exp_read_002_exact_match": read_v2_vs_002_tests,
        "read_v2_int8_vs_fp32_exact_match_parity": read_int8_parity_tests,
    }

    # -------------------------------------------------------------------------
    # 4. Deterministic seeded paired bootstrap analyses (seed=20261206)
    # -------------------------------------------------------------------------
    voices = ("bd_female", "bd_male", "in_female", "in_male")
    pro_4v = [float(v_reeval_asr["pro_a_safe_int8"]["by_voice"][v]["per_pct"]) for v in voices]
    lite_4v = [float(v_reeval_asr["lite_v2_safe_int8"]["by_voice"][v]["per_pct"]) for v in voices]
    hum_4v = [float(v_reeval_asr["human_studio_ref"]["by_voice"][v]["per_pct"]) for v in voices]

    s03_5r = [float(s03_vbn["by_region"][r]["cer_pct"]) for r in VASHANTOR_REGIONS]
    s2b4_5r = [
        float(sense_v2["advanced_ablations"]["beam_search_eval"]["vashantor_dialect_bn_beam4"]["by_region"][r]["cer_pct"])
        for r in VASHANTOR_REGIONS
    ]
    bt5_5r = [float(PUBLISHED_BANGLAT5_REF["per_region"][r]["cer_pct"]) for r in VASHANTOR_REGIONS]

    read_4s_cer = [float(read_v1["benchmarks_int8"][sp]["cer_pct"]) for sp in OCR_SPLITS]
    tess_4s_cer = [float(read_v1["tesseract_ben_baseline"][sp]["cer_pct"]) for sp in OCR_SPLITS]
    read_4s_ms = [float(read_v1["benchmarks_int8"][sp]["ms_per_line_1t"]) for sp in OCR_SPLITS]
    tess_4s_ms = [float(read_v1["tesseract_ben_baseline"][sp]["ms_per_line"]) for sp in OCR_SPLITS]

    quant_summary = build_quantization_sensitivity_summary(root)
    shipped_q = [
        e
        for e in quant_summary["entries"]
        if e["matched_split"]
        and e["modality"] in ("voice", "sense", "read")
        and not e["id"].startswith("voice_v21_ar003")
    ]
    q_int8_vec = [float(e["int8_val"]) for e in shipped_q]
    q_fp32_vec = [float(e["fp32_val"]) for e in shipped_q]

    wc_e2s = wave_c["cross_modal_ear_to_sense"]
    wc_before_cer = [
        float(wc_e2s["subakko_bd_test"]["before"]["cer_pct"]),
        float(wc_e2s["fleurs_bn_test"]["before"]["cer_pct"]),
        float(wave_c_r2s["printed_multifont"]["before"]["cer_pct"]),
        float(wave_c_r2s["bengali_ocr_synthetic_test"]["before"]["cer_pct"]),
    ]
    wc_after_cer = [
        float(wc_e2s["subakko_bd_test"]["after_sense_fix"]["cer_pct"]),
        float(wc_e2s["fleurs_bn_test"]["after_sense_fix"]["cer_pct"]),
        float(wave_c_r2s["printed_multifont"]["after_sense_fix"]["cer_pct"]),
        float(wave_c_r2s["bengali_ocr_synthetic_test"]["after_sense_fix"]["cer_pct"]),
    ]

    paired_bootstrap_analyses = {
        "voice_v2_pro_minus_human_4voice_per": {
            "unit_of_analysis": "voice_stratum",
            "strata": list(voices),
            "source": "results/telemetry/voice_v2_reeval.json",
            **paired_bootstrap_ci(pro_4v, hum_4v),
        },
        "voice_v2_lite_minus_human_4voice_per": {
            "unit_of_analysis": "voice_stratum",
            "strata": list(voices),
            "source": "results/telemetry/voice_v2_reeval.json",
            **paired_bootstrap_ci(lite_4v, hum_4v),
        },
        "voice_v2_pro_minus_lite_4voice_per": {
            "unit_of_analysis": "voice_stratum",
            "strata": list(voices),
            "source": "results/telemetry/voice_v2_reeval.json",
            **paired_bootstrap_ci(pro_4v, lite_4v),
        },
        "sense_v03_minus_banglat5_5region_cer": {
            "unit_of_analysis": "vashantor_dialect_region",
            "strata": list(VASHANTOR_REGIONS),
            "sources": ["results/sense_summary.json", PUBLISHED_BANGLAT5_REF["source"]],
            **paired_bootstrap_ci(s03_5r, bt5_5r),
        },
        "sense_v2_beam4_minus_banglat5_5region_cer": {
            "unit_of_analysis": "vashantor_dialect_region",
            "strata": list(VASHANTOR_REGIONS),
            "sources": ["results/telemetry/sense_v2.json", PUBLISHED_BANGLAT5_REF["source"]],
            **paired_bootstrap_ci(s2b4_5r, bt5_5r),
        },
        "read_v2_minus_tesseract_4split_cer": {
            "unit_of_analysis": "ocr_benchmark_split",
            "strata": list(OCR_SPLITS),
            "source": "results/telemetry/read_v1.json",
            **paired_bootstrap_ci(read_4s_cer, tess_4s_cer),
        },
        "read_v2_minus_tesseract_4split_latency_ms": {
            "unit_of_analysis": "ocr_benchmark_split",
            "strata": list(OCR_SPLITS),
            "source": "results/telemetry/read_v1.json",
            **paired_bootstrap_ci(read_4s_ms, tess_4s_ms),
        },
        "quantization_int8_minus_fp32_10matched_tasks": {
            "unit_of_analysis": "matched_quantization_task",
            "strata": [e["id"] for e in shipped_q],
            "sources": [
                "results/telemetry/voice_v2.json",
                "results/telemetry/sense_v2.json",
                "results/telemetry/read_v1.json",
            ],
            **paired_bootstrap_ci(q_int8_vec, q_fp32_vec),
        },
        "wave_c_after_minus_before_4splits_cer": {
            "unit_of_analysis": "wave_c_cross_modal_split",
            "strata": [
                "ear_to_sense:subakko_bd_test",
                "ear_to_sense:fleurs_bn_test",
                "read_to_sense:printed_multifont",
                "read_to_sense:bengali_ocr_synthetic_test",
            ],
            "source": "results/telemetry/wave_c_release_eval.json",
            **paired_bootstrap_ci(wc_after_cer, wc_before_cer),
        },
    }

    # -------------------------------------------------------------------------
    # 5. Cross-modal & depth scaling laws (log-log power-law fits)
    # -------------------------------------------------------------------------
    s2_loops = sense_v2["advanced_ablations"]["loop_depth_ablation"]
    s03_loops = sense_summary["advanced_ablations"]["loop_depth_ablation"]
    s03_curve = [pt for pt in sense_summary["training_curve"] if int(pt["step"]) <= 18000]

    # Parse EXP-EAR-002 training hours from autoresearch/results.tsv description (`42.24h`)
    ar_ledger = analyze_autoresearch_ledger(root / "autoresearch" / "results.tsv")
    tsv_lines = (root / "autoresearch" / "results.tsv").read_text(encoding="utf-8").splitlines()[1:]
    ear_v10_hours = None
    ear_v10_cer = None
    for line in tsv_lines:
        cols = line.split("\t")
        if cols and cols[0].strip() == "EXP-EAR-002":
            ear_v10_cer = float(cols[6])
            m_h = re.search(r"([0-9]+(?:\.[0-9]+)?)h", cols[10])
            if m_h:
                ear_v10_hours = float(m_h.group(1))
            break
    ear_v12_hours = float(ear_v1["train_hours"])
    ear_v12_b8_cer = float(ear_v1["benchmarks_streaming_int8"]["subakko_bd_test"]["beam8_cer_pct"])
    ear_v12_greedy_cer = float(ear_v1["benchmarks_streaming_int8"]["subakko_bd_test"]["cer_pct"])

    scaling_laws = {
        "sense_v2_looped_encoder_depth": {
            "source": "results/telemetry/sense_v2.json#advanced_ablations.loop_depth_ablation",
            "effective_encoder_layers": [int(r["effective_encoder_layers"]) for r in s2_loops],
            "banglatlit_cer_power_law": fit_power_law_scaling(
                [float(r["effective_encoder_layers"]) for r in s2_loops],
                [float(r["banglatlit_cer_pct"]) for r in s2_loops],
            ),
            "vashantor_cer_power_law": fit_power_law_scaling(
                [float(r["effective_encoder_layers"]) for r in s2_loops],
                [float(r["vashantor_cer_pct"]) for r in s2_loops],
            ),
            "loop_linear_cka_transitions": sense_v2["interpretability"]["loop_cka_steps"],
        },
        "sense_v03_looped_encoder_depth": {
            "source": "results/sense_summary.json#advanced_ablations.loop_depth_ablation",
            "effective_encoder_layers": [int(r["effective_encoder_layers"]) for r in s03_loops],
            "banglatlit_cer_power_law": fit_power_law_scaling(
                [float(r["effective_encoder_layers"]) for r in s03_loops],
                [float(r["banglatlit_cer_pct"]) for r in s03_loops],
            ),
            "vashantor_cer_power_law": fit_power_law_scaling(
                [float(r["effective_encoder_layers"]) for r in s03_loops],
                [float(r["vashantor_cer_pct"]) for r in s03_loops],
            ),
        },
        "sense_v03_training_steps_val_nll": {
            "source": "results/sense_summary.json#training_curve (steps 2000..18000)",
            "val_nll_power_law": fit_power_law_scaling(
                [float(pt["step"]) for pt in s03_curve],
                [float(pt["val_nll"]) for pt in s03_curve],
            ),
        },
        "ear_streaming_scale_trajectory": {
            "source": "autoresearch/results.tsv (EXP-EAR-002) + results/telemetry/ear_v1.json (EXP-EAR-004)",
            "v1_0_train_hours": ear_v10_hours,
            "v1_2_train_hours": ear_v12_hours,
            "data_scale_multiplier": round(ear_v12_hours / ear_v10_hours, 4) if ear_v10_hours else None,
            "v1_0_subakko_stream_int8_cer_pct": ear_v10_cer,
            "v1_2_subakko_stream_int8_greedy_cer_pct": ear_v12_greedy_cer,
            "v1_2_subakko_stream_int8_beam8_cer_pct": ear_v12_b8_cer,
            "two_point_effective_exponent_beam8": (
                round(-math.log(ear_v12_b8_cer / ear_v10_cer) / math.log(ear_v12_hours / ear_v10_hours), 6)
                if ear_v10_hours and ear_v10_cer
                else None
            ),
            "note": "Joint data (42.24h->74.52h) + architectural (3-stage causal stem caches + cache_len + Beam-8) scaling gain.",
        },
    }

    # -------------------------------------------------------------------------
    # 6. Cross-modal edge Pareto profile & headline findings
    # -------------------------------------------------------------------------
    edge_pareto = build_cross_modal_edge_profile(root)

    headline_findings = {
        "voice_alignment_lift_train": {
            "naive_pct": voice_alignment_cis["indictts_train"]["naive"]["pct"],
            "phonological_v02_pct": voice_alignment_cis["indictts_train"]["phonological_v02"]["pct"],
            "diff_pct": alignment_tests["indictts_train_phon_v02_vs_naive"]["diff_pct"],
            "z_stat": alignment_tests["indictts_train_phon_v02_vs_naive"]["z_stat"],
            "log10_p_value": alignment_tests["indictts_train_phon_v02_vs_naive"]["log10_p_value"],
            "cohens_h": alignment_tests["indictts_train_phon_v02_vs_naive"]["cohens_h"],
        },
        "voice_v2_pro_vs_human_dental_alveolar": {
            "alveolar_r_diff_pct": hypothesis_tests["voice_v2_pro_vs_human_contrasts"]["contrasts"]["alveolar_r"]["diff_pct"],
            "alveolar_r_p_holm": hypothesis_tests["voice_v2_pro_vs_human_contrasts"]["contrasts"]["alveolar_r"]["p_value_holm_bonferroni"],
            "dental_d_diff_pct": hypothesis_tests["voice_v2_pro_vs_human_contrasts"]["contrasts"]["dental_d"]["diff_pct"],
            "dental_d_p_holm": hypothesis_tests["voice_v2_pro_vs_human_contrasts"]["contrasts"]["dental_d"]["p_value_holm_bonferroni"],
            "dental_t_diff_pct": hypothesis_tests["voice_v2_pro_vs_human_contrasts"]["contrasts"]["dental_t"]["diff_pct"],
            "dental_t_p_holm": hypothesis_tests["voice_v2_pro_vs_human_contrasts"]["contrasts"]["dental_t"]["p_value_holm_bonferroni"],
            "per_4voice_mean_diff_pp": paired_bootstrap_analyses["voice_v2_pro_minus_human_4voice_per"]["diff_mean"],
        },
        "sense_v2_region_id_and_scaling": {
            "vashantor_bn_region_acc_pct": sense_region_cis["sense_v2_vashantor_bn"]["overall_region_id"]["pct"],
            "vashantor_bn_ci95_pct": [
                sense_region_cis["sense_v2_vashantor_bn"]["overall_region_id"]["ci_low_pct"],
                sense_region_cis["sense_v2_vashantor_bn"]["overall_region_id"]["ci_high_pct"],
            ],
            "noakhali_gain_vs_v03_pp": sense_region_per_region_tests["Noakhali"]["diff_pct"],
            "noakhali_p_value": sense_region_per_region_tests["Noakhali"]["p_value"],
            "loop_depth_banglatlit_alpha": scaling_laws["sense_v2_looped_encoder_depth"]["banglatlit_cer_power_law"]["exponent_alpha"],
            "loop_depth_banglatlit_r2": scaling_laws["sense_v2_looped_encoder_depth"]["banglatlit_cer_power_law"]["r_squared_loglog"],
            "disk_compression_vs_banglat5_247m": edge_pareto["shipped_modalities"]["sense_v2"]["efficiency_ratios"]["compression_ratio_vs_banglat5_247m_disk"],
        },
        "read_v2_vs_tesseract_dominance": {
            "printed_exact_diff_pct": read_vs_tess_tests["printed_multifont"]["diff_pct"],
            "printed_exact_p_holm": read_vs_tess_tests["printed_multifont"]["p_value_holm_bonferroni"],
            "printed_exact_cohens_h": read_vs_tess_tests["printed_multifont"]["cohens_h"],
            "synth_exact_diff_pct": read_vs_tess_tests["bengali_ocr_synthetic_test"]["diff_pct"],
            "synth_exact_cohens_h": read_vs_tess_tests["bengali_ocr_synthetic_test"]["cohens_h"],
            "pareto_dominates_tesseract_all_4_splits": all(
                edge_pareto["pareto_frontiers"]["read_vs_tesseract_by_split"][sp]["frontier_ids"]
                == ["shobdo_read_v2_int8"]
                for sp in OCR_SPLITS
            ),
        },
        "platform_edge_and_quantization": {
            "four_modality_default_lite_mb": edge_pareto["combined_platform_footprint"]["four_modality_default_lite_mb"],
            "max_shipped_shard_mb": edge_pareto["combined_platform_footprint"]["max_shipped_shard_mb"],
            "all_shards_under_30mb": edge_pareto["combined_platform_footprint"]["all_shards_under_30mb"],
            "zero_conv_integer": quant_summary["shipped_onnx_zero_conv_integer"],
            "matched_quant_mean_delta_pp": quant_summary["shipped_v1_mean_delta_pp"],
            "matched_quant_max_abs_drift_pp": quant_summary["shipped_v1_max_abs_drift_pp"],
            "autoresearch_total_gpu_hours": ar_ledger["total_gpu_budget_hours"],
            "autoresearch_overall_keep_rate_pct": ar_ledger["overall_keep_rate_pct"],
        },
    }

    payload = {
        "schema_version": 1,
        "generator": "scripts/run_statistical_audit.py",
        "input_provenance": input_provenance,
        "headline_findings": headline_findings,
        "wilson_confidence_intervals": {
            "voice_phonology_contrasts": voice_phonology_cis,
            "voice_alignment_yields": voice_alignment_cis,
            "sense_region_classification": sense_region_cis,
            "sense_task_exact_match": sense_exact_cis,
            "read_ocr_exact_match": read_ocr_cis,
        },
        "hypothesis_tests": hypothesis_tests,
        "paired_bootstrap_analyses": paired_bootstrap_analyses,
        "scaling_laws": scaling_laws,
        "autoresearch_trajectory": ar_ledger,
        "cross_modal_edge_pareto": edge_pareto,
        "quantization_sensitivity": quant_summary,
    }
    return sanitize_finite(payload)


def serialize_audit_json(payload: dict[str, Any]) -> str:
    """Serialize audit payload strictly with sorted keys, finite floats only, and trailing newline."""
    clean = sanitize_finite(payload)
    return json.dumps(clean, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Path to the Shobdo repository root",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Target JSON output path (default: results/telemetry/statistical_audit_v1.json)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify that --output matches deterministic regeneration byte-for-byte without modifying it",
    )
    args = parser.parse_args(argv)

    out_path = args.output if args.output.is_absolute() else (args.repo_root / args.output)
    payload = build_statistical_audit(args.repo_root)
    expected = serialize_audit_json(payload)

    if args.check:
        if not out_path.is_file():
            raise SystemExit(
                f"Statistical audit missing at {out_path}; run python3 scripts/run_statistical_audit.py --output {args.output}"
            )
        actual = out_path.read_text(encoding="utf-8")
        if actual != expected:
            raise SystemExit(
                f"Drift detected in {out_path}; run python3 scripts/run_statistical_audit.py --output {args.output}"
            )
        hf = payload["headline_findings"]
        print(
            f"[PASS] statistical audit verified ({out_path.name}, "
            f"{len(payload['input_provenance'])} inputs, "
            f"4-modality={hf['platform_edge_and_quantization']['four_modality_default_lite_mb']} MB, "
            f"max_quant_drift={hf['platform_edge_and_quantization']['matched_quant_max_abs_drift_pp']} pp)"
        )
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(expected, encoding="utf-8")
    hf = payload["headline_findings"]
    print(
        f"Wrote {out_path} ({len(expected):,} bytes, "
        f"{len(payload['input_provenance'])} inputs, "
        f"4-modality={hf['platform_edge_and_quantization']['four_modality_default_lite_mb']} MB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
