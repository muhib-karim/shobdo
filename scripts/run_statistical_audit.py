#!/usr/bin/env python3
"""Generate and CI-verify results/telemetry/statistical_audit_v1.json from committed Shobdo telemetry."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.pareto import PUBLISHED_BANGLAT5_REF, build_cross_modal_edge_profile, build_quantization_sensitivity_summary  # noqa: E402
from bench.statistics import (  # noqa: E402
    analyze_autoresearch_ledger, fit_power_law_scaling, holm_bonferroni_adjust,
    paired_bootstrap_ci, pct_to_count, sanitize_finite, two_proportion_z_test, wilson_ci,
)
from scripts._train_core import sha256_file as _sha256_file  # noqa: E402

DEFAULT_OUTPUT = REPO_ROOT / "results" / "telemetry" / "statistical_audit_v1.json"
CONTRAST_ORDER = ("alveolar_r", "dental_d", "dental_t", "retroflex_d", "retroflex_flap", "retroflex_t")
VASHANTOR_REGIONS = ("Barishal", "Chittagong", "Mymensingh", "Noakhali", "Sylhet")
OCR_SPLITS = ("ui_screenshots", "printed_multifont", "bengali_ocr_synthetic_test", "bn_htrd_handwritten")
INPUT_REL_PATHS = (
    "autoresearch/results.tsv", "results/rambler_eval.json", "results/sense_summary.json",
    "results/telemetry/bench_v1.json", "results/telemetry/ear_v1.json", "results/telemetry/edge_quant.json",
    "results/telemetry/read_v1.json", "results/telemetry/sense_v2.json", "results/telemetry/voice_v2.json",
    "results/telemetry/voice_v2_reeval.json", "results/telemetry/wave_c_release_eval.json",
    "results/voice_summary.json", "web/models/manifest.v2.json",
)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required telemetry artifact missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _contrast_wilson_block(block: dict[str, Any], source: str) -> dict[str, Any]:
    accs, counts = block.get("contrast_accuracy_pct") or {}, block.get("contrast_counts") or {}
    out: dict[str, Any] = {
        "n_sentences": int(block["n_sentences"]), "per_pct": float(block["per_pct"]),
        "cer_pct": float(block["cer_pct"]), "wer_pct": float(block["wer_pct"]),
        "source": source, "contrasts": {},
    }
    for name in CONTRAST_ORDER:
        if name in accs and name in counts:
            n = int(counts[name])
            ci = wilson_ci(pct_to_count(float(accs[name]), n), n)
            ci["reported_pct"] = float(accs[name])
            out["contrasts"][name] = ci
    return out


def _apply_holm_to_dict(tests: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    keys = list(tests.keys())
    for k, p_adj in zip(keys, holm_bonferroni_adjust([float(tests[k]["p_value"]) for k in keys])):
        tests[k]["p_value_holm_bonferroni"] = p_adj
        tests[k]["significant_05_holm"] = bool(p_adj < 0.05)
    return tests


def _compare_contrast_blocks(block_a: dict[str, Any], block_b: dict[str, Any], *, label_a: str, label_b: str, source: str) -> dict[str, Any]:
    accs_a, cnts_a = block_a.get("contrast_accuracy_pct") or {}, block_a.get("contrast_counts") or {}
    accs_b, cnts_b = block_b.get("contrast_accuracy_pct") or {}, block_b.get("contrast_counts") or {}
    keys = [c for c in CONTRAST_ORDER if c in accs_a and c in cnts_a and c in accs_b and c in cnts_b]
    raw_tests = {
        c: two_proportion_z_test(pct_to_count(float(accs_a[c]), int(cnts_a[c])), int(cnts_a[c]), pct_to_count(float(accs_b[c]), int(cnts_b[c])), int(cnts_b[c]))
        for c in keys
    }
    _apply_holm_to_dict(raw_tests)
    return {"arm_a": label_a, "arm_b": label_b, "source": source, "contrasts": raw_tests}


def _region_wilson_block(vash_block: dict[str, Any], source: str) -> dict[str, Any]:
    n_tot = int(vash_block["n"])
    overall_ci = wilson_ci(pct_to_count(float(vash_block["region_acc_pct"]), n_tot), n_tot)
    overall_ci["reported_pct"] = float(vash_block["region_acc_pct"])
    by_reg, by_reg_ci = vash_block.get("by_region") or {}, {}
    for reg in VASHANTOR_REGIONS:
        if reg in by_reg:
            rn = int(by_reg[reg]["n"])
            rci = wilson_ci(pct_to_count(float(by_reg[reg]["region_acc_pct"]), rn), rn)
            rci["reported_pct"], rci["cer_pct"] = float(by_reg[reg]["region_acc_pct"]), float(by_reg[reg]["cer_pct"])
            by_reg_ci[reg] = rci
    return {"source": source, "overall_region_id": overall_ci, "by_region": by_reg_ci}


def _ocr_exact_wilson_block(splits_dict: dict[str, Any], source: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for sp in OCR_SPLITS:
        if sp in splits_dict:
            row = splits_dict[sp]
            n = int(row["n"])
            ci = wilson_ci(pct_to_count(float(row["exact_pct"]), n), n)
            ci["reported_pct"], ci["cer_pct"], ci["source"] = float(row["exact_pct"]), float(row["cer_pct"]), source
            out[sp] = ci
    return out


def build_statistical_audit(repo_root: Path | str = REPO_ROOT) -> dict[str, Any]:
    """Build the complete deterministic statistical, scaling-law, and Pareto audit dictionary."""
    root = Path(repo_root)
    tdir = root / "results" / "telemetry"
    input_provenance: dict[str, dict[str, Any]] = {}
    for rel in sorted(INPUT_REL_PATHS):
        p = root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Expected committed telemetry input missing: {rel}")
        input_provenance[rel] = {"bytes": p.stat().st_size, "sha256": _sha256_file(p)}

    voice_v2, voice_reeval = _load_json(tdir / "voice_v2.json"), _load_json(tdir / "voice_v2_reeval.json")
    sense_v2, ear_v1, read_v1, wave_c = _load_json(tdir / "sense_v2.json"), _load_json(tdir / "ear_v1.json"), _load_json(tdir / "read_v1.json"), _load_json(tdir / "wave_c_release_eval.json")
    voice_summary, sense_summary, rambler_eval = _load_json(root / "results" / "voice_summary.json"), _load_json(root / "results" / "sense_summary.json"), _load_json(root / "results" / "rambler_eval.json")

    v_asr = voice_reeval["bangla_asr_untruncated"]
    voice_phonology_cis = {
        "voice_v2_reeval_bangla_asr": {
            out_k: _contrast_wilson_block(v_asr[m_k][sub_k] if loc is None else v_asr[m_k][sub_k][loc], f"results/telemetry/voice_v2_reeval.json#bangla_asr_untruncated.{m_k}.{sub_k}{f'.{loc}' if loc else ''}")
            for out_k, m_k, sub_k, loc in (
                ("human_studio_ref_overall", "human_studio_ref", "overall", None),
                ("lite_v2_safe_int8_overall", "lite_v2_safe_int8", "overall", None),
                ("pro_a_safe_int8_overall", "pro_a_safe_int8", "overall", None),
                ("pro_a_safe_int8_bn_in", "pro_a_safe_int8", "by_locale", "bn-IN"),
                ("pro_a_safe_int8_bn_bd", "pro_a_safe_int8", "by_locale", "bn-BD"),
                ("lite_v2_safe_int8_bn_in", "lite_v2_safe_int8", "by_locale", "bn-IN"),
                ("lite_v2_safe_int8_bn_bd", "lite_v2_safe_int8", "by_locale", "bn-BD"),
            )
        },
        "voice_v2_lesion_sweep": {
            "baseline": _contrast_wilson_block(voice_v2["lesion_sweep"]["baseline"], "results/telemetry/voice_v2.json#lesion_sweep.baseline"),
            **{ak: _contrast_wilson_block(voice_v2["lesion_sweep"]["ablations"][ak], f"results/telemetry/voice_v2.json#lesion_sweep.ablations.{ak}")
               for ak in ("mute_encoder_attentions", "mute_acoustic_1_to_3_conv_ffn")},
        },
        "voice_v01_ablations": {
            key: _contrast_wilson_block(voice_summary["asr_eval"][key]["overall"], f"results/voice_summary.json#asr_eval.{key}.overall")
            for key in ("human_recordings", "ablation_plain_3k", "ablation_naive_3k", "shobdo_v01_polish")
        },
    }

    kept = voice_summary["import"]["kept"]
    n_sp = {sp: int(sum(kept[sp].values())) for sp in ("train", "validation", "test")}
    al_n, al_1, al_2 = voice_summary["alignment_naive"]["counts"], voice_summary["alignment_phonological_v01"]["counts"], voice_summary["alignment_phonological"]["counts"]
    v2_lift = voice_v2["phonology_v2_alignment_lift"]
    n_lift = int(v2_lift["n_clips"])
    k_lift_v1, k_lift_v2 = pct_to_count(float(v2_lift["v1_accept_pct"]), n_lift), pct_to_count(float(v2_lift["v2_accept_pct"]), n_lift)
    voice_alignment_cis = {
        **{f"indictts_{sp}": {"naive": wilson_ci(int(al_n[sp]), n_sp[sp]), "phonological_v01": wilson_ci(int(al_1[sp]), n_sp[sp]), "phonological_v02": wilson_ci(int(al_2[sp]), n_sp[sp]), "source": "results/voice_summary.json"}
           for sp in ("train", "validation", "test")},
        "voice_v2_phonology_lift": {"phonology_v1": wilson_ci(k_lift_v1, n_lift), "phonology_v2": wilson_ci(k_lift_v2, n_lift), "source": "results/telemetry/voice_v2.json#phonology_v2_alignment_lift"},
    }

    sense_region_cis = {
        "sense_v2_vashantor_bn": _region_wilson_block(sense_v2["benchmarks"]["vashantor_dialect_bn"], "results/telemetry/sense_v2.json#benchmarks.vashantor_dialect_bn"),
        "sense_v2_vashantor_bl": _region_wilson_block(sense_v2["benchmarks"]["vashantor_dialect_bl"], "results/telemetry/sense_v2.json#benchmarks.vashantor_dialect_bl"),
        "sense_v2_vashantor_bn_beam4": _region_wilson_block(sense_v2["advanced_ablations"]["beam_search_eval"]["vashantor_dialect_bn_beam4"], "results/telemetry/sense_v2.json#advanced_ablations.beam_search_eval.vashantor_dialect_bn_beam4"),
        "sense_v03_vashantor_bn": _region_wilson_block(sense_summary["benchmarks"]["vashantor_dialect_bn"], "results/sense_summary.json#benchmarks.vashantor_dialect_bn"),
        "sense_v03_vashantor_bl": _region_wilson_block(sense_summary["benchmarks"]["vashantor_dialect_bl"], "results/sense_summary.json#benchmarks.vashantor_dialect_bl"),
    }

    sense_exact_cis: dict[str, Any] = {}
    for out_k, blk, src in (
        *((f"sense_v2_{k}", sense_v2["benchmarks"][k], f"results/telemetry/sense_v2.json#benchmarks.{k}") for k in ("banglatlit_bn", "aksharantar_bn", "code_mix", "asr_fix")),
        *((f"sense_v2_mode_{mk.strip('<>')}", sense_v2["new_modes_v2_benchmarks"][mk], f"results/telemetry/sense_v2.json#new_modes_v2_benchmarks.{mk}") for mk in ("<punct>", "<norm>")),
    ):
        tn = int(blk["n"])
        ci = wilson_ci(pct_to_count(float(blk["exact_pct"]), tn), tn)
        ci["reported_pct"], ci["cer_pct"], ci["source"] = float(blk["exact_pct"]), float(blk["cer_pct"]), src
        sense_exact_cis[out_k] = ci
    ram_n = int(rambler_eval["n"])
    ram_ci = wilson_ci(pct_to_count(float(rambler_eval["after_exact_pct"]), ram_n), ram_n)
    ram_ci.update({"reported_pct": float(rambler_eval["after_exact_pct"]), "after_cer_pct": float(rambler_eval["after_cer_pct"]), "after_wer_pct": float(rambler_eval["after_wer_pct"]), "source": "results/rambler_eval.json"})
    sense_exact_cis["rambler_zero_shot_beam4"] = ram_ci

    wave_c_r2s = wave_c["cross_modal_read_to_sense"]
    wave_c_ocr_cis = {
        sp: {
            "before_exact_match": wilson_ci(pct_to_count(float(blk["before"]["exact_pct"]), int(blk["before"]["n"])), int(blk["before"]["n"])),
            "after_sense_fix_exact_match": wilson_ci(pct_to_count(float(blk["after_sense_fix"]["exact_pct"]), int(blk["after_sense_fix"]["n"])), int(blk["after_sense_fix"]["n"])),
            "confidence_gate_bypass_rate": wilson_ci(int(blk["bypassed_count"]), int(blk["before"]["n"])),
            "source": f"results/telemetry/wave_c_release_eval.json#cross_modal_read_to_sense.{sp}",
        }
        for sp in ("printed_multifont", "bengali_ocr_synthetic_test") if (blk := wave_c_r2s[sp])
    }
    read_ocr_cis = {
        "read_v2_int8": _ocr_exact_wilson_block(read_v1["benchmarks_int8"], "results/telemetry/read_v1.json#benchmarks_int8"),
        "read_v2_fp32": _ocr_exact_wilson_block(read_v1["benchmarks_fp32"], "results/telemetry/read_v1.json#benchmarks_fp32"),
        "tesseract_5_ben": _ocr_exact_wilson_block(read_v1["tesseract_ben_baseline"], "results/telemetry/read_v1.json#tesseract_ben_baseline"),
        "wave_c_read_to_sense_n200": wave_c_ocr_cis,
    }

    alignment_tests = _apply_holm_to_dict({
        "indictts_train_phon_v02_vs_naive": two_proportion_z_test(int(al_2["train"]), n_sp["train"], int(al_n["train"]), n_sp["train"]),
        "indictts_train_phon_v02_vs_v01": two_proportion_z_test(int(al_2["train"]), n_sp["train"], int(al_1["train"]), n_sp["train"]),
        "indictts_test_phon_v02_vs_naive": two_proportion_z_test(int(al_2["test"]), n_sp["test"], int(al_n["test"]), n_sp["test"]),
        "voice_v2_phon_v2_vs_v1_n240": two_proportion_z_test(k_lift_v2, n_lift, k_lift_v1, n_lift),
    })
    s2_vbn, s03_vbn = sense_v2["benchmarks"]["vashantor_dialect_bn"], sense_summary["benchmarks"]["vashantor_dialect_bn"]
    s2_vbl, s03_vbl = sense_v2["benchmarks"]["vashantor_dialect_bl"], sense_summary["benchmarks"]["vashantor_dialect_bl"]
    sense_region_tests = {
        "overall_vashantor_bn": two_proportion_z_test(pct_to_count(float(s2_vbn["region_acc_pct"]), int(s2_vbn["n"])), int(s2_vbn["n"]), pct_to_count(float(s03_vbn["region_acc_pct"]), int(s03_vbn["n"])), int(s03_vbn["n"])),
        "overall_vashantor_bl": two_proportion_z_test(pct_to_count(float(s2_vbl["region_acc_pct"]), int(s2_vbl["n"])), int(s2_vbl["n"]), pct_to_count(float(s03_vbl["region_acc_pct"]), int(s03_vbl["n"])), int(s03_vbl["n"])),
    }
    sense_region_per_region_tests = _apply_holm_to_dict({
        reg: two_proportion_z_test(pct_to_count(float(s2_vbn["by_region"][reg]["region_acc_pct"]), int(s2_vbn["by_region"][reg]["n"])), int(s2_vbn["by_region"][reg]["n"]),
                                   pct_to_count(float(s03_vbn["by_region"][reg]["region_acc_pct"]), int(s03_vbn["by_region"][reg]["n"])), int(s03_vbn["by_region"][reg]["n"]))
        for reg in VASHANTOR_REGIONS
    })
    read_vs_tess_tests = _apply_holm_to_dict({
        sp: two_proportion_z_test(pct_to_count(float(read_v1["benchmarks_int8"][sp]["exact_pct"]), int(read_v1["benchmarks_int8"][sp]["n"])), int(read_v1["benchmarks_int8"][sp]["n"]),
                                  pct_to_count(float(read_v1["tesseract_ben_baseline"][sp]["exact_pct"]), int(read_v1["tesseract_ben_baseline"][sp]["n"])), int(read_v1["tesseract_ben_baseline"][sp]["n"]))
        for sp in OCR_SPLITS
    })
    read_int8_parity_tests = _apply_holm_to_dict({
        sp: two_proportion_z_test(pct_to_count(float(read_v1["benchmarks_int8"][sp]["exact_pct"]), int(read_v1["benchmarks_int8"][sp]["n"])), int(read_v1["benchmarks_int8"][sp]["n"]),
                                  pct_to_count(float(read_v1["benchmarks_fp32"][sp]["exact_pct"]), int(read_v1["benchmarks_fp32"][sp]["n"])), int(read_v1["benchmarks_fp32"][sp]["n"]))
        for sp in OCR_SPLITS
    })
    hypothesis_tests = {
        "voice_alignment_lift": alignment_tests,
        "voice_v2_pro_vs_human_contrasts": _compare_contrast_blocks(v_asr["pro_a_safe_int8"]["overall"], v_asr["human_studio_ref"]["overall"], label_a="pro_a_safe_int8", label_b="human_studio_ref", source="results/telemetry/voice_v2_reeval.json"),
        "voice_v2_lite_vs_human_contrasts": _compare_contrast_blocks(v_asr["lite_v2_safe_int8"]["overall"], v_asr["human_studio_ref"]["overall"], label_a="lite_v2_safe_int8", label_b="human_studio_ref", source="results/telemetry/voice_v2_reeval.json"),
        "voice_v2_pro_vs_lite_contrasts": _compare_contrast_blocks(v_asr["pro_a_safe_int8"]["overall"], v_asr["lite_v2_safe_int8"]["overall"], label_a="pro_a_safe_int8", label_b="lite_v2_safe_int8", source="results/telemetry/voice_v2_reeval.json"),
        "voice_v01_articulatory_vs_plain_contrasts": _compare_contrast_blocks(voice_summary["asr_eval"]["shobdo_v01_polish"]["overall"], voice_summary["asr_eval"]["ablation_plain_3k"]["overall"], label_a="shobdo_v01_polish", label_b="ablation_plain_3k", source="results/voice_summary.json"),
        "voice_v2_lesion_encoder_attn_vs_baseline": _compare_contrast_blocks(voice_v2["lesion_sweep"]["ablations"]["mute_encoder_attentions"], voice_v2["lesion_sweep"]["baseline"], label_a="mute_encoder_attentions", label_b="baseline", source="results/telemetry/voice_v2.json#lesion_sweep"),
        "voice_v2_lesion_acoustic_convffn_vs_baseline": _compare_contrast_blocks(voice_v2["lesion_sweep"]["ablations"]["mute_acoustic_1_to_3_conv_ffn"], voice_v2["lesion_sweep"]["baseline"], label_a="mute_acoustic_1_to_3_conv_ffn", label_b="baseline", source="results/telemetry/voice_v2.json#lesion_sweep"),
        "voice_v2_lite_safe_int8_vs_fp32_parity": _compare_contrast_blocks(voice_v2["lite_v2"]["eval"]["bangla_asr_safe_int8"], voice_v2["lite_v2"]["eval"]["bangla_asr_fp32_matched80"], label_a="lite_v2_safe_int8", label_b="lite_v2_fp32_matched80", source="results/telemetry/voice_v2.json#lite_v2"),
        "voice_v2_pro_safe_int8_vs_fp32_parity": _compare_contrast_blocks(voice_v2["pro_a_sf_plus"]["eval"]["bangla_asr_safe_int8"], voice_v2["pro_a_sf_plus"]["eval"]["bangla_asr_fp32_matched80"], label_a="pro_a_safe_int8", label_b="pro_a_fp32_matched80", source="results/telemetry/voice_v2.json#pro_a_sf_plus"),
        "sense_v2_vs_v03_region_id": {"overall": sense_region_tests, "by_region_bn": sense_region_per_region_tests, "sources": ["results/telemetry/sense_v2.json", "results/sense_summary.json"]},
        "read_v2_vs_tesseract_exact_match": read_vs_tess_tests,
        "read_v2_int8_vs_fp32_exact_match_parity": read_int8_parity_tests,
    }

    voices = ("bd_female", "bd_male", "in_female", "in_male")
    pro_4v = [float(v_asr["pro_a_safe_int8"]["by_voice"][v]["per_pct"]) for v in voices]
    lite_4v = [float(v_asr["lite_v2_safe_int8"]["by_voice"][v]["per_pct"]) for v in voices]
    hum_4v = [float(v_asr["human_studio_ref"]["by_voice"][v]["per_pct"]) for v in voices]
    s03_5r = [float(s03_vbn["by_region"][r]["cer_pct"]) for r in VASHANTOR_REGIONS]
    s2b4_5r = [float(sense_v2["advanced_ablations"]["beam_search_eval"]["vashantor_dialect_bn_beam4"]["by_region"][r]["cer_pct"]) for r in VASHANTOR_REGIONS]
    bt5_5r = [float(PUBLISHED_BANGLAT5_REF["per_region"][r]["cer_pct"]) for r in VASHANTOR_REGIONS]
    read_4s_cer = [float(read_v1["benchmarks_int8"][sp]["cer_pct"]) for sp in OCR_SPLITS]
    tess_4s_cer = [float(read_v1["tesseract_ben_baseline"][sp]["cer_pct"]) for sp in OCR_SPLITS]
    read_4s_ms = [float(read_v1["benchmarks_int8"][sp]["ms_per_line_1t"]) for sp in OCR_SPLITS]
    tess_4s_ms = [float(read_v1["tesseract_ben_baseline"][sp]["ms_per_line"]) for sp in OCR_SPLITS]

    quant_summary = build_quantization_sensitivity_summary(root)
    shipped_q = [e for e in quant_summary["entries"] if e["matched_split"] and e["modality"] in ("voice", "sense", "read") and not e["id"].startswith("voice_v21_ar003")]
    wc_e2s = wave_c["cross_modal_ear_to_sense"]
    wc_bef = [float(wc_e2s[k]["before"]["cer_pct"]) for k in ("subakko_bd_test", "fleurs_bn_test")] + [float(wave_c_r2s[k]["before"]["cer_pct"]) for k in ("printed_multifont", "bengali_ocr_synthetic_test")]
    wc_aft = [float(wc_e2s[k]["after_sense_fix"]["cer_pct"]) for k in ("subakko_bd_test", "fleurs_bn_test")] + [float(wave_c_r2s[k]["after_sense_fix"]["cer_pct"]) for k in ("printed_multifont", "bengali_ocr_synthetic_test")]

    paired_bootstrap_analyses = {
        "voice_v2_pro_minus_human_4voice_per": {"unit_of_analysis": "voice_stratum", "strata": list(voices), "source": "results/telemetry/voice_v2_reeval.json", **paired_bootstrap_ci(pro_4v, hum_4v)},
        "voice_v2_lite_minus_human_4voice_per": {"unit_of_analysis": "voice_stratum", "strata": list(voices), "source": "results/telemetry/voice_v2_reeval.json", **paired_bootstrap_ci(lite_4v, hum_4v)},
        "voice_v2_pro_minus_lite_4voice_per": {"unit_of_analysis": "voice_stratum", "strata": list(voices), "source": "results/telemetry/voice_v2_reeval.json", **paired_bootstrap_ci(pro_4v, lite_4v)},
        "sense_v03_minus_banglat5_5region_cer": {"unit_of_analysis": "vashantor_dialect_region", "strata": list(VASHANTOR_REGIONS), "sources": ["results/sense_summary.json", PUBLISHED_BANGLAT5_REF["source"]], **paired_bootstrap_ci(s03_5r, bt5_5r)},
        "sense_v2_beam4_minus_banglat5_5region_cer": {"unit_of_analysis": "vashantor_dialect_region", "strata": list(VASHANTOR_REGIONS), "sources": ["results/telemetry/sense_v2.json", PUBLISHED_BANGLAT5_REF["source"]], **paired_bootstrap_ci(s2b4_5r, bt5_5r)},
        "read_v2_minus_tesseract_4split_cer": {"unit_of_analysis": "ocr_benchmark_split", "strata": list(OCR_SPLITS), "source": "results/telemetry/read_v1.json", **paired_bootstrap_ci(read_4s_cer, tess_4s_cer)},
        "read_v2_minus_tesseract_4split_latency_ms": {"unit_of_analysis": "ocr_benchmark_split", "strata": list(OCR_SPLITS), "source": "results/telemetry/read_v1.json", **paired_bootstrap_ci(read_4s_ms, tess_4s_ms)},
        "quantization_int8_minus_fp32_10matched_tasks": {"unit_of_analysis": "matched_quantization_task", "strata": [e["id"] for e in shipped_q], "sources": ["results/telemetry/voice_v2.json", "results/telemetry/sense_v2.json", "results/telemetry/read_v1.json"], **paired_bootstrap_ci([float(e["int8_val"]) for e in shipped_q], [float(e["fp32_val"]) for e in shipped_q])},
        "wave_c_after_minus_before_4splits_cer": {"unit_of_analysis": "wave_c_cross_modal_split", "strata": ["ear_to_sense:subakko_bd_test", "ear_to_sense:fleurs_bn_test", "read_to_sense:printed_multifont", "read_to_sense:bengali_ocr_synthetic_test"], "source": "results/telemetry/wave_c_release_eval.json", **paired_bootstrap_ci(wc_aft, wc_bef)},
    }

    s2_loops, s03_loops = sense_v2["advanced_ablations"]["loop_depth_ablation"], sense_summary["advanced_ablations"]["loop_depth_ablation"]
    s03_curve = [pt for pt in sense_summary["training_curve"] if int(pt["step"]) <= 18000]
    ar_ledger = analyze_autoresearch_ledger(root / "autoresearch" / "results.tsv")
    ear_v10_hours = ear_v10_cer = None
    for line in (root / "autoresearch" / "results.tsv").read_text(encoding="utf-8").splitlines()[1:]:
        cols = line.split("\t")
        if cols and cols[0].strip() == "EXP-EAR-002":
            ear_v10_cer = float(cols[6])
            if m_h := re.search(r"([0-9]+(?:\.[0-9]+)?)h", cols[10]):
                ear_v10_hours = float(m_h.group(1))
            break
    ear_v12_hours = float(ear_v1["train_hours"])
    ear_v12_b8_cer, ear_v12_greedy_cer = float(ear_v1["benchmarks_streaming_int8"]["subakko_bd_test"]["beam8_cer_pct"]), float(ear_v1["benchmarks_streaming_int8"]["subakko_bd_test"]["cer_pct"])

    scaling_laws = {
        "sense_v2_looped_encoder_depth": {
            "source": "results/telemetry/sense_v2.json#advanced_ablations.loop_depth_ablation",
            "effective_encoder_layers": [int(r["effective_encoder_layers"]) for r in s2_loops],
            "banglatlit_cer_power_law": fit_power_law_scaling([float(r["effective_encoder_layers"]) for r in s2_loops], [float(r["banglatlit_cer_pct"]) for r in s2_loops]),
            "vashantor_cer_power_law": fit_power_law_scaling([float(r["effective_encoder_layers"]) for r in s2_loops], [float(r["vashantor_cer_pct"]) for r in s2_loops]),
            "loop_linear_cka_transitions": sense_v2["interpretability"]["loop_cka_steps"],
        },
        "sense_v03_looped_encoder_depth": {
            "source": "results/sense_summary.json#advanced_ablations.loop_depth_ablation",
            "effective_encoder_layers": [int(r["effective_encoder_layers"]) for r in s03_loops],
            "banglatlit_cer_power_law": fit_power_law_scaling([float(r["effective_encoder_layers"]) for r in s03_loops], [float(r["banglatlit_cer_pct"]) for r in s03_loops]),
            "vashantor_cer_power_law": fit_power_law_scaling([float(r["effective_encoder_layers"]) for r in s03_loops], [float(r["vashantor_cer_pct"]) for r in s03_loops]),
        },
        "sense_v03_training_steps_val_nll": {"source": "results/sense_summary.json#training_curve (steps 2000..18000)", "val_nll_power_law": fit_power_law_scaling([float(pt["step"]) for pt in s03_curve], [float(pt["val_nll"]) for pt in s03_curve])},
        "ear_streaming_scale_trajectory": {
            "source": "autoresearch/results.tsv (EXP-EAR-002) + results/telemetry/ear_v1.json (EXP-EAR-004)",
            "v1_0_train_hours": ear_v10_hours, "v1_2_train_hours": ear_v12_hours,
            "data_scale_multiplier": round(ear_v12_hours / ear_v10_hours, 4) if ear_v10_hours else None,
            "v1_0_subakko_stream_int8_cer_pct": ear_v10_cer, "v1_2_subakko_stream_int8_greedy_cer_pct": ear_v12_greedy_cer,
            "v1_2_subakko_stream_int8_beam8_cer_pct": ear_v12_b8_cer,
            "two_point_effective_exponent_beam8": round(-math.log(ear_v12_b8_cer / ear_v10_cer) / math.log(ear_v12_hours / ear_v10_hours), 6) if ear_v10_hours and ear_v10_cer else None,
            "note": "Joint data (42.24h->74.52h) + architectural (3-stage causal stem caches + cache_len + Beam-8) scaling gain.",
        },
    }

    edge_pareto = build_cross_modal_edge_profile(root)
    pvh = hypothesis_tests["voice_v2_pro_vs_human_contrasts"]["contrasts"]
    s2_reg_ov = sense_region_cis["sense_v2_vashantor_bn"]["overall_region_id"]
    headline_findings = {
        "voice_alignment_lift_train": {
            "naive_pct": voice_alignment_cis["indictts_train"]["naive"]["pct"], "phonological_v02_pct": voice_alignment_cis["indictts_train"]["phonological_v02"]["pct"],
            **{k: alignment_tests["indictts_train_phon_v02_vs_naive"][k] for k in ("diff_pct", "z_stat", "log10_p_value", "cohens_h")},
        },
        "voice_v2_pro_vs_human_dental_alveolar": {
            "alveolar_r_diff_pct": pvh["alveolar_r"]["diff_pct"], "alveolar_r_p_holm": pvh["alveolar_r"]["p_value_holm_bonferroni"],
            "dental_d_diff_pct": pvh["dental_d"]["diff_pct"], "dental_d_p_holm": pvh["dental_d"]["p_value_holm_bonferroni"],
            "dental_t_diff_pct": pvh["dental_t"]["diff_pct"], "dental_t_p_holm": pvh["dental_t"]["p_value_holm_bonferroni"],
            "per_4voice_mean_diff_pp": paired_bootstrap_analyses["voice_v2_pro_minus_human_4voice_per"]["diff_mean"],
        },
        "sense_v2_region_id_and_scaling": {
            "vashantor_bn_region_acc_pct": s2_reg_ov["pct"], "vashantor_bn_ci95_pct": [s2_reg_ov["ci_low_pct"], s2_reg_ov["ci_high_pct"]],
            "noakhali_gain_vs_v03_pp": sense_region_per_region_tests["Noakhali"]["diff_pct"], "noakhali_p_value": sense_region_per_region_tests["Noakhali"]["p_value"],
            "loop_depth_banglatlit_alpha": scaling_laws["sense_v2_looped_encoder_depth"]["banglatlit_cer_power_law"]["exponent_alpha"],
            "loop_depth_banglatlit_r2": scaling_laws["sense_v2_looped_encoder_depth"]["banglatlit_cer_power_law"]["r_squared_loglog"],
            "disk_compression_vs_banglat5_247m": edge_pareto["shipped_modalities"]["sense_v2"]["efficiency_ratios"]["compression_ratio_vs_banglat5_247m_disk"],
        },
        "read_v2_vs_tesseract_dominance": {
            "printed_exact_diff_pct": read_vs_tess_tests["printed_multifont"]["diff_pct"], "printed_exact_p_holm": read_vs_tess_tests["printed_multifont"]["p_value_holm_bonferroni"],
            "printed_exact_cohens_h": read_vs_tess_tests["printed_multifont"]["cohens_h"], "synth_exact_diff_pct": read_vs_tess_tests["bengali_ocr_synthetic_test"]["diff_pct"],
            "synth_exact_cohens_h": read_vs_tess_tests["bengali_ocr_synthetic_test"]["cohens_h"],
            "pareto_dominates_tesseract_all_4_splits": all(edge_pareto["pareto_frontiers"]["read_vs_tesseract_by_split"][sp]["frontier_ids"] == ["shobdo_read_v2_int8"] for sp in OCR_SPLITS),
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

    return sanitize_finite({
        "schema_version": 1, "generator": "scripts/run_statistical_audit.py",
        "input_provenance": input_provenance, "headline_findings": headline_findings,
        "wilson_confidence_intervals": {
            "voice_phonology_contrasts": voice_phonology_cis, "voice_alignment_yields": voice_alignment_cis,
            "sense_region_classification": sense_region_cis, "sense_task_exact_match": sense_exact_cis, "read_ocr_exact_match": read_ocr_cis,
        },
        "hypothesis_tests": hypothesis_tests, "paired_bootstrap_analyses": paired_bootstrap_analyses,
        "scaling_laws": scaling_laws, "autoresearch_trajectory": ar_ledger,
        "cross_modal_edge_pareto": edge_pareto, "quantization_sensitivity": quant_summary,
    })


def serialize_audit_json(payload: dict[str, Any]) -> str:
    return json.dumps(sanitize_finite(payload), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)

    out_path = args.output if args.output.is_absolute() else (args.repo_root / args.output)
    payload = build_statistical_audit(args.repo_root)
    expected = serialize_audit_json(payload)
    if args.check:
        if not out_path.is_file():
            raise SystemExit(f"Statistical audit missing at {out_path}; run python3 scripts/run_statistical_audit.py --output {args.output}")
        if out_path.read_text(encoding="utf-8") != expected:
            raise SystemExit(f"Drift detected in {out_path}; run python3 scripts/run_statistical_audit.py --output {args.output}")
        hf = payload["headline_findings"]["platform_edge_and_quantization"]
        print(f"[PASS] statistical audit verified ({out_path.name}, {len(payload['input_provenance'])} inputs, 4-modality={hf['four_modality_default_lite_mb']} MB, max_quant_drift={hf['matched_quant_max_abs_drift_pp']} pp)")
        return 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(expected, encoding="utf-8")
    hf = payload["headline_findings"]["platform_edge_and_quantization"]
    print(f"Wrote {out_path} ({len(expected):,} bytes, {len(payload['input_provenance'])} inputs, 4-modality={hf['four_modality_default_lite_mb']} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
