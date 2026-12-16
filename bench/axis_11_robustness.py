"""Axis 11: Multi-SNR Acoustic & Visual Degradation Robustness (EXP-STRESS-001 + live telemetry)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import unicodedata
from typing import Any

from shobdo.pipeline import CalibratedRepairGuard
from shobdo_ear.vocab import normalize_transcript_nfc
from shobdo_read.vocab import is_valid_bengali_nfc, normalize_ocr_nfc
from .axes._common import all_finite as _all_finite, load_json_or_telemetry as _load_json_or_telemetry, strict_json_finite

REPO_ROOT = Path(__file__).resolve().parents[1]
AXIS_ID, AXIS_NAME, AXIS_TITLE = 11, "multimodal_degradation_robustness", "Multi-SNR Acoustic & Visual Degradation Robustness"
TELEMETRY_FILE, FALLBACK_SOTA_FILE, FALLBACK_READ_FILE, FALLBACK_EAR_KN_LM_FILE = "multimodal_robustness_v1.json", "sota_baselines_v1.json", "read_v1.json", "ear_kn_lm_eval_v1.json"
EXPECTED_SNR_LEVELS = ("clean", "20db", "10db", "5db", "0db")
EXPECTED_KN3_SPLITS = ("subakko_bd_test", "indictts_in_test", "fleurs_bn_test")
EXPECTED_OCR_STRESS_CONDITIONS = ("clean", "gaussian_blur_sigma1_2", "rotation_pm5deg", "low_contrast_0_45x", "jpeg_q25")
SNR_TOLERANCE_DB, MAX_WILD_TO_PRINTED_RATIO = 0.25, 5.0


def _biquad_bandpass_pure(samples: list[float], sample_rate: int = 16000, f0_hz: float = 1200.0, q: float = 0.75) -> list[float]:
    if not samples:
        return []
    w0 = 2.0 * math.pi * f0_hz / float(sample_rate)
    alpha = math.sin(w0) / (2.0 * q)
    a0 = 1.0 + alpha
    nb0, na1, na2 = alpha / a0, (-2.0 * math.cos(w0)) / a0, (1.0 - alpha) / a0
    out, x1, x2, y1, y2 = [0.0] * len(samples), 0.0, 0.0, 0.0, 0.0
    for i, x0 in enumerate(samples):
        y0 = nb0 * (x0 - x2) - na1 * y1 - na2 * y2
        out[i], x2, x1, y2, y1 = y0, x1, x0, y1, y0
    return out


def _generate_babble_like_noise_pure(n: int, rng: random.Random, sample_rate: int = 16000) -> list[float]:
    if n <= 0:
        return []
    acc = [0.0] * n
    for mod_hz, phase, center_hz in ((2.7, 0.0, 900.0), (3.6, 1.3, 1350.0), (4.4, 2.4, 1800.0), (5.3, 3.9, 1100.0)):
        band, w = _biquad_bandpass_pure([rng.gauss(0.0, 1.0) for _ in range(n)], sample_rate=sample_rate, f0_hz=center_hz, q=0.85), 2.0 * math.pi * mod_hz / float(sample_rate)
        for i in range(n):
            acc[i] += (0.55 + 0.45 * math.sin(w * i + phase)) * band[i]
    return acc


def mix_noise_at_exact_snr_pure(clean_wav: list[float], snr_db: float | None, *, noise_type: str = "white", seed: int = 20261215, sample_rate: int = 16000) -> list[float]:
    if noise_type not in ("white", "babble"):
        raise ValueError(f"Unsupported noise_type {noise_type!r}; expected 'white' or 'babble'")
    n = len(clean_wav)
    if snr_db is None or n == 0:
        return [float(x) for x in clean_wav]
    if not math.isfinite(target_snr := float(snr_db)):
        raise ValueError(f"snr_db must be finite or None, got {snr_db!r}")
    if (sig_power := sum(x * x for x in clean_wav) / float(n)) <= 1e-12:
        return [float(x) for x in clean_wav]
    rng = random.Random(int(seed))
    noise = [rng.gauss(0.0, 1.0) for _ in range(n)] if noise_type == "white" else _generate_babble_like_noise_pure(n, rng, sample_rate=sample_rate)
    mn = sum(noise) / float(n)
    noise = [v - mn for v in noise]
    if (npw := sum(v * v for v in noise) / float(n)) <= 1e-18:
        return [float(x) for x in clean_wav]
    gain = math.sqrt((sig_power / (10.0 ** (target_snr / 10.0))) / npw)
    return [float(c) + gain * ni for c, ni in zip(clean_wav, noise)]


def measure_snr_db_pure(clean_wav: list[float], noisy_wav: list[float]) -> float:
    if len(clean_wav) != len(noisy_wav) or not clean_wav:
        raise ValueError("clean_wav and noisy_wav must be non-empty and equal length")
    n = float(len(clean_wav))
    p_sig, p_noise = sum(c * c for c in clean_wav) / n, sum((y - c) * (y - c) for c, y in zip(clean_wav, noisy_wav)) / n
    return 120.0 if p_noise <= 1e-18 else 10.0 * math.log10(max(p_sig, 1e-18) / p_noise)


def compute_degradation_ratio(clean_cer_pct: float, stressed_cer_pct: float) -> dict[str, float]:
    c, s = float(clean_cer_pct), float(stressed_cer_pct)
    return {"clean_cer_pct": round(c, 4), "stressed_cer_pct": round(s, 4), "delta_pp": round(s - c, 4), "ratio_x": round(s / max(c, 1e-6), 4)}


def check_kn3_monotonicity_triple(greedy_val: float, beam8_val: float, kn3_val: float) -> bool:
    return bool(float(kn3_val) < float(beam8_val) < float(greedy_val))


def _high_freq_diff_ratio(sig: list[float]) -> float:
    p = sum(x * x for x in sig) / float(len(sig)) if len(sig) >= 2 else 0.0
    return (sum((b - a) ** 2 for a, b in zip(sig, sig[1:])) / float(len(sig) - 1) / p) if p > 1e-18 else 0.0


def _run_robustness_probes() -> dict[str, Any]:
    decomposed, expected_nfc = "বা\u09a1\u09bcি প\u09a2\u09bcা   স\u09ae\u09af\u09bc", "বা\u09dcি প\u09ddা স\u09ae\u09df"
    norm_ocr, norm_asr, norm_nfd = normalize_ocr_nfc(decomposed), normalize_transcript_nfc(decomposed), normalize_ocr_nfc(unicodedata.normalize("NFD", "বাংলাদেশের স্বাধীনতা ও সংস্কৃতি"))
    ocr_guard = CalibratedRepairGuard.for_ocr(conf_threshold=0.92, max_edit_ratio=0.18)
    dec_corrupt, dec_clean = ocr_guard.repair("\u09bfবাংলাদেশ", lambda _t: "বাংলাদেশ", confidence=0.99), ocr_guard.repair("বাংলাদেশ", lambda _t: "অন্যান্য", confidence=0.99)
    clean_sig = [0.5 * math.sin(2.0 * math.pi * 220.0 * i / 16000) + 0.3 * math.sin(2.0 * math.pi * 660.0 * i / 16000) + 0.15 * math.sin(2.0 * math.pi * 1540.0 * i / 16000) for i in range(4000)]
    snr_w = {f"{int(t)}db": round(abs(measure_snr_db_pure(clean_sig, mix_noise_at_exact_snr_pure(clean_sig, t, noise_type="white", seed=100 + int(t))) - t), 6) for t in (20.0, 10.0, 5.0, 0.0)}
    snr_b = {f"{int(t)}db": round(abs(measure_snr_db_pure(clean_sig, mix_noise_at_exact_snr_pure(clean_sig, t, noise_type="babble", seed=200 + int(t))) - t), 6) for t in (20.0, 10.0, 5.0, 0.0)}
    hf_w = round(_high_freq_diff_ratio([y - c for c, y in zip(clean_sig, mix_noise_at_exact_snr_pure(clean_sig, 0.0, noise_type="white", seed=301))]), 4)
    hf_b = round(_high_freq_diff_ratio([y - c for c, y in zip(clean_sig, mix_noise_at_exact_snr_pure(clean_sig, 0.0, noise_type="babble", seed=302))]), 4)
    deg = compute_degradation_ratio(1.87, 3.96)
    checks = {
        "bangla_nfc_nukta_and_nfd_idempotent": bool(norm_ocr == expected_nfc == norm_asr and norm_nfd == normalize_ocr_nfc(norm_nfd) and is_valid_bengali_nfc(norm_ocr) and is_valid_bengali_nfc(norm_nfd)),
        "bangla_nfc_corruption_rejected": bool(all(not is_valid_bengali_nfc(s) for s in ("\u09bfবাংলাদেশ", "ক\u09cd\u09cdষ", "বা\u09be\u09beংলা", "\u09cdঢাকা", "   ")) and all(is_valid_bengali_nfc(s) for s in ("বাংলাদেশ", "আন্তর্জাতিক রেকর্ড", "ক্ষুদ্র ও মাঝারি শিল্প"))),
        "bangla_nfc_guard_routes_corrupted": bool(not dec_corrupt.bypassed and dec_corrupt.accepted and dec_corrupt.text == "বাংলাদেশ" and dec_clean.bypassed and dec_clean.text == "বাংলাদেশ"),
        "snr_mixing_white_within_0_25db": bool(measure_snr_db_pure(clean_sig, mix_noise_at_exact_snr_pure(clean_sig, None, noise_type="white", seed=99)) >= 100.0 and all(e <= SNR_TOLERANCE_DB for e in snr_w.values())),
        "snr_mixing_babble_within_0_25db": bool(all(e <= SNR_TOLERANCE_DB for e in snr_b.values())),
        "babble_noise_is_band_limited": bool(hf_b < hf_w * 0.70),
        "wild_vs_printed_ratio_math_ok": bool(abs(deg["delta_pp"] - 2.09) < 1e-4 and abs(deg["ratio_x"] - 3.96 / 1.87) < 1e-3),
        "kn3_monotonicity_predicate_ok": bool(check_kn3_monotonicity_triple(7.06, 6.66, 6.38) and not check_kn3_monotonicity_triple(7.06, 6.66, 6.90) and not check_kn3_monotonicity_triple(6.50, 6.66, 6.38)),
    }
    passed = sum(1 for ok in checks.values() if ok)
    return {"passed": passed, "total": len(checks), "all_passed": passed == len(checks), "snr_abs_errors_db": {"white": snr_w, "babble": snr_b}, "noise_hf_diff_ratio": {"white": hf_w, "babble": hf_b}, "checks": checks}


def _extract_sota_snr_summary(sota_data: dict[str, Any] | None) -> dict[str, Any]:
    snr = ((sota_data or {}).get("tasks") or {}).get("snr") if isinstance(sota_data, dict) else None
    if not isinstance(snr, dict):
        return {"present": False}
    models = snr.get("models") or {}
    sh, wt, wb = ((models.get(k) or {}).get("levels") or {} for k in ("shobdo_ear_v14_beam8", "whisper_tiny", "whisper_base"))
    lvls, beats_all = {}, True
    for lvl in EXPECTED_SNR_LEVELS:
        sr = sh.get(lvl)
        if not isinstance(sr, dict) or "cer_pct" not in sr:
            beats_all = False
            continue
        sc = float(sr["cer_pct"])
        wtc = float(wt[lvl]["cer_pct"]) if isinstance(wt.get(lvl), dict) and "cer_pct" in wt[lvl] else None
        wbc = float(wb[lvl]["cer_pct"]) if isinstance(wb.get(lvl), dict) and "cer_pct" in wb[lvl] else None
        ok_lvl = not (wtc is None and wbc is None) and (wtc is None or sc < wtc) and (wbc is None or sc < wbc)
        beats_all &= ok_lvl
        lvls[lvl] = {"n": int(sr.get("n", snr.get("n", 0))), "snr_db": sr.get("snr_db"), "achieved_mean_snr_db": sr.get("achieved_mean_snr_db"),
                     "shobdo_ear_v14_beam8_cer_pct": sc, "shobdo_ear_v14_beam8_wer_pct": float(sr["wer_pct"]) if "wer_pct" in sr else None,
                     "shobdo_cer_degradation_pp": sr.get("cer_degradation_pp"), "whisper_tiny_cer_pct": wtc, "whisper_base_cer_pct": wbc, "beats_whisper_tiny_and_base": bool(ok_lvl)}
    return {"present": True, "telemetry_file": f"results/telemetry/{FALLBACK_SOTA_FILE}", "split": snr.get("split"), "n": snr.get("n"), "noise_type": snr.get("noise_type"),
            "levels_present": len(lvls), "levels": lvls, "clean_to_20db_cer_delta_pp": round(lvls["20db"]["shobdo_ear_v14_beam8_cer_pct"] - lvls["clean"]["shobdo_ear_v14_beam8_cer_pct"], 4) if "clean" in lvls and "20db" in lvls else None,
            "clean_to_0db_cer_delta_pp": (models.get("shobdo_ear_v14_beam8") or {}).get("cer_degradation_clean_to_0db_pp"), "beats_whisper_all_levels": bool(len(lvls) == len(EXPECTED_SNR_LEVELS) and beats_all)}


def _extract_ocr_degradation_summary(read_data: dict[str, Any] | None, sota_data: dict[str, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = {"present": False}
    if isinstance(read_data, dict):
        b8, tess = read_data.get("benchmarks_int8") or {}, read_data.get("tesseract_ben_baseline") or {}
        pri, wld, ui, ht = (b8.get(k) or {} for k in ("printed_multifont", "wild_camera_printed", "ui_screenshots", "bn_htrd_handwritten"))
        if "cer_pct" in pri and "cer_pct" in wld:
            ri = compute_degradation_ratio(float(pri["cer_pct"]), float(wld["cer_pct"]))
            tp, tw = (float(tess[k]["cer_pct"]) if k in tess else None for k in ("printed_multifont", "wild_camera_printed"))
            out["present"] = True
            out["read_v22_int8"] = {"telemetry_file": f"results/telemetry/{FALLBACK_READ_FILE}", "revision": read_data.get("revision"),
                                    "ui_cer_pct": float(ui["cer_pct"]) if "cer_pct" in ui else None, "printed_cer_pct": float(pri["cer_pct"]), "printed_n": int(pri.get("n", 0)),
                                    "wild_camera_cer_pct": float(wld["cer_pct"]), "wild_camera_n": int(wld.get("n", 0)), "handwritten_cer_pct": float(ht["cer_pct"]) if "cer_pct" in ht else None,
                                    "wild_vs_printed_delta_pp": ri["delta_pp"], "wild_vs_printed_ratio_x": ri["ratio_x"], "tesseract_printed_cer_pct": tp, "tesseract_wild_camera_cer_pct": tw,
                                    "tesseract_wild_vs_printed_delta_pp": round(tw - tp, 4) if (tp is not None and tw is not None) else None,
                                    "beats_tesseract_printed": bool(tp is not None and float(pri["cer_pct"]) < tp),
                                    "beats_tesseract_wild_camera": bool(tw is not None and float(wld["cer_pct"]) < tw),
                                    "tesseract_to_read_wild_error_ratio_x": round(tw / max(float(wld["cer_pct"]), 1e-6), 4) if tw is not None else None}
    if isinstance(sota_data, dict):
        ospl = ((sota_data.get("tasks") or {}).get("ocr") or {}).get("splits") or {}
        sp, sw, tw = ((ospl.get("printed_multifont") or {}).get("models") or {}).get("shobdo_read_v21_int8") or {}, ((ospl.get("wild_camera_printed") or {}).get("models") or {}).get("shobdo_read_v21_int8") or {}, ((ospl.get("wild_camera_printed") or {}).get("models") or {}).get("tesseract_5_ben") or {}
        if "cer_pct" in sp and "cer_pct" in sw:
            sr = compute_degradation_ratio(float(sp["cer_pct"]), float(sw["cer_pct"]))
            out["present"] = True
            out["sota_head_to_head_ocr"] = {"telemetry_file": f"results/telemetry/{FALLBACK_SOTA_FILE}", "printed_cer_pct": float(sp["cer_pct"]), "wild_camera_cer_pct": float(sw["cer_pct"]),
                                            "wild_vs_printed_delta_pp": sr["delta_pp"], "wild_vs_printed_ratio_x": sr["ratio_x"],
                                            "tesseract_wild_camera_cer_pct": float(tw["cer_pct"]) if "cer_pct" in tw else None,
                                            "beats_tesseract_wild_camera": bool("cer_pct" in tw and float(sw["cer_pct"]) < float(tw["cer_pct"]))}
    return out


def _extract_kn3_lm_monotonicity(kn_lm_data: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(kn_lm_data, dict):
        return {"present": False, "all_3_splits_monotonic_cer": False, "all_3_splits_monotonic_wer": False}
    sr, gop, lm_art = kn_lm_data.get("splits") or {}, kn_lm_data.get("global_operating_point") or {}, kn_lm_data.get("lm_artifact") or {}
    gper, ps, ac, aw = gop.get("per_split") or {}, {}, True, True
    for sp_n in EXPECTED_KN3_SPLITS:
        sp = sr.get(sp_n)
        gr, b8, op = ((sp or {}).get("greedy") or {}, (sp or {}).get("beam8") or {}, gper.get(sp_n) or (sp or {}).get("optimal_cell") or {}) if isinstance(sp, dict) else ({}, {}, {})
        if not isinstance(sp, dict) or not all("cer_pct" in d and "wer_pct" in d for d in (gr, b8, op)):
            ac = aw = False
            continue
        gc, bc, kc, gw, bw, kw = float(gr["cer_pct"]), float(b8["cer_pct"]), float(op["cer_pct"]), float(gr["wer_pct"]), float(b8["wer_pct"]), float(op["wer_pct"])
        cm, wm = check_kn3_monotonicity_triple(gc, bc, kc), check_kn3_monotonicity_triple(gw, bw, kw)
        ac, aw = ac and cm, aw and wm
        ps[sp_n] = {"n": int(sp.get("n", 0)), "greedy_cer_pct": gc, "beam8_cer_pct": bc, "kn3_lm_cer_pct": kc, "greedy_wer_pct": gw, "beam8_wer_pct": bw, "kn3_lm_wer_pct": kw,
                    "kn3_vs_beam8_delta_cer_pp": round(kc - bc, 4), "kn3_vs_beam8_delta_wer_pp": round(kw - bw, 4), "kn3_vs_greedy_delta_cer_pp": round(kc - gc, 4), "kn3_vs_greedy_delta_wer_pp": round(kw - gw, 4), "cer_strictly_monotonic": cm, "wer_strictly_monotonic": wm}
    return {"present": True, "telemetry_file": f"results/telemetry/{FALLBACK_EAR_KN_LM_FILE}", "experiment_id": kn_lm_data.get("experiment_id"),
            "lm_gzip_bytes": lm_art.get("gzip_bytes"), "lm_gzip_kb": lm_art.get("gzip_kb"), "leakage_violations": lm_art.get("leakage_violations"),
            "global_lm_weight": gop.get("lm_weight"), "global_word_bonus": gop.get("word_bonus"), "mean_delta_cer_pp": gop.get("mean_delta_cer_pp"), "mean_delta_wer_pp": gop.get("mean_delta_wer_pp"),
            "splits_audited": len(ps), "per_split": ps, "all_3_splits_monotonic_cer": bool(len(ps) == len(EXPECTED_KN3_SPLITS) and ac), "all_3_splits_monotonic_wer": bool(len(ps) == len(EXPECTED_KN3_SPLITS) and aw)}


def _extract_multimodal_stress_summary(stress_data: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(stress_data, dict):
        return {"available": False, "live": False, "dry_run": False, "telemetry_file": f"results/telemetry/{TELEMETRY_FILE}"}
    is_dry = bool(stress_data.get("dry_run", False))
    speech, ocr, roof = stress_data.get("speech_snr_stress") or {}, stress_data.get("ocr_visual_stress") or {}, stress_data.get("roofline_4modality") or {}
    nc = speech.get("noise_types") or {}
    nout, max_err, sp_ok, r_cers, r_wers = {}, 0.0, bool(nc), [], []
    for nt in ("white", "babble"):
        if not isinstance(nc.get(nt), dict):
            sp_ok = False
            continue
        lvls, ls = nc[nt].get("levels") or {}, {}
        for l in EXPECTED_SNR_LEVELS:
            if not isinstance((row := lvls.get(l)), dict):
                sp_ok = False
                continue
            if row.get("max_abs_snr_err_db") is not None:
                max_err = max(max_err, abs(float(row["max_abs_snr_err_db"])))
            b8, kn3, gr = row.get("beam8") or {}, row.get("beam8_kn3_lm") or {}, row.get("greedy") or {}
            rc = round(float(b8["cer_pct"]) - float(kn3["cer_pct"]), 4) if ("cer_pct" in b8 and "cer_pct" in kn3) else None
            rw = round(float(b8["wer_pct"]) - float(kn3["wer_pct"]), 4) if ("wer_pct" in b8 and "wer_pct" in kn3) else None
            if l != "clean":
                if rc is not None: r_cers.append(rc)
                if rw is not None: r_wers.append(rw)
            ls[l] = {**{k: row.get(k) for k in ("n", "snr_db", "achieved_mean_snr_db", "max_abs_snr_err_db")}, "greedy_cer_pct": gr.get("cer_pct"),
                     "beam8_cer_pct": b8.get("cer_pct"), "beam8_kn3_lm_cer_pct": kn3.get("cer_pct"), "beam8_wer_pct": b8.get("wer_pct"),
                     "beam8_kn3_lm_wer_pct": kn3.get("wer_pct"), "kn3_rescue_vs_beam8_cer_pp": rc, "kn3_rescue_vs_beam8_wer_pp": rw}
        sp_ok &= len(ls) == len(EXPECTED_SNR_LEVELS)
        nout[nt] = {"levels_present": len(ls), "levels": ls}

    ocr_raw = ocr.get("conditions") or {}
    clean_c = float(ocr_raw["clean"]["cer_pct"]) if isinstance(ocr_raw.get("clean"), dict) and "cer_pct" in ocr_raw["clean"] else None
    ocr_out, wd = {}, None
    for cond in EXPECTED_OCR_STRESS_CONDITIONS:
        if isinstance((row := ocr_raw.get(cond)), dict) and "cer_pct" in row:
            cv = float(row["cer_pct"])
            dp = round(cv - clean_c, 4) if clean_c is not None else row.get("delta_cer_vs_clean_pp")
            if cond != "clean" and dp is not None:
                wd = float(dp) if wd is None else max(wd, float(dp))
            ocr_out[cond] = {**{k: row.get(k) for k in ("n", "wer_pct", "exact_pct", "mean_confidence")}, "cer_pct": cv, "delta_cer_vs_clean_pp": dp,
                             "cer_ratio_vs_clean": round(cv / max(clean_c, 1e-6), 4) if clean_c is not None else row.get("cer_ratio_vs_clean")}
    rsum = {ek: {"status": ev.get("status"), **{(f"p50_{t}t_ms"): ((ev.get("per_thread") or {}).get(t) or {}).get("p50_ms") for t in ("1", "2", "4")},
                 "peak_rss_mb": ((ev.get("per_thread") or {}).get("1") or {}).get("peak_rss_mb") or ev.get("peak_rss_mb"), "recommended_threads": ev.get("recommended_threads")}
            for ek, ev in (roof.get("engines") or {}).items() if isinstance(ev, dict)}
    return {"available": True, "live": not is_dry, "dry_run": is_dry, "experiment_id": stress_data.get("experiment_id", "EXP-STRESS-001"),
            "telemetry_file": f"results/telemetry/{TELEMETRY_FILE}", "speech_complete": sp_ok, "ocr_complete": len(ocr_out) == len(EXPECTED_OCR_STRESS_CONDITIONS),
            "roofline_complete": all((rsum.get(k) or {}).get("status") == "ok" for k in ("voice_v2_lite", "sense_v2_loop4", "ear_v14_chunk_320ms", "read_v22_det_rec")),
            "max_abs_snr_err_db": round(max_err, 6), "snr_within_tolerance": bool(max_err <= SNR_TOLERANCE_DB),
            "mean_noisy_kn3_cer_rescue_pp": round(sum(r_cers) / len(r_cers), 4) if r_cers else None,
            "mean_noisy_kn3_wer_rescue_pp": round(sum(r_wers) / len(r_wers), 4) if r_wers else None,
            "speech_noise_types": nout, "ocr_conditions": ocr_out, "ocr_worst_delta_cer_pp": wd, "roofline_engines": rsum, "act_speedups": roof.get("act_speedups") or {}}


def run(robustness_path: Path | None = None, sota_path: Path | None = None, read_path: Path | None = None, ear_kn_lm_path: Path | None = None) -> dict[str, Any]:
    probes = _run_robustness_probes()
    loaded = [(_load_json_or_telemetry(p, f, repo_root=REPO_ROOT), f) for p, f in ((robustness_path, TELEMETRY_FILE), (sota_path, FALLBACK_SOTA_FILE), (read_path, FALLBACK_READ_FILE), (ear_kn_lm_path, FALLBACK_EAR_KN_LM_FILE))]
    (sd, _), (so, _), (rd, _), (kn, _) = loaded
    ss, s_snr, o_deg, k_m = _extract_multimodal_stress_summary(sd), _extract_sota_snr_summary(so), _extract_ocr_degradation_summary(rd, so), _extract_kn3_lm_monotonicity(kn)
    any_live = bool(ss["live"] or s_snr.get("present") or o_deg.get("present") or k_m.get("present"))
    afile, mode = (f"results/telemetry/{TELEMETRY_FILE}", "multimodal_stress_live" if ss["live"] else "multimodal_stress_dry_run") if sd is not None else ((f"results/telemetry/{FALLBACK_SOTA_FILE}", "committed_telemetry_fallback") if any_live else (f"results/telemetry/{TELEMETRY_FILE}", "pending_telemetry"))
    rv22, socr = o_deg.get("read_v22_int8") or {}, o_deg.get("sota_head_to_head_ocr") or {}
    rx = rv22.get("wild_vs_printed_ratio_x") if rv22.get("wild_vs_printed_ratio_x") is not None else socr.get("wild_vs_printed_ratio_x")
    obeats = bool(rv22.get("beats_tesseract_wild_camera", False) and rv22.get("beats_tesseract_printed", False)) if rv22 else bool(socr.get("beats_tesseract_wild_camera", False))
    metrics = {"experiment_id": ss.get("experiment_id", "EXP-STRESS-001") if ss["available"] else "EXP-STRESS-001-FALLBACK", "telemetry_mode": mode,
               "primary_telemetry_file": f"results/telemetry/{TELEMETRY_FILE}", "sources_loaded": [f"results/telemetry/{f}" for d, f in loaded if d is not None],
               "multimodal_stress_available": bool(ss["available"]), "multimodal_stress_live": bool(ss["live"]), "multimodal_stress": ss,
               "sota_asr_snr_sweep": s_snr, "ocr_wild_vs_printed_degradation": o_deg, "ear_kn3_lm_monotonicity": k_m, "wild_vs_printed_degradation_ratio_x": rx, "robustness_unit_probes": probes}
    s_fin = strict_json_finite(metrics, sd, so, rd, kn)
    if not any_live and sd is None:
        return {"axis": AXIS_ID, "name": AXIS_NAME, "title": AXIS_TITLE, "status": "pending_colab_telemetry", "telemetry_file": afile,
                "gates": {k: False for k in ("live_robustness_telemetry_present", "asr_snr_robustness_verified", "ear_kn3_lm_monotonic_all_3_splits", "ocr_wild_camera_beats_tesseract", "ocr_wild_vs_printed_ratio_bounded")} | {"robustness_unit_probes_ok": bool(probes["all_passed"]), "strict_json_finite": s_fin}, "metrics": metrics}
    asr_ok = bool(ss["speech_complete"] and ss["snr_within_tolerance"] and (s_snr.get("beats_whisper_all_levels", True) if s_snr.get("present") else True)) if ss["live"] else bool(s_snr.get("beats_whisper_all_levels", False))
    gates = {"live_robustness_telemetry_present": bool(any_live and not ss["dry_run"]), "asr_snr_robustness_verified": asr_ok,
             "ear_kn3_lm_monotonic_all_3_splits": bool(k_m.get("all_3_splits_monotonic_cer", False) and k_m.get("all_3_splits_monotonic_wer", False)),
             "ocr_wild_camera_beats_tesseract": obeats, "ocr_wild_vs_printed_ratio_bounded": bool(rx is not None and 0.0 < float(rx) <= MAX_WILD_TO_PRINTED_RATIO),
             "robustness_unit_probes_ok": bool(probes["all_passed"]), "strict_json_finite": s_fin}
    if ss["available"]:
        gates["multimodal_stress_not_dry_run"] = bool(not ss["dry_run"])
        if ss["live"]:
            gates["multimodal_stress_curves_complete"] = bool(ss["speech_complete"] and ss["ocr_complete"] and ss["roofline_complete"] and ss["snr_within_tolerance"])
    return {"axis": AXIS_ID, "name": AXIS_NAME, "title": AXIS_TITLE, "status": "ok" if all(gates.values()) else "degraded", "telemetry_file": afile, "gates": gates, "metrics": metrics}


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2, allow_nan=False))
