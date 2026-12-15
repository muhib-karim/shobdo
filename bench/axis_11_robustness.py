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

REPO_ROOT = Path(__file__).resolve().parents[1]

AXIS_ID = 11
AXIS_NAME = "multimodal_degradation_robustness"
AXIS_TITLE = "Multi-SNR Acoustic & Visual Degradation Robustness"

TELEMETRY_FILE = "multimodal_robustness_v1.json"
FALLBACK_SOTA_FILE = "sota_baselines_v1.json"
FALLBACK_READ_FILE = "read_v1.json"
FALLBACK_EAR_KN_LM_FILE = "ear_kn_lm_eval_v1.json"

EXPECTED_SNR_LEVELS: tuple[str, ...] = ("clean", "20db", "10db", "5db", "0db")
EXPECTED_KN3_SPLITS: tuple[str, ...] = ("subakko_bd_test", "indictts_in_test", "fleurs_bn_test")
EXPECTED_OCR_STRESS_CONDITIONS: tuple[str, ...] = (
    "clean",
    "gaussian_blur_sigma1_2",
    "rotation_pm5deg",
    "low_contrast_0_45x",
    "jpeg_q25",
)
SNR_TOLERANCE_DB = 0.25
MAX_WILD_TO_PRINTED_RATIO = 5.0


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


def _load_json_or_telemetry(override_path: Path | None, default_name: str) -> dict[str, Any] | None:
    if override_path is not None:
        return json.loads(override_path.read_text(encoding="utf-8")) if override_path.is_file() else None
    p = REPO_ROOT / "results" / "telemetry" / default_name
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def _biquad_bandpass_pure(samples: list[float], sample_rate: int = 16000, f0_hz: float = 1200.0, q: float = 0.75) -> list[float]:
    """Second-order constant-skirt biquad bandpass filter in pure Python (speech band 300-3400 Hz)."""
    if not samples:
        return []
    w0 = 2.0 * math.pi * f0_hz / float(sample_rate)
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)
    b0 = alpha
    b1 = 0.0
    b2 = -alpha
    a0 = 1.0 + alpha
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha

    nb0, nb1, nb2 = b0 / a0, b1 / a0, b2 / a0
    na1, na2 = a1 / a0, a2 / a0

    out = [0.0] * len(samples)
    x1 = x2 = y1 = y2 = 0.0
    for i, x0 in enumerate(samples):
        y0 = nb0 * x0 + nb1 * x1 + nb2 * x2 - na1 * y1 - na2 * y2
        out[i] = y0
        x2, x1 = x1, x0
        y2, y1 = y1, y0
    return out


def _generate_babble_like_noise_pure(n: int, rng: random.Random, sample_rate: int = 16000) -> list[float]:
    """Deterministic speech-band-limited (300-3400 Hz) multi-talker AM-modulated babble noise."""
    if n <= 0:
        return []
    acc = [0.0] * n
    # 4 overlapping speech-band voices with distinct syllabic modulation frequencies (2.5-5.5 Hz)
    mod_specs = ((2.7, 0.0, 900.0), (3.6, 1.3, 1350.0), (4.4, 2.4, 1800.0), (5.3, 3.9, 1100.0))
    for mod_hz, phase, center_hz in mod_specs:
        raw = [rng.gauss(0.0, 1.0) for _ in range(n)]
        band = _biquad_bandpass_pure(raw, sample_rate=sample_rate, f0_hz=center_hz, q=0.85)
        two_pi_f = 2.0 * math.pi * mod_hz / float(sample_rate)
        for i in range(n):
            env = 0.55 + 0.45 * math.sin(two_pi_f * i + phase)
            acc[i] += env * band[i]
    return acc


def mix_noise_at_exact_snr_pure(
    clean_wav: list[float],
    snr_db: float | None,
    *,
    noise_type: str = "white",
    seed: int = 20261215,
    sample_rate: int = 16000,
) -> list[float]:
    """Mix deterministic white or babble-like band-limited noise into clean_wav at exact target SNR (dB)."""
    if noise_type not in ("white", "babble"):
        raise ValueError(f"Unsupported noise_type {noise_type!r}; expected 'white' or 'babble'")
    n = len(clean_wav)
    if snr_db is None or n == 0:
        return [float(x) for x in clean_wav]
    target_snr = float(snr_db)
    if not math.isfinite(target_snr):
        raise ValueError(f"snr_db must be finite or None, got {snr_db!r}")

    sig_power = sum(x * x for x in clean_wav) / float(n)
    if sig_power <= 1e-12:
        return [float(x) for x in clean_wav]

    rng = random.Random(int(seed))
    if noise_type == "white":
        noise = [rng.gauss(0.0, 1.0) for _ in range(n)]
    else:
        noise = _generate_babble_like_noise_pure(n, rng, sample_rate=sample_rate)

    mean_n = sum(noise) / float(n)
    noise = [v - mean_n for v in noise]
    noise_power = sum(v * v for v in noise) / float(n)
    if noise_power <= 1e-18:
        return [float(x) for x in clean_wav]

    target_noise_power = sig_power / (10.0 ** (target_snr / 10.0))
    gain = math.sqrt(target_noise_power / noise_power)
    return [float(c) + gain * n_i for c, n_i in zip(clean_wav, noise)]


def measure_snr_db_pure(clean_wav: list[float], noisy_wav: list[float]) -> float:
    """Measure exact empirical SNR (dB) between clean reference and noisy signal."""
    if len(clean_wav) != len(noisy_wav) or not clean_wav:
        raise ValueError("clean_wav and noisy_wav must be non-empty and equal length")
    n = float(len(clean_wav))
    p_sig = sum(c * c for c in clean_wav) / n
    p_noise = sum((y - c) * (y - c) for c, y in zip(clean_wav, noisy_wav)) / n
    if p_noise <= 1e-18:
        return 120.0
    return 10.0 * math.log10(max(p_sig, 1e-18) / p_noise)


def compute_degradation_ratio(clean_cer_pct: float, stressed_cer_pct: float) -> dict[str, float]:
    """Compute degradation delta (pp) and multiplicative ratio (stressed / clean)."""
    c = float(clean_cer_pct)
    s = float(stressed_cer_pct)
    delta_pp = round(s - c, 4)
    ratio = round(s / max(c, 1e-6), 4)
    return {"clean_cer_pct": round(c, 4), "stressed_cer_pct": round(s, 4), "delta_pp": delta_pp, "ratio_x": ratio}


def check_kn3_monotonicity_triple(greedy_val: float, beam8_val: float, kn3_val: float) -> bool:
    """Return True iff KN3-LM strictly improves over Beam-8, which strictly improves over Greedy."""
    return bool(float(kn3_val) < float(beam8_val) < float(greedy_val))


def _high_freq_diff_ratio(sig: list[float]) -> float:
    """First-difference energy ratio proxy for high-frequency spectral content (white ~ 2.0, band-limited < 1.2)."""
    if len(sig) < 2:
        return 0.0
    p_sig = sum(x * x for x in sig) / float(len(sig))
    if p_sig <= 1e-18:
        return 0.0
    p_diff = sum((b - a) * (b - a) for a, b in zip(sig, sig[1:])) / float(len(sig) - 1)
    return p_diff / p_sig


def _run_robustness_probes() -> dict[str, Any]:
    """Run deterministic pure-Python robustness probes covering NFC corruption, SNR mixing, and ratios."""
    checks: dict[str, bool] = {}

    # 1. Bangla NFC + nukta canonicalization and NFD round-trip idempotence
    decomposed = "বা\u09a1\u09bcি প\u09a2\u09bcা   স\u09ae\u09af\u09bc"
    expected_nfc = "বা\u09dcি প\u09ddা স\u09ae\u09df"
    nfd_text = unicodedata.normalize("NFD", "বাংলাদেশের স্বাধীনতা ও সংস্কৃতি")
    norm_ocr = normalize_ocr_nfc(decomposed)
    norm_asr = normalize_transcript_nfc(decomposed)
    norm_nfd = normalize_ocr_nfc(nfd_text)
    checks["bangla_nfc_nukta_and_nfd_idempotent"] = bool(
        norm_ocr == expected_nfc
        and norm_asr == expected_nfc
        and norm_nfd == normalize_ocr_nfc(norm_nfd)
        and is_valid_bengali_nfc(norm_ocr)
        and is_valid_bengali_nfc(norm_nfd)
    )

    # 2. Bangla NFC corruption detection (leading matra, double hasanta, stacked kars, empty)
    corrupted_samples = (
        "\u09bfবাংলাদেশ",
        "ক\u09cd\u09cdষ",
        "বা\u09be\u09beংলা",
        "\u09cdঢাকা",
        "   ",
    )
    valid_samples = (
        "বাংলাদেশ",
        "আন্তর্জাতিক রেকর্ড",
        "ক্ষুদ্র ও মাঝারি শিল্প",
    )
    checks["bangla_nfc_corruption_rejected"] = bool(
        all(not is_valid_bengali_nfc(s) for s in corrupted_samples)
        and all(is_valid_bengali_nfc(s) for s in valid_samples)
    )

    # 3. CalibratedRepairGuard refuses high-confidence bypass on malformed NFC
    ocr_guard = CalibratedRepairGuard.for_ocr(conf_threshold=0.92, max_edit_ratio=0.18)
    dec_corrupt = ocr_guard.repair("\u09bfবাংলাদেশ", lambda _t: "বাংলাদেশ", confidence=0.99)
    dec_clean = ocr_guard.repair("বাংলাদেশ", lambda _t: "অন্যান্য", confidence=0.99)
    checks["bangla_nfc_guard_routes_corrupted"] = bool(
        (not dec_corrupt.bypassed)
        and dec_corrupt.accepted
        and dec_corrupt.text == "বাংলাদেশ"
        and dec_clean.bypassed
        and dec_clean.text == "বাংলাদেশ"
    )

    # 4. Deterministic multi-tone speech-like probe waveform (0.25 s at 16 kHz = 4000 samples)
    sr = 16000
    n_samples = 4000
    clean_sig = [
        0.5 * math.sin(2.0 * math.pi * 220.0 * i / sr)
        + 0.3 * math.sin(2.0 * math.pi * 660.0 * i / sr)
        + 0.15 * math.sin(2.0 * math.pi * 1540.0 * i / sr)
        for i in range(n_samples)
    ]

    snr_errors_white: dict[str, float] = {}
    snr_errors_babble: dict[str, float] = {}
    for target in (20.0, 10.0, 5.0, 0.0):
        noisy_w = mix_noise_at_exact_snr_pure(clean_sig, target, noise_type="white", seed=100 + int(target))
        noisy_b = mix_noise_at_exact_snr_pure(clean_sig, target, noise_type="babble", seed=200 + int(target))
        snr_errors_white[f"{int(target)}db"] = round(abs(measure_snr_db_pure(clean_sig, noisy_w) - target), 6)
        snr_errors_babble[f"{int(target)}db"] = round(abs(measure_snr_db_pure(clean_sig, noisy_b) - target), 6)

    clean_copy = mix_noise_at_exact_snr_pure(clean_sig, None, noise_type="white", seed=99)
    clean_snr = measure_snr_db_pure(clean_sig, clean_copy)
    checks["snr_mixing_white_within_0_25db"] = bool(
        clean_snr >= 100.0 and all(err <= SNR_TOLERANCE_DB for err in snr_errors_white.values())
    )
    checks["snr_mixing_babble_within_0_25db"] = bool(
        all(err <= SNR_TOLERANCE_DB for err in snr_errors_babble.values())
    )

    # 5. Band-limited babble noise has genuinely lower high-frequency energy than broadband white noise
    w_only = [y - c for c, y in zip(clean_sig, mix_noise_at_exact_snr_pure(clean_sig, 0.0, noise_type="white", seed=301))]
    b_only = [y - c for c, y in zip(clean_sig, mix_noise_at_exact_snr_pure(clean_sig, 0.0, noise_type="babble", seed=302))]
    hf_white = round(_high_freq_diff_ratio(w_only), 4)
    hf_babble = round(_high_freq_diff_ratio(b_only), 4)
    checks["babble_noise_is_band_limited"] = bool(hf_babble < hf_white * 0.70)

    # 6. Wild-vs-Printed degradation ratio arithmetic & KN3-LM monotonicity predicate sanity
    deg_probe = compute_degradation_ratio(1.87, 3.96)
    checks["wild_vs_printed_ratio_math_ok"] = bool(
        abs(deg_probe["delta_pp"] - 2.09) < 1e-4 and abs(deg_probe["ratio_x"] - (3.96 / 1.87)) < 1e-3
    )
    checks["kn3_monotonicity_predicate_ok"] = bool(
        check_kn3_monotonicity_triple(7.06, 6.66, 6.38)
        and (not check_kn3_monotonicity_triple(7.06, 6.66, 6.90))
        and (not check_kn3_monotonicity_triple(6.50, 6.66, 6.38))
    )

    passed = sum(1 for ok in checks.values() if ok)
    total = len(checks)
    return {
        "passed": passed,
        "total": total,
        "all_passed": passed == total,
        "snr_abs_errors_db": {"white": snr_errors_white, "babble": snr_errors_babble},
        "noise_hf_diff_ratio": {"white": hf_white, "babble": hf_babble},
        "checks": checks,
    }


def _extract_sota_snr_summary(sota_data: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(sota_data, dict):
        return {"present": False}
    snr = (sota_data.get("tasks") or {}).get("snr")
    if not isinstance(snr, dict):
        return {"present": False}
    models = snr.get("models") or {}
    shobdo = (models.get("shobdo_ear_v14_beam8") or {}).get("levels") or {}
    wtiny = (models.get("whisper_tiny") or {}).get("levels") or {}
    wbase = (models.get("whisper_base") or {}).get("levels") or {}

    levels_out: dict[str, dict[str, Any]] = {}
    beats_all = True
    for lvl in EXPECTED_SNR_LEVELS:
        s_row = shobdo.get(lvl)
        if not isinstance(s_row, dict) or "cer_pct" not in s_row:
            beats_all = False
            continue
        s_cer = float(s_row["cer_pct"])
        wt_cer = float(wtiny[lvl]["cer_pct"]) if isinstance(wtiny.get(lvl), dict) and "cer_pct" in wtiny[lvl] else None
        wb_cer = float(wbase[lvl]["cer_pct"]) if isinstance(wbase.get(lvl), dict) and "cer_pct" in wbase[lvl] else None
        beats_wt = (wt_cer is None) or (s_cer < wt_cer)
        beats_wb = (wb_cer is None) or (s_cer < wb_cer)
        if wt_cer is None and wb_cer is None:
            beats_all = False
        elif not (beats_wt and beats_wb):
            beats_all = False
        levels_out[lvl] = {
            "n": int(s_row.get("n", snr.get("n", 0))),
            "snr_db": s_row.get("snr_db"),
            "achieved_mean_snr_db": s_row.get("achieved_mean_snr_db"),
            "shobdo_ear_v14_beam8_cer_pct": s_cer,
            "shobdo_ear_v14_beam8_wer_pct": float(s_row["wer_pct"]) if "wer_pct" in s_row else None,
            "shobdo_cer_degradation_pp": s_row.get("cer_degradation_pp"),
            "whisper_tiny_cer_pct": wt_cer,
            "whisper_base_cer_pct": wb_cer,
            "beats_whisper_tiny_and_base": bool(beats_wt and beats_wb),
        }

    return {
        "present": True,
        "telemetry_file": f"results/telemetry/{FALLBACK_SOTA_FILE}",
        "split": snr.get("split"),
        "n": snr.get("n"),
        "noise_type": snr.get("noise_type"),
        "levels_present": len(levels_out),
        "levels": levels_out,
        "clean_to_20db_cer_delta_pp": (
            round(
                levels_out["20db"]["shobdo_ear_v14_beam8_cer_pct"]
                - levels_out["clean"]["shobdo_ear_v14_beam8_cer_pct"],
                4,
            )
            if "clean" in levels_out and "20db" in levels_out
            else None
        ),
        "clean_to_0db_cer_delta_pp": (models.get("shobdo_ear_v14_beam8") or {}).get("cer_degradation_clean_to_0db_pp"),
        "beats_whisper_all_levels": bool(len(levels_out) == len(EXPECTED_SNR_LEVELS) and beats_all),
    }


def _extract_ocr_degradation_summary(
    read_data: dict[str, Any] | None,
    sota_data: dict[str, Any] | None,
) -> dict[str, Any]:
    out: dict[str, Any] = {"present": False}

    if isinstance(read_data, dict):
        b_int8 = read_data.get("benchmarks_int8") or {}
        tess = read_data.get("tesseract_ben_baseline") or {}
        printed = b_int8.get("printed_multifont") or {}
        wild = b_int8.get("wild_camera_printed") or {}
        ui = b_int8.get("ui_screenshots") or {}
        htrd = b_int8.get("bn_htrd_handwritten") or {}
        if "cer_pct" in printed and "cer_pct" in wild:
            ratio_info = compute_degradation_ratio(float(printed["cer_pct"]), float(wild["cer_pct"]))
            tess_printed_cer = float(tess["printed_multifont"]["cer_pct"]) if "printed_multifont" in tess else None
            tess_wild_cer = float(tess["wild_camera_printed"]["cer_pct"]) if "wild_camera_printed" in tess else None
            out["present"] = True
            out["read_v22_int8"] = {
                "telemetry_file": f"results/telemetry/{FALLBACK_READ_FILE}",
                "revision": read_data.get("revision"),
                "ui_cer_pct": float(ui["cer_pct"]) if "cer_pct" in ui else None,
                "printed_cer_pct": float(printed["cer_pct"]),
                "printed_n": int(printed.get("n", 0)),
                "wild_camera_cer_pct": float(wild["cer_pct"]),
                "wild_camera_n": int(wild.get("n", 0)),
                "handwritten_cer_pct": float(htrd["cer_pct"]) if "cer_pct" in htrd else None,
                "wild_vs_printed_delta_pp": ratio_info["delta_pp"],
                "wild_vs_printed_ratio_x": ratio_info["ratio_x"],
                "tesseract_printed_cer_pct": tess_printed_cer,
                "tesseract_wild_camera_cer_pct": tess_wild_cer,
                "tesseract_wild_vs_printed_delta_pp": (
                    round(tess_wild_cer - tess_printed_cer, 4)
                    if (tess_printed_cer is not None and tess_wild_cer is not None)
                    else None
                ),
                "beats_tesseract_printed": bool(
                    tess_printed_cer is not None and float(printed["cer_pct"]) < tess_printed_cer
                ),
                "beats_tesseract_wild_camera": bool(
                    tess_wild_cer is not None and float(wild["cer_pct"]) < tess_wild_cer
                ),
                "tesseract_to_read_wild_error_ratio_x": (
                    round(tess_wild_cer / max(float(wild["cer_pct"]), 1e-6), 4)
                    if tess_wild_cer is not None
                    else None
                ),
            }

    if isinstance(sota_data, dict):
        ocr_splits = ((sota_data.get("tasks") or {}).get("ocr") or {}).get("splits") or {}
        p_models = (ocr_splits.get("printed_multifont") or {}).get("models") or {}
        w_models = (ocr_splits.get("wild_camera_printed") or {}).get("models") or {}
        sp = p_models.get("shobdo_read_v21_int8") or {}
        sw = w_models.get("shobdo_read_v21_int8") or {}
        tw = w_models.get("tesseract_5_ben") or {}
        if "cer_pct" in sp and "cer_pct" in sw:
            sota_ratio = compute_degradation_ratio(float(sp["cer_pct"]), float(sw["cer_pct"]))
            out["present"] = True
            out["sota_head_to_head_ocr"] = {
                "telemetry_file": f"results/telemetry/{FALLBACK_SOTA_FILE}",
                "printed_cer_pct": float(sp["cer_pct"]),
                "wild_camera_cer_pct": float(sw["cer_pct"]),
                "wild_vs_printed_delta_pp": sota_ratio["delta_pp"],
                "wild_vs_printed_ratio_x": sota_ratio["ratio_x"],
                "tesseract_wild_camera_cer_pct": float(tw["cer_pct"]) if "cer_pct" in tw else None,
                "beats_tesseract_wild_camera": bool("cer_pct" in tw and float(sw["cer_pct"]) < float(tw["cer_pct"])),
            }

    return out


def _extract_kn3_lm_monotonicity(kn_lm_data: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(kn_lm_data, dict):
        return {"present": False, "all_3_splits_monotonic_cer": False, "all_3_splits_monotonic_wer": False}

    splits_raw = kn_lm_data.get("splits") or {}
    global_op = kn_lm_data.get("global_operating_point") or {}
    global_per_split = global_op.get("per_split") or {}
    lm_art = kn_lm_data.get("lm_artifact") or {}

    per_split_out: dict[str, dict[str, Any]] = {}
    all_cer_mono = True
    all_wer_mono = True

    for sp_name in EXPECTED_KN3_SPLITS:
        sp = splits_raw.get(sp_name)
        if not isinstance(sp, dict):
            all_cer_mono = False
            all_wer_mono = False
            continue
        greedy = sp.get("greedy") or {}
        beam8 = sp.get("beam8") or {}
        op_row = global_per_split.get(sp_name) or sp.get("optimal_cell") or {}
        if not all("cer_pct" in d and "wer_pct" in d for d in (greedy, beam8, op_row)):
            all_cer_mono = False
            all_wer_mono = False
            continue

        g_cer, b_cer, k_cer = float(greedy["cer_pct"]), float(beam8["cer_pct"]), float(op_row["cer_pct"])
        g_wer, b_wer, k_wer = float(greedy["wer_pct"]), float(beam8["wer_pct"]), float(op_row["wer_pct"])
        cer_mono = check_kn3_monotonicity_triple(g_cer, b_cer, k_cer)
        wer_mono = check_kn3_monotonicity_triple(g_wer, b_wer, k_wer)
        all_cer_mono = all_cer_mono and cer_mono
        all_wer_mono = all_wer_mono and wer_mono

        per_split_out[sp_name] = {
            "n": int(sp.get("n", 0)),
            "greedy_cer_pct": g_cer,
            "beam8_cer_pct": b_cer,
            "kn3_lm_cer_pct": k_cer,
            "greedy_wer_pct": g_wer,
            "beam8_wer_pct": b_wer,
            "kn3_lm_wer_pct": k_wer,
            "kn3_vs_beam8_delta_cer_pp": round(k_cer - b_cer, 4),
            "kn3_vs_beam8_delta_wer_pp": round(k_wer - b_wer, 4),
            "kn3_vs_greedy_delta_cer_pp": round(k_cer - g_cer, 4),
            "kn3_vs_greedy_delta_wer_pp": round(k_wer - g_wer, 4),
            "cer_strictly_monotonic": cer_mono,
            "wer_strictly_monotonic": wer_mono,
        }

    return {
        "present": True,
        "telemetry_file": f"results/telemetry/{FALLBACK_EAR_KN_LM_FILE}",
        "experiment_id": kn_lm_data.get("experiment_id"),
        "lm_gzip_bytes": lm_art.get("gzip_bytes"),
        "lm_gzip_kb": lm_art.get("gzip_kb"),
        "leakage_violations": lm_art.get("leakage_violations"),
        "global_lm_weight": global_op.get("lm_weight"),
        "global_word_bonus": global_op.get("word_bonus"),
        "mean_delta_cer_pp": global_op.get("mean_delta_cer_pp"),
        "mean_delta_wer_pp": global_op.get("mean_delta_wer_pp"),
        "splits_audited": len(per_split_out),
        "per_split": per_split_out,
        "all_3_splits_monotonic_cer": bool(len(per_split_out) == len(EXPECTED_KN3_SPLITS) and all_cer_mono),
        "all_3_splits_monotonic_wer": bool(len(per_split_out) == len(EXPECTED_KN3_SPLITS) and all_wer_mono),
    }


def _extract_multimodal_stress_summary(stress_data: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(stress_data, dict):
        return {
            "available": False,
            "live": False,
            "dry_run": False,
            "telemetry_file": f"results/telemetry/{TELEMETRY_FILE}",
        }

    is_dry_run = bool(stress_data.get("dry_run", False))
    speech = stress_data.get("speech_snr_stress") or {}
    ocr = stress_data.get("ocr_visual_stress") or {}
    roofline = stress_data.get("roofline_4modality") or {}

    noise_types_out: dict[str, dict[str, Any]] = {}
    max_snr_err = 0.0
    speech_complete = True
    noisy_kn3_cer_rescues: list[float] = []
    noisy_kn3_wer_rescues: list[float] = []

    noise_curves = speech.get("noise_types") or {}
    if not noise_curves:
        speech_complete = False
    for ntype in ("white", "babble"):
        ncurve = noise_curves.get(ntype)
        if not isinstance(ncurve, dict):
            speech_complete = False
            continue
        levels = ncurve.get("levels") or {}
        lvl_summary: dict[str, Any] = {}
        for lvl in EXPECTED_SNR_LEVELS:
            row = levels.get(lvl)
            if not isinstance(row, dict):
                speech_complete = False
                continue
            err = row.get("max_abs_snr_err_db")
            if err is not None:
                max_snr_err = max(max_snr_err, abs(float(err)))
            b8 = row.get("beam8") or {}
            kn3 = row.get("beam8_kn3_lm") or {}
            gr = row.get("greedy") or {}
            if "cer_pct" in b8 and "cer_pct" in kn3:
                rescue_cer = round(float(b8["cer_pct"]) - float(kn3["cer_pct"]), 4)
                rescue_wer = (
                    round(float(b8["wer_pct"]) - float(kn3["wer_pct"]), 4)
                    if ("wer_pct" in b8 and "wer_pct" in kn3)
                    else None
                )
                if lvl != "clean":
                    noisy_kn3_cer_rescues.append(rescue_cer)
                    if rescue_wer is not None:
                        noisy_kn3_wer_rescues.append(rescue_wer)
            else:
                rescue_cer = None
                rescue_wer = None
            lvl_summary[lvl] = {
                "n": row.get("n"),
                "snr_db": row.get("snr_db"),
                "achieved_mean_snr_db": row.get("achieved_mean_snr_db"),
                "max_abs_snr_err_db": err,
                "greedy_cer_pct": gr.get("cer_pct"),
                "beam8_cer_pct": b8.get("cer_pct"),
                "beam8_kn3_lm_cer_pct": kn3.get("cer_pct"),
                "beam8_wer_pct": b8.get("wer_pct"),
                "beam8_kn3_lm_wer_pct": kn3.get("wer_pct"),
                "kn3_rescue_vs_beam8_cer_pp": rescue_cer,
                "kn3_rescue_vs_beam8_wer_pp": rescue_wer,
            }
        if len(lvl_summary) != len(EXPECTED_SNR_LEVELS):
            speech_complete = False
        noise_types_out[ntype] = {
            "levels_present": len(lvl_summary),
            "levels": lvl_summary,
        }

    ocr_conds_raw = ocr.get("conditions") or {}
    ocr_conds_out: dict[str, Any] = {}
    clean_ocr_cer = None
    if isinstance(ocr_conds_raw.get("clean"), dict) and "cer_pct" in ocr_conds_raw["clean"]:
        clean_ocr_cer = float(ocr_conds_raw["clean"]["cer_pct"])
    worst_ocr_delta_pp: float | None = None
    for cond in EXPECTED_OCR_STRESS_CONDITIONS:
        row = ocr_conds_raw.get(cond)
        if not isinstance(row, dict) or "cer_pct" not in row:
            continue
        cer_val = float(row["cer_pct"])
        delta_pp = round(cer_val - clean_ocr_cer, 4) if clean_ocr_cer is not None else row.get("delta_cer_vs_clean_pp")
        if cond != "clean" and delta_pp is not None:
            worst_ocr_delta_pp = float(delta_pp) if worst_ocr_delta_pp is None else max(worst_ocr_delta_pp, float(delta_pp))
        ocr_conds_out[cond] = {
            "n": row.get("n"),
            "cer_pct": cer_val,
            "wer_pct": row.get("wer_pct"),
            "exact_pct": row.get("exact_pct"),
            "mean_confidence": row.get("mean_confidence"),
            "delta_cer_vs_clean_pp": delta_pp,
            "cer_ratio_vs_clean": (
                round(cer_val / max(clean_ocr_cer, 1e-6), 4)
                if clean_ocr_cer is not None
                else row.get("cer_ratio_vs_clean")
            ),
        }
    ocr_complete = len(ocr_conds_out) == len(EXPECTED_OCR_STRESS_CONDITIONS)

    engines_raw = roofline.get("engines") or {}
    roofline_summary: dict[str, Any] = {}
    for eng_key, eng_val in engines_raw.items():
        if not isinstance(eng_val, dict):
            continue
        pt = eng_val.get("per_thread") or {}
        t1 = pt.get("1") or {}
        t2 = pt.get("2") or {}
        t4 = pt.get("4") or {}
        roofline_summary[eng_key] = {
            "status": eng_val.get("status"),
            "p50_1t_ms": t1.get("p50_ms"),
            "p50_2t_ms": t2.get("p50_ms"),
            "p50_4t_ms": t4.get("p50_ms"),
            "peak_rss_mb": t1.get("peak_rss_mb") or eng_val.get("peak_rss_mb"),
            "recommended_threads": eng_val.get("recommended_threads"),
        }
    required_roofline_families = ("voice_v2_lite", "sense_v2_loop4", "ear_v14_chunk_320ms", "read_v22_det_rec")
    roofline_complete = all(
        (roofline_summary.get(k) or {}).get("status") == "ok" for k in required_roofline_families
    )

    return {
        "available": True,
        "live": not is_dry_run,
        "dry_run": is_dry_run,
        "experiment_id": stress_data.get("experiment_id", "EXP-STRESS-001"),
        "telemetry_file": f"results/telemetry/{TELEMETRY_FILE}",
        "speech_complete": speech_complete,
        "ocr_complete": ocr_complete,
        "roofline_complete": roofline_complete,
        "max_abs_snr_err_db": round(max_snr_err, 6),
        "snr_within_tolerance": bool(max_snr_err <= SNR_TOLERANCE_DB),
        "mean_noisy_kn3_cer_rescue_pp": (
            round(sum(noisy_kn3_cer_rescues) / len(noisy_kn3_cer_rescues), 4) if noisy_kn3_cer_rescues else None
        ),
        "mean_noisy_kn3_wer_rescue_pp": (
            round(sum(noisy_kn3_wer_rescues) / len(noisy_kn3_wer_rescues), 4) if noisy_kn3_wer_rescues else None
        ),
        "speech_noise_types": noise_types_out,
        "ocr_conditions": ocr_conds_out,
        "ocr_worst_delta_cer_pp": worst_ocr_delta_pp,
        "roofline_engines": roofline_summary,
        "act_speedups": roofline.get("act_speedups") or {},
    }


def run(
    robustness_path: Path | None = None,
    sota_path: Path | None = None,
    read_path: Path | None = None,
    ear_kn_lm_path: Path | None = None,
) -> dict[str, Any]:
    """Execute Axis 11: Multi-SNR Acoustic & Visual Degradation Robustness."""
    probes = _run_robustness_probes()

    stress_data = _load_json_or_telemetry(robustness_path, TELEMETRY_FILE)
    sota_data = _load_json_or_telemetry(sota_path, FALLBACK_SOTA_FILE)
    read_data = _load_json_or_telemetry(read_path, FALLBACK_READ_FILE)
    kn_lm_data = _load_json_or_telemetry(ear_kn_lm_path, FALLBACK_EAR_KN_LM_FILE)

    stress_summary = _extract_multimodal_stress_summary(stress_data)
    sota_snr = _extract_sota_snr_summary(sota_data)
    ocr_deg = _extract_ocr_degradation_summary(read_data, sota_data)
    kn3_mono = _extract_kn3_lm_monotonicity(kn_lm_data)

    sources_loaded: list[str] = []
    if stress_data is not None:
        sources_loaded.append(f"results/telemetry/{TELEMETRY_FILE}")
    if sota_data is not None:
        sources_loaded.append(f"results/telemetry/{FALLBACK_SOTA_FILE}")
    if read_data is not None:
        sources_loaded.append(f"results/telemetry/{FALLBACK_READ_FILE}")
    if kn_lm_data is not None:
        sources_loaded.append(f"results/telemetry/{FALLBACK_EAR_KN_LM_FILE}")

    any_live_source = bool(
        stress_summary["live"] or sota_snr.get("present") or ocr_deg.get("present") or kn3_mono.get("present")
    )

    if stress_data is not None:
        active_telemetry_file = f"results/telemetry/{TELEMETRY_FILE}"
        telemetry_mode = "multimodal_stress_live" if stress_summary["live"] else "multimodal_stress_dry_run"
    elif any_live_source:
        active_telemetry_file = f"results/telemetry/{FALLBACK_SOTA_FILE}"
        telemetry_mode = "committed_telemetry_fallback"
    else:
        active_telemetry_file = f"results/telemetry/{TELEMETRY_FILE}"
        telemetry_mode = "pending_telemetry"

    # Extract canonical Wild-vs-Printed ratio (prefer live Read v2.2 read_v1.json, fallback to SOTA OCR)
    read_v22 = ocr_deg.get("read_v22_int8") or {}
    sota_ocr = ocr_deg.get("sota_head_to_head_ocr") or {}
    wild_to_printed_ratio = read_v22.get("wild_vs_printed_ratio_x")
    if wild_to_printed_ratio is None:
        wild_to_printed_ratio = sota_ocr.get("wild_vs_printed_ratio_x")

    ocr_beats_tess = bool(
        read_v22.get("beats_tesseract_wild_camera", False)
        and read_v22.get("beats_tesseract_printed", False)
    ) if read_v22 else bool(sota_ocr.get("beats_tesseract_wild_camera", False))

    metrics: dict[str, Any] = {
        "experiment_id": (
            stress_summary.get("experiment_id", "EXP-STRESS-001")
            if stress_summary["available"]
            else "EXP-STRESS-001-FALLBACK"
        ),
        "telemetry_mode": telemetry_mode,
        "primary_telemetry_file": f"results/telemetry/{TELEMETRY_FILE}",
        "sources_loaded": sources_loaded,
        "multimodal_stress_available": bool(stress_summary["available"]),
        "multimodal_stress_live": bool(stress_summary["live"]),
        "multimodal_stress": stress_summary,
        "sota_asr_snr_sweep": sota_snr,
        "ocr_wild_vs_printed_degradation": ocr_deg,
        "ear_kn3_lm_monotonicity": kn3_mono,
        "wild_vs_printed_degradation_ratio_x": wild_to_printed_ratio,
        "robustness_unit_probes": probes,
    }

    raw_finite = all(
        _all_finite(blob)
        for blob in (stress_data, sota_data, read_data, kn_lm_data)
        if blob is not None
    )
    metrics_finite = _all_finite(metrics)
    if metrics_finite:
        try:
            json.dumps(metrics, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError):
            metrics_finite = False

    if not any_live_source and stress_data is None:
        gates = {
            "live_robustness_telemetry_present": False,
            "asr_snr_robustness_verified": False,
            "ear_kn3_lm_monotonic_all_3_splits": False,
            "ocr_wild_camera_beats_tesseract": False,
            "ocr_wild_vs_printed_ratio_bounded": False,
            "robustness_unit_probes_ok": bool(probes["all_passed"]),
            "strict_json_finite": bool(raw_finite and metrics_finite),
        }
        return {
            "axis": AXIS_ID,
            "name": AXIS_NAME,
            "title": AXIS_TITLE,
            "status": "pending_colab_telemetry",
            "telemetry_file": active_telemetry_file,
            "gates": gates,
            "metrics": metrics,
        }

    asr_snr_ok = bool(sota_snr.get("beats_whisper_all_levels", False))
    if stress_summary["live"]:
        asr_snr_ok = bool(
            stress_summary["speech_complete"]
            and stress_summary["snr_within_tolerance"]
            and (sota_snr.get("beats_whisper_all_levels", True) if sota_snr.get("present") else True)
        )

    gates = {
        "live_robustness_telemetry_present": bool(any_live_source and (not stress_summary["dry_run"])),
        "asr_snr_robustness_verified": asr_snr_ok,
        "ear_kn3_lm_monotonic_all_3_splits": bool(
            kn3_mono.get("all_3_splits_monotonic_cer", False)
            and kn3_mono.get("all_3_splits_monotonic_wer", False)
        ),
        "ocr_wild_camera_beats_tesseract": ocr_beats_tess,
        "ocr_wild_vs_printed_ratio_bounded": bool(
            wild_to_printed_ratio is not None and 0.0 < float(wild_to_printed_ratio) <= MAX_WILD_TO_PRINTED_RATIO
        ),
        "robustness_unit_probes_ok": bool(probes["all_passed"]),
        "strict_json_finite": bool(raw_finite and metrics_finite),
    }

    if stress_summary["available"]:
        gates["multimodal_stress_not_dry_run"] = bool(not stress_summary["dry_run"])
        if stress_summary["live"]:
            gates["multimodal_stress_curves_complete"] = bool(
                stress_summary["speech_complete"]
                and stress_summary["ocr_complete"]
                and stress_summary["roofline_complete"]
                and stress_summary["snr_within_tolerance"]
            )

    status = "ok" if all(gates.values()) else "degraded"
    return {
        "axis": AXIS_ID,
        "name": AXIS_NAME,
        "title": AXIS_TITLE,
        "status": status,
        "telemetry_file": active_telemetry_file,
        "gates": gates,
        "metrics": metrics,
    }


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2, allow_nan=False))
