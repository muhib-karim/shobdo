"""EXP-SOTA-001: Reproducible Live Cross-Paradigm External SOTA Head-to-Head Pareto Benchmark Harness."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import csv, gc, hashlib, io, json, math, os, platform, random, re, statistics, subprocess, sys, tempfile, time
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/content/shobdo/repo") if Path("/content/shobdo/repo").is_dir() else Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.metrics_core import cer, edit_distance, paired_bootstrap_ci, wer  # noqa: E402
from bench.pareto import PUBLISHED_BANGLAT5_REF, compute_pareto_frontier  # noqa: E402
from scripts._train_core import (  # noqa: E402
    add_noise_at_snr_db as _core_add_noise, decode_audio_16k as _core_decode_audio, ensure_pkgs, fast_log_mel_16k as _core_fast_log_mel,
    get_process_rss_mb, measure_snr_db as _core_measure_snr, normalize_bn_nfc as _core_norm_bn_nfc, sanitize_json_value,
    stream_ear_log_probs as _core_stream_ear, write_strict_json as _core_write_strict_json,
)
from shobdo_voice.text import PHONE_SET, phonemize  # noqa: E402

EXPERIMENT_ID, SCHEMA_VERSION = "EXP-SOTA-001", 1
DEFAULT_MODELS_DIR, DEFAULT_OUT_DIR, DEFAULT_WORK_DIR = Path("web/models"), Path("/content/shobdo/out"), Path("/content/shobdo/sota_work")
DEFAULT_SEED, DEFAULT_N_ASR, DEFAULT_N_SNR, DEFAULT_N_OCR, DEFAULT_N_TTS, DEFAULT_N_SENSE, DEFAULT_CPU_TIMING_N, DEFAULT_CPU_TIMING_CAP_S, DEFAULT_BOOTSTRAP_RESAMPLES = 20261209, 100, 40, 100, 40, 100, 20, 90.0, 1000
DEFAULT_EAR_KN3_LM_FILENAME, DEFAULT_EAR_KN3_LM_WEIGHT, DEFAULT_EAR_KN3_WORD_BONUS, DEFAULT_EAR_KN3_CHAR_BACKOFF_WEIGHT = "shobdo-ear-kn3-lm.json.gz", 0.20, 0.15, 0.70

VALID_TASKS: tuple[str, ...] = ("asr", "snr", "ocr", "tts", "sense")
ASR_SPLITS: tuple[str, ...] = ("subakko_bd_test", "indictts_in_test", "fleurs_bn_test")
SNR_LEVELS: tuple[str | int, ...] = ("clean", 20, 10, 5, 0)
SNR_MODELS: tuple[str, ...] = ("shobdo_ear_v14_beam8", "whisper_tiny", "whisper_base")
OCR_SPLITS: tuple[str, ...] = ("printed_multifont", "wild_camera_printed", "bn_htrd_handwritten")
SENSE_SPLITS: tuple[str, ...] = ("vashantor_dialect_test", "banglatlit_bn_test")
VASHANTOR_REGIONS: tuple[str, ...] = ("Barishal", "Chittagong", "Mymensingh", "Noakhali", "Sylhet")
_DIALECT_TAG_RE = re.compile(r"^\s*\[([^\]]+)\]\s*")
_ASR_PUNCT_TABLE = str.maketrans({ch: " " for ch in ("।|,.;:?!\"'()-\u2013" + chr(0x2014) + "[]{}")})

ASR_MODELS_CATALOG: tuple[dict[str, Any], ...] = (
    {"key": "shobdo_ear_v14_beam8", "label": "Shobdo Ear v1.4 INT8 (Beam-8, 320ms Streaming)", "paradigm": "streaming_ctc_onnx_int8", "hf_id": None, "onnx_file": "shobdo-ear-fc22-int8.onnx", "default_disk_mb": 23.31, "default_param_millions": 20.56, "license": "Apache-2.0", "is_streaming": True, "beam_size": 8, "is_anchor": True},
    {"key": "shobdo_ear_v14_greedy", "label": "Shobdo Ear v1.4 INT8 (Greedy, 320ms Streaming)", "paradigm": "streaming_ctc_onnx_int8", "hf_id": None, "onnx_file": "shobdo-ear-fc22-int8.onnx", "default_disk_mb": 23.31, "default_param_millions": 20.56, "license": "Apache-2.0", "is_streaming": True, "beam_size": 1, "is_anchor": False},
    {"key": "whisper_tiny", "label": "OpenAI Whisper-Tiny (39M)", "paradigm": "encoder_decoder_transformer", "hf_id": "openai/whisper-tiny", "default_disk_mb": 151.0, "default_param_millions": 39.0, "license": "Apache-2.0", "is_streaming": False, "force_bn_whisper": True, "eval_only": True},
    {"key": "whisper_base", "label": "OpenAI Whisper-Base (74M)", "paradigm": "encoder_decoder_transformer", "hf_id": "openai/whisper-base", "default_disk_mb": 290.0, "default_param_millions": 74.0, "license": "Apache-2.0", "is_streaming": False, "force_bn_whisper": True, "eval_only": True},
    {"key": "whisper_small", "label": "OpenAI Whisper-Small (244M)", "paradigm": "encoder_decoder_transformer", "hf_id": "openai/whisper-small", "default_disk_mb": 967.0, "default_param_millions": 244.0, "license": "Apache-2.0", "is_streaming": False, "force_bn_whisper": True, "eval_only": True},
    {"key": "bangla_asr", "label": "BanglaASR (bangla-speech-processing/BanglaASR)", "paradigm": "bangla_finetuned_asr", "hf_id": "bangla-speech-processing/BanglaASR", "default_disk_mb": 967.0, "default_param_millions": 241.7, "license": "MIT", "is_streaming": False, "force_bn_whisper": False, "eval_only": False},
    {"key": "whisper_large_v3_turbo", "label": "OpenAI Whisper-Large-v3-Turbo (809M, Teacher Ceiling)", "paradigm": "encoder_decoder_transformer", "hf_id": "openai/whisper-large-v3-turbo", "default_disk_mb": 1620.0, "default_param_millions": 809.0, "license": "MIT", "is_streaming": False, "force_bn_whisper": True, "is_teacher_ceiling": True, "eval_only": False},
)
OCR_MODELS_CATALOG: tuple[dict[str, Any], ...] = (
    {"key": "shobdo_read_v21_int8", "label": "Shobdo Read v2.1 INT8 (DBNet-Lite + SVTR-LCNet)", "paradigm": "edge_cnn_transformer_ctc_int8", "det_file": "shobdo-read-det-int8.onnx", "rec_file": "shobdo-read-rec-int8.onnx", "default_disk_mb": 6.19, "default_param_millions": 3.09, "license": "Apache-2.0", "is_anchor": True},
    {"key": "tesseract_5_ben", "label": "Tesseract 5 LSTM (ben, --psm 7)", "paradigm": "classical_lstm_ocr", "default_disk_mb": 14.9, "default_param_millions": None, "license": "Apache-2.0", "is_anchor": False},
    {"key": "easyocr_bn", "label": "EasyOCR Bengali (CRAFT + CRNN)", "paradigm": "pytorch_crnn_ocr", "default_disk_mb": 105.0, "default_param_millions": 25.0, "license": "Apache-2.0", "is_anchor": False},
)
TTS_MODELS_CATALOG: tuple[dict[str, Any], ...] = (
    {"key": "shobdo_voice_v2_pro_int8", "label": "Shobdo Voice v2.0 Pro INT8 (Source-Filter)", "paradigm": "source_filter_onnx_int8", "hf_id": None, "onnx_file": "shobdo-voice-v2-pro-int8.onnx", "default_disk_mb": 9.95, "default_param_millions": 4.64, "sample_rate_hz": 24000, "license": "Apache-2.0", "is_anchor": True},
    {"key": "shobdo_voice_v2_lite_int8", "label": "Shobdo Voice v2.0 Lite INT8 (Source-Filter)", "paradigm": "source_filter_onnx_int8", "hf_id": None, "onnx_file": "shobdo-voice-v2-lite-int8.onnx", "default_disk_mb": 9.13, "default_param_millions": 3.97, "sample_rate_hz": 24000, "license": "Apache-2.0", "is_anchor": False},
    {"key": "mms_tts_ben", "label": "Meta MMS-TTS-ben (VITS, eval_only)", "paradigm": "vits_end_to_end", "hf_id": "facebook/mms-tts-ben", "default_disk_mb": 145.0, "default_param_millions": 36.3, "sample_rate_hz": 16000, "license": "CC-BY-NC-4.0", "eval_only": True, "is_anchor": False},
)
SENSE_MODELS_CATALOG: tuple[dict[str, Any], ...] = (
    {"key": "shobdo_sense_v2_int8", "label": "Shobdo Sense v2.0 INT8 (4-Loop Hybrid Encoder + 8-Layer Decoder)", "paradigm": "universal_transformer_onnx_int8", "hf_id": None, "encoder_file": "shobdo-sense-encoder-int8.onnx", "decoder_file": "shobdo-sense-decoder-int8.onnx", "default_disk_mb": 48.13, "default_param_millions": 45.26, "num_modes": 10, "license": "Apache-2.0", "is_anchor": True},
    {"key": "flan_t5_small_cleanroom", "label": "Google Flan-T5-Small (77M, Clean-Room Apache-2.0 Seq2Seq Baseline)", "paradigm": "encoder_decoder_transformer", "hf_id": "google/flan-t5-small", "default_disk_mb": 308.0, "default_param_millions": 77.0, "num_modes": 1, "license": "Apache-2.0", "is_anchor": False},
    {"key": "banglat5_247m_published", "label": "Published BanglaT5 (247M, Reference-Only; Blocked From Download/Distillation)", "paradigm": "published_reference_only", "hf_id": None, "default_disk_mb": float(PUBLISHED_BANGLAT5_REF["size_mb"]), "default_param_millions": round(float(PUBLISHED_BANGLAT5_REF["params"]) / 1e6, 2), "num_modes": int(PUBLISHED_BANGLAT5_REF["num_modes"]), "license": "published_reference_only", "blocked_from_download": True, "is_anchor": False},
)

SENSE_PROVENANCE_SOURCES: tuple[str, ...] = ("google/flan-t5-small", "aplycaebous/BanglaTLit", "zmsali/bangla-dialect-normalization")
REQUIRED_PROVENANCE_SOURCES: tuple[str, ...] = ("SUST-CSE-Speech/SUBAK.KO", "SPRINGLab/IndicTTS_Bengali", "google/fleurs", "aplycaebous/BanglaTLit", "zmsali/bangla-dialect-normalization", "Reza2kn/bangla-ocr-double-benchmark", "google-fonts/bengali-ofl-12", "bangla-speech-processing/BanglaASR", "openai/whisper-large-v3-turbo", "openai/whisper-tiny", "openai/whisper-base", "openai/whisper-small", "facebook/mms-tts-ben")
EXTERNAL_EVAL_ONLY_IDS: tuple[str, ...] = ("openai/whisper-tiny", "openai/whisper-base", "openai/whisper-small", "facebook/mms-tts-ben")
_DRY_RUN_SENTENCES: tuple[str, ...] = ("আমি বাংলায় গান গাই।", "বাংলাদেশের রাজধানী ঢাকা শহরে অনেক মানুষ বসবাস করে।", "সকালে ঘুম থেকে উঠে আমি চা পান করি।", "পাঠ্যবই পড়ে আমরা অনেক নতুন বিষয় জানতে পারি।", "নদীর তীরে বসে বিকেলের বাতাস উপভোগ করছি।", "ভালো কাজের জন্য সবাই প্রশংসা করে।", "শিক্ষা ছাড়া কোনো জাতি উন্নতি করতে পারে না।", "বর্ষাকালে আমাদের দেশে প্রচুর বৃষ্টি হয়।", "কম্পিউটার ও মোবাইল ফোন আজ আমাদের নিত্যসঙ্গী।", "আগামীকাল সকাল আটটায় ট্রেন ছেড়ে যাবে।")


def sanitize_json_finite(value: Any) -> Any:
    return sanitize_json_value(value)


def write_strict_json(path: Path, payload: Mapping[str, Any]) -> Path:
    _core_write_strict_json(path, dict(payload), sanitize=True)
    return path


def verify_sota_provenance(registry_path: Path | None = None, *, include_sense: bool = False) -> dict[str, Any]:
    reg_p = Path(registry_path) if registry_path is not None else (REPO_ROOT / "data" / "provenance_registry.json")
    if not reg_p.is_file():
        raise FileNotFoundError(f"Missing provenance registry: {reg_p}")
    reg = json.loads(reg_p.read_text(encoding="utf-8"))
    allowed, blocked, by_id = set(reg.get("allowed_spdx") or []), [str(b).lower() for b in (reg.get("blocked_sources") or [])], {str(e["id"]): e for e in (reg.get("entries") or [])}
    sources_to_check = list(REQUIRED_PROVENANCE_SOURCES) + ([s for s in SENSE_PROVENANCE_SOURCES if s not in REQUIRED_PROVENANCE_SOURCES] if include_sense else [])
    verified, violations = {}, (["Expected csebuetnlp/banglat5 to remain in blocked_sources"] if include_sense and "csebuetnlp/banglat5" not in blocked else [])
    for src_id in sources_to_check:
        violations.extend(f"Blocked source {blk!r} matched {src_id!r}" for blk in blocked if blk in src_id.lower())
        if (ent := by_id.get(src_id)) is None:
            violations.append(f"Unregistered source {src_id!r} in {reg_p}"); continue
        kind, spdx = str(ent.get("kind", "")), str(ent.get("spdx", ""))
        if kind != "eval_only" and spdx not in allowed:
            violations.append(f"Disallowed SPDX {spdx!r} on non-eval_only source {src_id!r}")
        if src_id in EXTERNAL_EVAL_ONLY_IDS and (kind != "eval_only" or ent.get("distillation_ok", False)):
            violations.append(f"External baseline {src_id!r} must have kind='eval_only' and distillation_ok=False")
        verified[src_id] = {"kind": kind, "spdx": spdx, "distillation_ok": bool(ent.get("distillation_ok", False))}
    if violations:
        raise ValueError("EXP-SOTA-001 provenance check failed: " + "; ".join(violations))
    return {"registry_path": str(reg_p), "verified_count": len(verified), "eval_only_ids": list(EXTERNAL_EVAL_ONLY_IDS), "sense_cleanroom_baseline": "google/flan-t5-small" if include_sense else None, "banglat5_blocked_reference_only": bool("csebuetnlp/banglat5" in blocked), "violations": [], "ok": True, "sources": verified}


def normalize_bn_nfc(text: str) -> str:
    return _core_norm_bn_nfc(text)


def normalize_asr_text(text: str) -> str:
    return " ".join(normalize_bn_nfc(text).translate(_ASR_PUNCT_TABLE).split())


def phones_only_bn(text: str) -> list[str]:
    try:
        return [sym for sym in phonemize(text, mode="phonological").symbols if sym in PHONE_SET]
    except ValueError:
        return []


def score_text_predictions(refs: Sequence[str], hyps: Sequence[str], *, mode: str = "asr", compute_per: bool = False) -> dict[str, Any]:
    if len(refs) != len(hyps):
        raise ValueError(f"refs ({len(refs)}) and hyps ({len(hyps)}) must have equal length")
    if not refs:
        out: dict[str, Any] = {"n": 0, "cer_pct": 0.0, "wer_pct": 0.0, "exact_pct": 0.0, "per_item_cer_pct": [], "per_item_wer_pct": []}
        return {**out, "per_pct": 0.0, "per_item_per_pct": []} if compute_per else out
    norm_fn, ced, ctot, wed, wtot, ped, ptot, exact, item_cer, item_wer, item_per = (normalize_asr_text if mode in ("asr", "tts") else normalize_bn_nfc), 0, 0, 0, 0, 0, 0, 0, [], [], []
    for r_raw, h_raw in zip(refs, hyps):
        rn, hn = norm_fn(r_raw), norm_fn(h_raw)
        r_ch, h_ch, r_w, h_w = list(rn.replace(" ", "")), list(hn.replace(" ", "")), rn.split(), hn.split()
        ced += edit_distance(r_ch, h_ch); ctot += max(len(r_ch), 1); wed += edit_distance(r_w, h_w); wtot += max(len(r_w), 1)
        exact += int(rn == hn); item_cer.append(cer(rn, hn) * 100.0); item_wer.append(wer(rn, hn) * 100.0)
        if compute_per:
            rp, hp = phones_only_bn(r_raw), phones_only_bn(h_raw)
            pe, pn = edit_distance(rp, hp), max(len(rp), 1); ped += pe; ptot += pn; item_per.append((pe / float(pn)) * 100.0)
    res: dict[str, Any] = {"n": len(refs), "cer_pct": round(100.0 * ced / max(ctot, 1), 2), "wer_pct": round(100.0 * wed / max(wtot, 1), 2), "exact_pct": round(100.0 * exact / len(refs), 2), "per_item_cer_pct": item_cer, "per_item_wer_pct": item_wer}
    return {**res, "per_pct": round(100.0 * ped / max(ptot, 1), 2), "per_item_per_pct": item_per} if compute_per else res


def compute_paired_comparison(shobdo_per_item: Mapping[str, Sequence[float]], baseline_per_item: Mapping[str, Sequence[float]], *, metrics: Sequence[str] = ("cer", "wer"), n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for idx, m in enumerate(metrics):
        a, b = list(shobdo_per_item.get(f"per_item_{m}_pct") or ()), list(baseline_per_item.get(f"per_item_{m}_pct") or ())
        if a and len(a) == len(b):
            out[m] = {**paired_bootstrap_ci(a, b, n_resamples=int(n_resamples), alpha=0.05, seed=int(seed) + idx * 101), "direction": "shobdo_minus_baseline_negative_is_better", "n_resamples": int(n_resamples)}
    return out


def compute_pareto_efficiency(*, shobdo_disk_mb: float, shobdo_speed_metric: float, shobdo_err_pct: float, baseline_disk_mb: float, baseline_speed_metric: float, baseline_err_pct: float, is_anchor: bool = False) -> dict[str, Any]:
    if is_anchor:
        return {"size_ratio_vs_shobdo": 1.0, "cpu_speedup_vs_shobdo": 1.0, "pareto_dominated_by_shobdo": False}
    return {"size_ratio_vs_shobdo": round(float(baseline_disk_mb) / max(float(shobdo_disk_mb), 1e-6), 2), "cpu_speedup_vs_shobdo": round(float(baseline_speed_metric) / max(float(shobdo_speed_metric), 1e-6), 2), "pareto_dominated_by_shobdo": bool(float(shobdo_disk_mb) < float(baseline_disk_mb) and float(shobdo_speed_metric) < float(baseline_speed_metric) and float(shobdo_err_pct) < float(baseline_err_pct))}


def compute_split_pareto_frontier(models_dict: Mapping[str, Mapping[str, Any]], *, speed_key: str, error_key: str) -> dict[str, Any]:
    pts = [{"id": mk, "disk_mb": float(rec["disk_mb"]), speed_key: float(rec[speed_key]), error_key: float(rec[error_key])} for mk, rec in models_dict.items() if rec.get("status") in ("ok", "dry_run_synthetic") and all(rec.get(k) is not None for k in ("disk_mb", speed_key, error_key))]
    if not pts:
        return {"point_count": 0, "frontier_ids": [], "dominated_ids": [], "hypervolume_normalized": 0.0}
    pf = compute_pareto_frontier(pts, minimize_keys=("disk_mb", speed_key, error_key), id_key="id")
    return {k: pf[k] for k in ("minimize_keys", "point_count", "frontier_count", "frontier_ids", "dominated_ids", "hypervolume_normalized")}


def add_noise_at_snr_db(wav: Any, snr_db: float | int | str | None, seed: int = DEFAULT_SEED, *, noise_type: str = "pink") -> Any:
    if noise_type not in ("pink", "white"):
        raise ValueError(f"Unsupported noise_type {noise_type!r}; expected 'pink' or 'white'")
    is_clean = snr_db is None or (isinstance(snr_db, str) and snr_db.strip().lower() == "clean")
    target = 0.0 if is_clean else float(snr_db)  # type: ignore[arg-type]
    if not is_clean and not math.isfinite(target):
        raise ValueError(f"snr_db must be finite or 'clean', got {snr_db!r}")
    return _core_add_noise(wav, "clean" if is_clean else noise_type, snr_db=target, seed=seed)


def measure_snr_db(clean_wav: Any, noisy_wav: Any) -> float: return _core_measure_snr(clean_wav, noisy_wav)
def get_current_rss_mb() -> float: return get_process_rss_mb()[0]
def measure_local_onnx_mb(path: Path, fallback_mb: float) -> float: return round(path.stat().st_size / 1e6, 2) if path.is_file() else round(float(fallback_mb), 2)


def measure_hf_cache_disk_mb(hf_id: str, fallback_mb: float) -> float:
    try:
        from huggingface_hub import snapshot_download
        snap_dir = Path(snapshot_download(hf_id, local_files_only=True))
        for pat in ("*.safetensors", "*.bin"):
            if (tot := sum(p.stat().st_size for p in snap_dir.glob(pat) if p.is_file())) > 0:
                return round(tot / 1e6, 2)
    except Exception:
        pass
    return round(float(fallback_mb), 2)


def measure_torch_param_millions(model: Any, fallback_m: float | None) -> float | None:
    try:
        if (tot := sum(int(p.numel()) for p in model.parameters())) > 0:
            return round(tot / 1e6, 2)
    except Exception:
        pass
    return round(float(fallback_m), 2) if fallback_m is not None else None


def resolve_models_dir(raw_models_dir: Path) -> Path:
    if raw_models_dir.is_dir():
        return raw_models_dir.resolve()
    return cand.resolve() if (cand := REPO_ROOT / raw_models_dir).is_dir() else raw_models_dir


def _read_meta_json(path: Path) -> dict[str, Any]:
    if not path.is_file(): return {}
    try: return parsed if isinstance(parsed := json.loads(path.read_text(encoding="utf-8")), dict) else {}
    except Exception: return {}


def _meta_disk_mb(models_dir: Path, files: tuple[str, str], raw: Mapping[str, Any], default_mb: float) -> float:
    p0, p1 = models_dir / files[0], models_dir / files[1]
    return round((p0.stat().st_size + p1.stat().st_size) / 1e6, 2) if (p0.is_file() and p1.is_file()) else (round(float(raw["total_mb"]), 2) if raw.get("total_mb") is not None else default_mb)


def load_shipped_read_meta(models_dir: Path) -> dict[str, Any]:
    meta_p = models_dir / "shobdo-read-meta.json"; raw = _read_meta_json(meta_p)
    rv = str(raw.get("version") or "2.2").strip(); rev = rv if rv.lower().startswith("v") else f"v{rv}"
    df, rf = str(raw.get("det_file") or "shobdo-read-det-int8.onnx"), str(raw.get("rec_file") or "shobdo-read-rec-int8.onnx")
    return {"meta_path": str(meta_p) if meta_p.is_file() else None, "version": rv.lstrip("vV"), "revision": rev, "experiment_id": raw.get("experiment_id"), "preset": raw.get("preset"), "det_file": df, "rec_file": rf, "disk_mb": _meta_disk_mb(models_dir, (df, rf), raw, 6.19), "param_millions": float(raw["param_millions"]) if raw.get("param_millions") is not None else 3.09, "max_w": int(raw.get("max_w") or (640 if rev >= "v2.3" else 512)), "vocab_size": int(raw.get("vocab_size") or 188), "display_label": f"Shobdo Read {rev} INT8 (DBNet-Lite + SVTR-LCNet)"}


def load_shipped_sense_meta(models_dir: Path) -> dict[str, Any]:
    meta_p = models_dir / "shobdo-sense-meta.json"; raw = _read_meta_json(meta_p)
    rv = str(raw.get("version") or "2.0").strip(); rev = rv if rv.lower().startswith("v") else f"v{rv}"
    ef, df = str(raw.get("encoder_file") or "shobdo-sense-encoder-int8.onnx"), str(raw.get("decoder_file") or "shobdo-sense-decoder-int8.onnx")
    return {"meta_path": str(meta_p) if meta_p.is_file() else None, "version": rv.lstrip("vV"), "revision": rev, "encoder_file": ef, "decoder_file": df, "disk_mb": _meta_disk_mb(models_dir, (ef, df), raw, 48.13), "param_millions": 45.26, "cpu_1t_tokens_per_sec_meta": raw.get("cpu_1t_tokens_per_sec"), "display_label": f"Shobdo Sense {rev} INT8 (4-Loop Hybrid Encoder + 8-Layer Decoder)"}


def resolve_ear_kn3_lm_path(models_dir: Path, explicit_path: Path | None = None) -> Path | None:
    if explicit_path is not None:
        cand = Path(explicit_path).expanduser()
        cand = cand / DEFAULT_EAR_KN3_LM_FILENAME if cand.is_dir() else cand
        if cand.is_file(): return cand.resolve()
        raise FileNotFoundError(f"Explicit Ear KN3 LM artifact not found: {cand}")
    dc = models_dir / DEFAULT_EAR_KN3_LM_FILENAME
    return dc.resolve() if dc.is_file() else None


def rescore_ear_nbest_hypotheses(nbest_pairs_list: Sequence[Sequence[tuple[str, float] | Mapping[str, Any]]], kn3_lm: Any, *, lm_weight: float = DEFAULT_EAR_KN3_LM_WEIGHT, word_bonus: float = DEFAULT_EAR_KN3_WORD_BONUS, char_backoff_weight: float = DEFAULT_EAR_KN3_CHAR_BACKOFF_WEIGHT) -> tuple[list[str], float]:
    from shobdo.kn_lm import rescore_ctc_nbest_with_kn_lm
    t0 = time.perf_counter()
    hyps = [rescore_ctc_nbest_with_kn_lm(p, kn3_lm, lm_weight=float(lm_weight), word_bonus=float(word_bonus), char_backoff_weight=float(char_backoff_weight))[0]["text"] if p else "" for p in nbest_pairs_list]
    return hyps, (time.perf_counter() - t0) * 1000.0


def _strip_sense_dialect_output(text: str) -> tuple[str | None, str]:
    s, preg = str(text or "").strip(), None
    if (m := _DIALECT_TAG_RE.match(s)): preg, s = m.group(1).strip(), s[m.end():].strip()
    if " | " in s: s = s.split(" | ", 1)[0].strip()
    return preg, normalize_bn_nfc(s)


def parse_tasks_arg(raw_tasks: str) -> list[str]:
    out = []
    for tok in raw_tasks.split(","):
        if not (t := tok.strip().lower()): continue
        if t not in VALID_TASKS: raise ValueError(f"Unknown task {t!r}; valid tasks are {', '.join(VALID_TASKS)}")
        if t not in out: out.append(t)
    if not out: raise ValueError("No valid tasks specified via --tasks")
    return out


def _ensure_live_packages(tasks: Sequence[str]) -> None:
    req = {"numpy", "onnxruntime", "huggingface_hub", "soundfile", "scipy"}
    if any(t in tasks for t in ("asr", "snr", "tts", "ocr", "sense")): req.add("torch")
    if any(t in tasks for t in ("asr", "snr", "tts", "sense")): req.add("transformers")
    if any(t in tasks for t in ("asr", "snr", "ocr", "tts")): req.add("pyarrow")
    if "ocr" in tasks: req.update(("PIL", "easyocr"))
    ensure_pkgs(sorted(req), tag="sota-bench")


def _decode_audio_16k(aud_bytes: bytes, max_sec: float = 16.0): return _core_decode_audio(aud_bytes, max_seconds=max_sec)
def _fast_log_mel_16k(pcm16_np): return _core_fast_log_mel(pcm16_np)
def _stream_ear_log_probs_1t(ear_engine: Any, pcm16_np) -> tuple[list[list[float]], float, float, int]: return _core_stream_ear(ear_engine, pcm16_np)


def _resample_to_16k_norm(wav: Any, sr: int):
    import numpy as np
    from scipy.signal import resample_poly
    arr = np.asarray(wav, dtype=np.float64).reshape(-1)
    if int(sr) != 16000 and arr.size > 0:
        g = math.gcd(int(sr), 16000); arr = resample_poly(arr, 16000 // g, int(sr) // g)
    return (0.95 * arr / pk if (pk := float(np.abs(arr).max()) if arr.size else 0.0) > 1e-4 else arr).astype(np.float32)


def _load_asr_splits(work_dir: Path, n_per_split: int) -> dict[str, list[dict[str, Any]]]:
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow as pa, pyarrow.parquet as pq
    from shobdo_voice.ingest import is_allowed_subak_row
    splits: dict[str, list[dict[str, Any]]] = {k: [] for k in ASR_SPLITS}
    api = HfApi()
    def _pull(repo: str, rels: Sequence[str], local_sub: str, cols: tuple[str, ...], split_key: str, *, revision: str | None = None, check_subak: bool = False, every_20th: bool = False, max_sec: float = 14.0) -> None:
        idx_ind = 0
        for rel in rels:
            if len(splits[split_key]) >= n_per_split: break
            tbl = pq.read_table(hf_hub_download(repo, rel, repo_type="dataset", revision=revision, local_dir=str(work_dir / local_sub)))
            if (tcol := next((c for c in cols if c in set(tbl.column_names)), None)):
                for idx, row in enumerate(tbl.to_pylist()):
                    if len(splits[split_key]) >= n_per_split: break
                    if check_subak and not is_allowed_subak_row({"path": row.get("file_path", ""), "id": str(idx)}): continue
                    txt, aud = normalize_bn_nfc(str(row.get(tcol) or "")), row.get("audio")
                    if len(txt) < 4: continue
                    if every_20th:
                        is_te, idx_ind = (idx_ind % 20 == 0), idx_ind + 1
                        if not is_te: continue
                    if isinstance(aud, dict) and aud.get("bytes"):
                        pcm, dur = _decode_audio_16k(aud["bytes"], max_sec=max_sec)
                        if pcm is not None: splits[split_key].append({"pcm": pcm, "dur": dur, "ref": txt})
            del tbl; pa.default_memory_pool().release_unused(); gc.collect()
    sub_all = sorted(f for f in api.list_repo_files("SUST-CSE-Speech/SUBAK.KO", repo_type="dataset") if "test" in f.lower() and f.endswith(".parquet"))
    _pull("SUST-CSE-Speech/SUBAK.KO", ([f for f in sub_all if f.startswith("data/") and "/test-" in f] or sub_all)[:2], "hf_subak", ("transcription", "sentence", "text", "transcript"), "subakko_bd_test", check_subak=True)
    _pull("SPRINGLab/IndicTTS_Bengali", sorted(f for f in api.list_repo_files("SPRINGLab/IndicTTS_Bengali", repo_type="dataset") if f.endswith(".parquet")), "hf_ind", ("text", "sentence", "transcript"), "indictts_in_test", every_20th=True)
    fl_rev = "refs/convert/parquet"
    fl_files = sorted(f for f in api.list_repo_files("google/fleurs", repo_type="dataset", revision=fl_rev) if "bn_in" in f and "test" in f and f.endswith(".parquet"))
    if not fl_files:
        fl_rev, fl_files = None, sorted(f for f in api.list_repo_files("google/fleurs", repo_type="dataset") if "bn_in" in f and "test" in f and f.endswith(".parquet"))
    if fl_files:
        _pull("google/fleurs", fl_files[:1], "hf_fleurs", ("transcription", "raw_transcription", "text"), "fleurs_bn_test", revision=fl_rev, max_sec=16.0)
    return splits


class _HFASRRunner:
    def __init__(self, hf_id: str, *, force_bn_whisper: bool = True, default_disk_mb: float = 0.0, default_param_m: float = 0.0):
        import torch
        from transformers import AutoConfig, AutoModelForCTC, AutoProcessor, WhisperForConditionalGeneration, WhisperProcessor
        self.hf_id, self.force_bn_whisper, self.model_type = hf_id, bool(force_bn_whisper), str(getattr(AutoConfig.from_pretrained(hf_id), "model_type", "")).lower()
        if self.model_type == "whisper":
            self.processor, self.model = WhisperProcessor.from_pretrained(hf_id), WhisperForConditionalGeneration.from_pretrained(hf_id).eval()
            if self.force_bn_whisper and getattr(self.model, "generation_config", None) is not None: self.model.generation_config.forced_decoder_ids = None
        else:
            self.processor, self.model = AutoProcessor.from_pretrained(hf_id), AutoModelForCTC.from_pretrained(hf_id).eval()
        self.disk_mb, self.param_millions, self.has_cuda, self.peak_rss_mb = measure_hf_cache_disk_mb(hf_id, default_disk_mb), measure_torch_param_millions(self.model, default_param_m), bool(torch.cuda.is_available()), get_current_rss_mb()

    def _infer_batch(self, wavs: Sequence[Any], dev: Any, dtype: Any) -> list[str]:
        import torch
        if self.model_type == "whisper":
            feats = self.processor(list(wavs), sampling_rate=16000, return_tensors="pt").input_features.to(device=dev, dtype=dtype)
            kw = {"max_new_tokens": 440, **({"language": "bn", "task": "transcribe"} if self.force_bn_whisper else {})}
            with torch.inference_mode():
                try: ids = self.model.generate(feats, **kw)
                except (TypeError, ValueError):
                    fkw = {"max_new_tokens": 440, **({"forced_decoder_ids": self.processor.get_decoder_prompt_ids(language="bn", task="transcribe")} if self.force_bn_whisper and hasattr(self.processor, "get_decoder_prompt_ids") else {})}
                    ids = self.model.generate(feats, **fkw)
            return [str(s).strip() for s in self.processor.batch_decode(ids, skip_special_tokens=True)]
        iv = self.processor(list(wavs), sampling_rate=16000, return_tensors="pt", padding=True).input_values.to(device=dev, dtype=dtype)
        with torch.inference_mode(): pred_ids = torch.argmax(self.model(iv).logits, dim=-1)
        return [str(s).strip() for s in self.processor.batch_decode(pred_ids)]

    def transcribe_all(self, wavs_16k: Sequence[Any], *, batch_size: int = 8) -> tuple[list[str], str]:
        import torch
        dev, dtype = (torch.device("cuda"), torch.float16) if self.has_cuda else (torch.device("cpu"), torch.float32)
        self.model.to(device=dev, dtype=dtype); bs = max(1, batch_size)
        return [s for i in range(0, len(wavs_16k), bs) for s in self._infer_batch(wavs_16k[i : i + bs], dev, dtype)], ("cuda" if self.has_cuda else "cpu")

    def benchmark_cpu_1t(self, wavs_16k: Sequence[Any], durs_s: Sequence[float], *, max_n: int = DEFAULT_CPU_TIMING_N, cap_s: float = DEFAULT_CPU_TIMING_CAP_S) -> dict[str, Any]:
        import torch
        if not wavs_16k:
            return {"cpu_1t_rtf": 0.0, "cpu_1t_ms_per_utt": 0.0, "cpu_1t_timing_n": 0, "peak_rss_mb": self.peak_rss_mb}
        prev_t = torch.get_num_threads()
        try:
            torch.set_num_threads(1); self.model.to(device=torch.device("cpu"), dtype=torch.float32); self.peak_rss_mb = max(self.peak_rss_mb, get_current_rss_mb())
            self._infer_batch([wavs_16k[0]], torch.device("cpu"), torch.float32); wall_s = audio_s = 0.0; timed_n = 0
            for idx in range(min(len(wavs_16k), max(1, int(max_n)))):
                t0 = time.perf_counter(); self._infer_batch([wavs_16k[idx]], torch.device("cpu"), torch.float32)
                wall_s += time.perf_counter() - t0; audio_s += float(durs_s[idx]); timed_n += 1; self.peak_rss_mb = max(self.peak_rss_mb, get_current_rss_mb())
                if timed_n >= 3 and wall_s >= float(cap_s): break
        finally:
            torch.set_num_threads(prev_t)
        return {"cpu_1t_rtf": round(wall_s / max(audio_s, 1e-6), 4), "cpu_1t_ms_per_utt": round((wall_s * 1000.0) / max(timed_n, 1), 2), "cpu_1t_timing_n": timed_n, "cpu_1t_timing_audio_s": round(audio_s, 2), "peak_rss_mb": round(self.peak_rss_mb, 2)}

    def close(self) -> None:
        import torch
        del self.model, self.processor; gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()


def run_task_1_asr_pareto(models_dir: Path, splits: Mapping[str, list[dict[str, Any]]], *, cpu_timing_n: int = DEFAULT_CPU_TIMING_N, cpu_timing_cap_s: float = DEFAULT_CPU_TIMING_CAP_S, bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES, seed: int = DEFAULT_SEED, ear_lm_path: Path | None = None, ear_lm_weight: float = DEFAULT_EAR_KN3_LM_WEIGHT, ear_word_bonus: float = DEFAULT_EAR_KN3_WORD_BONUS, ear_char_backoff_weight: float = DEFAULT_EAR_KN3_CHAR_BACKOFF_WEIGHT) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    from shobdo import EarONNX
    from shobdo.ear import load_ear_lm
    from shobdo_ear.frontend import ctc_greedy_decode
    from shobdo_ear.lm_rescore import ctc_prefix_beam_with_lm
    ear_path = models_dir / "shobdo-ear-fc22-int8.onnx"
    if not ear_path.is_file(): raise FileNotFoundError(f"Missing Shobdo Ear ONNX artifact: {ear_path}")
    ear_disk_mb, kn3_path, kn3_lm, kn3_disk_mb, kn3_gz, kn3_sv, kn3_skip = measure_local_onnx_mb(ear_path, 23.31), resolve_ear_kn3_lm_path(models_dir, ear_lm_path), None, 0.0, 0, 2, None
    if kn3_path is not None:
        try:
            kn3_lm, kn3_gz = load_ear_lm(kn3_path), int(kn3_path.stat().st_size); kn3_disk_mb, kn3_sv = round(kn3_gz / 1e6, 2), int((getattr(kn3_lm, "meta", None) or {}).get("schema_version", 2))
        except Exception as exc: kn3_skip = f"Failed to load {kn3_path.name}: {exc}"
    else: kn3_skip = f"{DEFAULT_EAR_KN3_LM_FILENAME} not found in {models_dir}"
    split_reports, anchor_cache, kn3_sum, ear = {}, {}, {}, EarONNX(ear_path, threads=1)
    blank_id, ear_rss = int(getattr(ear, "blank_id", 0)), get_current_rss_mb()
    for sp_idx, (sp_name, items) in enumerate(splits.items()):
        if not items: continue
        refs, tot_s, beam_hyps, nbest_all, greedy_hyps, fe_enc_ms, enc_ms, beam_ms, greedy_ms, n_chunks = [it["ref"] for it in items], sum(float(it["dur"]) for it in items), [], [], [], 0.0, 0.0, 0.0, 0.0, 0
        for it in items:
            alp, fms, ems, nch = _stream_ear_log_probs_1t(ear, it["pcm"]); fe_enc_ms, enc_ms, n_chunks = fe_enc_ms + fms, enc_ms + ems, n_chunks + nch
            t0 = time.perf_counter(); nb = ctc_prefix_beam_with_lm(alp, ear.pieces, blank_id=blank_id, beam_size=8, lm=None, lm_weight=0.0, word_bonus=0.0, return_nbest=True) if alp else []; beam_ms += (time.perf_counter() - t0) * 1000.0
            beam_hyps.append(str(nb[0]["text"]) if nb else ""); nbest_all.append([(str(h["text"]), float(h["acoustic_score"])) for h in nb])
            t0 = time.perf_counter(); greedy_hyps.append(ctc_greedy_decode([max(range(len(r)), key=lambda i: r[i]) for r in alp], ear.pieces, blank_id=blank_id) if alp else ""); greedy_ms += (time.perf_counter() - t0) * 1000.0; ear_rss = max(ear_rss, get_current_rss_mb())
        n, ch_ms, b_ws, g_ws = len(items), round(enc_ms / max(n_chunks, 1), 2), (fe_enc_ms + beam_ms) / 1000.0, (fe_enc_ms + greedy_ms) / 1000.0
        bsc, gsc = score_text_predictions(refs, beam_hyps, mode="asr"), score_text_predictions(refs, greedy_hyps, mode="asr")
        brtf, grtf = round(b_ws / max(tot_s, 1e-6), 4), round(g_ws / max(tot_s, 1e-6), 4)
        base_ear = {"source_id": ear_path.name, "status": "ok", "n": n, "encoder_only_cpu_1t_rtf": round((enc_ms / 1000.0) / max(tot_s, 1e-6), 4), "cpu_1t_timing_n": n, "streaming_chunk_ms": ch_ms, "disk_mb": ear_disk_mb, "peak_rss_mb": round(ear_rss, 2), "param_millions": 20.56, "license": "Apache-2.0", "is_streaming": True, "accuracy_device": "cpu"}
        beam_rec = {**base_ear, "model_id": "shobdo_ear_v14_beam8", "cer_pct": bsc["cer_pct"], "wer_pct": bsc["wer_pct"], "exact_pct": bsc["exact_pct"], "cpu_1t_rtf": brtf, "cpu_1t_ms_per_utt": round((b_ws * 1000.0) / n, 2), **compute_pareto_efficiency(shobdo_disk_mb=ear_disk_mb, shobdo_speed_metric=brtf, shobdo_err_pct=bsc["cer_pct"], baseline_disk_mb=ear_disk_mb, baseline_speed_metric=brtf, baseline_err_pct=bsc["cer_pct"], is_anchor=True), "paired_vs_shobdo_beam8": None, "examples": [{"ref": r, "hyp": h} for r, h in zip(refs[:3], beam_hyps[:3])]}
        greedy_rec = {**base_ear, "model_id": "shobdo_ear_v14_greedy", "cer_pct": gsc["cer_pct"], "wer_pct": gsc["wer_pct"], "exact_pct": gsc["exact_pct"], "cpu_1t_rtf": grtf, "cpu_1t_ms_per_utt": round((g_ws * 1000.0) / n, 2), **compute_pareto_efficiency(shobdo_disk_mb=ear_disk_mb, shobdo_speed_metric=brtf, shobdo_err_pct=bsc["cer_pct"], baseline_disk_mb=ear_disk_mb, baseline_speed_metric=grtf, baseline_err_pct=gsc["cer_pct"]), "paired_vs_shobdo_beam8": compute_paired_comparison(bsc, gsc, metrics=("cer", "wer"), n_resamples=bootstrap_resamples, seed=seed), "examples": [{"ref": r, "hyp": h} for r, h in zip(refs[:3], greedy_hyps[:3])]}
        if kn3_lm is not None and kn3_path is not None:
            khyps, krm = rescore_ear_nbest_hypotheses(nbest_all, kn3_lm, lm_weight=ear_lm_weight, word_bonus=ear_word_bonus, char_backoff_weight=ear_char_backoff_weight)
            ksc, kws = score_text_predictions(refs, khyps, mode="asr"), (fe_enc_ms + beam_ms + krm) / 1000.0
            krtf, kdisk, kdcer, kdwer = round(kws / max(tot_s, 1e-6), 4), round(ear_disk_mb + kn3_disk_mb, 2), round(ksc["cer_pct"] - bsc["cer_pct"], 2), round(ksc["wer_pct"] - bsc["wer_pct"], 2)
            kpaired = compute_paired_comparison(ksc, bsc, metrics=("cer", "wer"), n_resamples=bootstrap_resamples, seed=seed + 503 + sp_idx * 47)
            kn3_rec = {**base_ear, "model_id": "shobdo_ear_v14_beam8_kn3_lm", "display_name": "Shobdo Ear v1.4 INT8 (Beam-8 + KN3 LM, 320ms Streaming)", "source_id": f"{ear_path.name} + {kn3_path.name}", "lm_artifact": kn3_path.name, "lm_schema_version": kn3_sv, "lm_gzip_bytes": kn3_gz, "lm_disk_mb": kn3_disk_mb, "lm_weight": float(ear_lm_weight), "word_bonus": float(ear_word_bonus), "char_backoff_weight": float(ear_char_backoff_weight), "cer_pct": ksc["cer_pct"], "wer_pct": ksc["wer_pct"], "exact_pct": ksc["exact_pct"], "delta_cer_vs_beam8_pp": kdcer, "delta_wer_vs_beam8_pp": kdwer, "cpu_1t_rtf": krtf, "rescore_ms_per_utt": round(krm / n, 4), "cpu_1t_ms_per_utt": round((kws * 1000.0) / n, 2), "disk_mb": kdisk, "peak_rss_mb": round(max(ear_rss, get_current_rss_mb()), 2), **compute_pareto_efficiency(shobdo_disk_mb=ear_disk_mb, shobdo_speed_metric=brtf, shobdo_err_pct=bsc["cer_pct"], baseline_disk_mb=kdisk, baseline_speed_metric=krtf, baseline_err_pct=ksc["cer_pct"]), "paired_vs_shobdo_beam8": kpaired, "examples": [{"ref": r, "beam8": b, "kn3_lm": h} for r, b, h in zip(refs[:3], beam_hyps[:3], khyps[:3])]}
            kn3_sum[sp_name] = {"beam8_cer_pct": bsc["cer_pct"], "beam8_wer_pct": bsc["wer_pct"], "kn3_cer_pct": ksc["cer_pct"], "kn3_wer_pct": ksc["wer_pct"], "delta_cer_pp": kdcer, "delta_wer_pp": kdwer, "rescore_ms_per_utt": kn3_rec["rescore_ms_per_utt"], "p_value_cer": kpaired["cer"]["p_value"], "p_value_wer": kpaired["wer"]["p_value"]}
        else:
            kn3_rec = {"model_id": "shobdo_ear_v14_beam8_kn3_lm", "lm_artifact": DEFAULT_EAR_KN3_LM_FILENAME, "status": "skipped", "skip_reason": kn3_skip or "KN3 LM artifact unavailable", "license": "Apache-2.0", "is_streaming": True}
        anchor_cache[sp_name] = {"score": bsc, "disk_mb": ear_disk_mb, "cpu_1t_rtf": brtf, "cer_pct": bsc["cer_pct"], "refs": refs}
        split_reports[sp_name] = {"n": n, "total_audio_s": round(tot_s, 2), "anchor_model": "shobdo_ear_v14_beam8", "models": {"shobdo_ear_v14_beam8": beam_rec, "shobdo_ear_v14_greedy": greedy_rec}, "ear_kn3_lm": kn3_rec}
    del ear; gc.collect()
    for spec in ASR_MODELS_CATALOG:
        if not (hf_id := spec.get("hf_id")): continue
        mk = str(spec["key"])
        try:
            runner = _HFASRRunner(hf_id, force_bn_whisper=bool(spec.get("force_bn_whisper", True)), default_disk_mb=float(spec["default_disk_mb"]), default_param_m=float(spec["default_param_millions"]))
        except Exception as exc:
            for sp_name in split_reports: split_reports[sp_name]["models"][mk] = {"model_id": mk, "source_id": hf_id, "status": "error", "error": str(exc), "license": spec["license"], "is_streaming": False}
            continue
        try:
            for sp_idx, (sp_name, items) in enumerate(splits.items()):
                if not items or sp_name not in split_reports: continue
                wavs, durs, anc = [it["pcm"] for it in items], [float(it["dur"]) for it in items], anchor_cache[sp_name]
                hyps, dev = runner.transcribe_all(wavs, batch_size=8 if runner.has_cuda else 1)
                sc, tm = score_text_predictions(anc["refs"], hyps, mode="asr"), runner.benchmark_cpu_1t(wavs, durs, max_n=min(cpu_timing_n, 5) if spec.get("is_teacher_ceiling") else cpu_timing_n, cap_s=cpu_timing_cap_s)
                split_reports[sp_name]["models"][mk] = {"model_id": mk, "source_id": hf_id, "status": "ok", "n": len(items), "cer_pct": sc["cer_pct"], "wer_pct": sc["wer_pct"], "exact_pct": sc["exact_pct"], **tm, "streaming_chunk_ms": None, "disk_mb": runner.disk_mb, "param_millions": runner.param_millions, "license": spec["license"], "is_streaming": False, "accuracy_device": dev, **compute_pareto_efficiency(shobdo_disk_mb=anc["disk_mb"], shobdo_speed_metric=anc["cpu_1t_rtf"], shobdo_err_pct=anc["cer_pct"], baseline_disk_mb=runner.disk_mb, baseline_speed_metric=tm["cpu_1t_rtf"], baseline_err_pct=sc["cer_pct"]), "paired_vs_shobdo_beam8": compute_paired_comparison(anc["score"], sc, metrics=("cer", "wer"), n_resamples=bootstrap_resamples, seed=seed + sp_idx * 1009), "examples": [{"ref": r, "hyp": h} for r, h in zip(anc["refs"][:3], hyps[:3])]}
        finally: runner.close()
    for rep in split_reports.values():
        rep["pareto_frontier"] = compute_split_pareto_frontier(rep["models"], speed_key="cpu_1t_rtf", error_key="cer_pct")
        kn3_r = rep.get("ear_kn3_lm")
        rep["pareto_frontier_with_kn3_lm"] = compute_split_pareto_frontier({**rep["models"], "shobdo_ear_v14_beam8_kn3_lm": kn3_r} if isinstance(kn3_r, Mapping) and kn3_r.get("status") in ("ok", "dry_run_synthetic") else rep["models"], speed_key="cpu_1t_rtf", error_key="cer_pct")
    return {"task_name": "asr_head_to_head_pareto", "anchor_model": "shobdo_ear_v14_beam8", "ear_kn3_lm": {"lm_artifact": kn3_path.name if kn3_path else DEFAULT_EAR_KN3_LM_FILENAME, "loaded": bool(kn3_lm is not None), "lm_schema_version": kn3_sv if kn3_lm else None, "lm_disk_mb": kn3_disk_mb if kn3_lm else None, "lm_gzip_bytes": kn3_gz if kn3_lm else None, "lm_weight": float(ear_lm_weight), "word_bonus": float(ear_word_bonus), "char_backoff_weight": float(ear_char_backoff_weight), "skip_reason": kn3_skip, "per_split": kn3_sum}, "splits": split_reports}, anchor_cache


def run_task_2_snr_sweep(models_dir: Path, subak_items: Sequence[dict[str, Any]], *, n_snr: int = DEFAULT_N_SNR, noise_type: str = "pink", bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    import numpy as np
    from shobdo import EarONNX
    from shobdo_ear.frontend import ctc_prefix_beam_decode
    chosen = list(subak_items)[: max(1, int(n_snr))]
    if not chosen:
        return {"task_name": "noise_robustness_snr_sweep", "split": "subakko_bd_test", "n": 0, "noise_type": noise_type, "snr_levels": [str(x) if x == "clean" else int(x) for x in SNR_LEVELS], "achieved_mean_snr_db": {}, "models": {}}
    refs, noisy_by_snr, achieved_snr = [it["ref"] for it in chosen], {}, {}
    for li, lvl in enumerate(SNR_LEVELS):
        lk, wavs_l, msnrs = ("clean" if lvl == "clean" else f"{int(lvl)}db"), [], []
        for ui, it in enumerate(chosen):
            cl = it["pcm"]
            if lvl == "clean": wavs_l.append(cl)
            else:
                ns = add_noise_at_snr_db(cl, float(lvl), seed=int(seed) + ui * 31 + li * 997, noise_type=noise_type); msnrs.append(measure_snr_db(cl, ns))
                wavs_l.append((0.99 * ns / pk).astype(np.float32) if (pk := float(np.abs(ns).max()) if ns.size else 0.0) > 0.99 else ns)
        noisy_by_snr[lk], achieved_snr[lk] = wavs_l, (round(statistics.mean(msnrs), 3) if msnrs else None)
    per_m: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in SNR_MODELS}
    ear = EarONNX(models_dir / "shobdo-ear-fc22-int8.onnx", threads=1); bid = int(getattr(ear, "blank_id", 0))
    for lk, wavs in noisy_by_snr.items():
        per_m["shobdo_ear_v14_beam8"][lk] = score_text_predictions(refs, [ctc_prefix_beam_decode(alp, ear.pieces, beam_size=8, blank_id=bid) if (alp := _stream_ear_log_probs_1t(ear, w)[0]) else "" for w in wavs], mode="asr")
    del ear; gc.collect()
    specs = {s["key"]: s for s in ASR_MODELS_CATALOG if s["key"] in ("whisper_tiny", "whisper_base")}
    for mk in ("whisper_tiny", "whisper_base"):
        sp = specs[mk]
        try:
            r = _HFASRRunner(str(sp["hf_id"]), force_bn_whisper=True, default_disk_mb=float(sp["default_disk_mb"]), default_param_m=float(sp["default_param_millions"]))
            try:
                for lk, wavs in noisy_by_snr.items(): per_m[mk][lk] = score_text_predictions(refs, r.transcribe_all(wavs, batch_size=8 if r.has_cuda else 1)[0], mode="asr")
            finally: r.close()
        except Exception as exc:
            for lk in noisy_by_snr: per_m[mk][lk] = {"error": str(exc)}
    curves = {}
    for mk in SNR_MODELS:
        mc = per_m[mk].get("clean") or {}; cc, cw, lout = mc.get("cer_pct"), mc.get("wer_pct"), {}
        for li, lvl in enumerate(SNR_LEVELS):
            lk = "clean" if lvl == "clean" else f"{int(lvl)}db"; sc = per_m[mk].get(lk) or {}
            lout[lk] = {"status": "error", "error": sc["error"]} if "error" in sc else {"status": "ok", "snr_db": None if lvl == "clean" else int(lvl), "achieved_mean_snr_db": achieved_snr[lk], "n": int(sc["n"]), "cer_pct": sc["cer_pct"], "wer_pct": sc["wer_pct"], "exact_pct": sc["exact_pct"], "cer_degradation_pp": round(sc["cer_pct"] - float(cc), 2) if cc is not None else 0.0, "wer_degradation_pp": round(sc["wer_pct"] - float(cw), 2) if cw is not None else 0.0, "paired_vs_shobdo_beam8": None if mk == "shobdo_ear_v14_beam8" else compute_paired_comparison(per_m["shobdo_ear_v14_beam8"][lk], sc, metrics=("cer", "wer"), n_resamples=bootstrap_resamples, seed=seed + li * 73)}
        curves[mk] = {"levels": lout, "cer_degradation_clean_to_0db_pp": (lout.get("0db") or {}).get("cer_degradation_pp"), "wer_degradation_clean_to_0db_pp": (lout.get("0db") or {}).get("wer_degradation_pp")}
    return {"task_name": "noise_robustness_snr_sweep", "split": "subakko_bd_test", "n": len(chosen), "noise_type": noise_type, "snr_levels": [str(x) if x == "clean" else int(x) for x in SNR_LEVELS], "achieved_mean_snr_db": achieved_snr, "models": curves}


def _load_ocr_splits(work_dir: Path, n_per_split: int, seed: int) -> dict[str, list[tuple[Any, str]]]:
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from PIL import Image
    import pyarrow as pa, pyarrow.parquet as pq
    from scripts.autoresearch_read_v2 import _extract_aligned_page_lines
    from scripts.autoresearch_read_v21 import build_wild_camera_printed_split
    from shobdo_read.synth import assert_raqm_available, fetch_ofl_bengali_fonts, render_bangla_line_pil
    from shobdo_read.vocab import normalize_ocr_nfc
    splits: dict[str, list[tuple[Any, str]]] = {k: [] for k in OCR_SPLITS}
    try:
        assert_raqm_available()
        if (fonts := fetch_ofl_bengali_fonts(work_dir / "ofl_fonts")):
            tlit_dir, vash_dir = Path(snapshot_download("aplycaebous/BanglaTLit", repo_type="dataset", local_dir=str(work_dir / "tlit"))), Path(snapshot_download("zmsali/bangla-dialect-normalization", repo_type="dataset", local_dir=str(work_dir / "vash")))
            with (tlit_dir / "BanglaTLiT_test.csv").open(encoding="utf-8", errors="replace") as fh:
                te_texts = [t for r in csv.DictReader(fh) if 6 <= len(t := normalize_ocr_nfc(r.get("text_bengali", ""))) <= 68]
            te_texts.extend(t for ln in (vash_dir / "test.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip() and 6 <= len(t := normalize_ocr_nfc(json.loads(ln).get("standard_bangla", ""))) <= 68)
            te_texts = list(dict.fromkeys(te_texts)); off, erng = (400 if len(te_texts) >= 400 + n_per_split else 0), random.Random(int(seed))
            splits["printed_multifont"] = [render_bangla_line_pil(te_texts[off + i], fonts[i % len(fonts)], erng, target_h=48, max_w=480, augment=True) for i in range(min(n_per_split, max(0, len(te_texts) - off)))]
            splits["wild_camera_printed"] = build_wild_camera_printed_split(splits["printed_multifont"], n=n_per_split, seed=int(seed) + 17)
    except Exception as exc:
        print(f"[sota-bench][OCR] Printed/wild warning: {exc}", flush=True)
    try:
        api, seen, scanned = HfApi(), set(), 0
        for rel in sorted(f for f in api.list_repo_files("Reza2kn/bangla-ocr-double-benchmark", repo_type="dataset") if f.startswith("data/") and "bn_htrd-" in f and f.endswith(".parquet"))[:24]:
            if len(splits["bn_htrd_handwritten"]) >= n_per_split: break
            tbl = pq.read_table(hf_hub_download("Reza2kn/bangla-ocr-double-benchmark", rel, repo_type="dataset", local_dir=str(work_dir / "hf_double_ocr")), columns=["image", "label", "source_id", "transform"])
            for ic, lbl, sid, tf in zip(tbl.column("image").to_pylist(), tbl.column("label").to_pylist(), tbl.column("source_id").to_pylist(), tbl.column("transform").to_pylist()):
                if len(splits["bn_htrd_handwritten"]) >= n_per_split: break
                scanned += 1
                if not (rb := ic.get("bytes") if isinstance(ic, dict) else (ic if isinstance(ic, (bytes, bytearray)) else None)): continue
                im = Image.open(io.BytesIO(rb)).convert("RGB")
                if im.width < 32 or im.height < 24 or int(hashlib.sha256(str(sid or str(lbl or "")[:32]).encode()).hexdigest()[:8], 16) % 100 >= 15: continue
                pairs, info = _extract_aligned_page_lines(im, str(lbl or ""), tf, str(sid or f"htrd_{scanned}"))
                if info.get("kept") and pairs:
                    for lim, lt in pairs:
                        if len(splits["bn_htrd_handwritten"]) >= n_per_split: break
                        if lt not in seen: seen.add(lt); splits["bn_htrd_handwritten"].append((lim, lt))
            del tbl; pa.default_memory_pool().release_unused(); gc.collect()
    except Exception as exc:
        print(f"[sota-bench][OCR] BN-HTRd warning: {exc}", flush=True)
    return splits


def _find_tesseract_ben_disk_mb(fallback_mb: float = 14.9) -> float:
    for p in (Path("/usr/share/tesseract-ocr/5/tessdata/ben.traineddata"), Path("/usr/share/tesseract-ocr/4.00/tessdata/ben.traineddata"), Path("/usr/share/tessdata/ben.traineddata"), Path("/usr/local/share/tessdata/ben.traineddata")):
        if p.is_file(): return round(p.stat().st_size / 1e6, 2)
    return round(float(fallback_mb), 2)


def _measure_easyocr_disk_mb(fallback_mb: float = 105.0) -> float:
    md = Path.home() / ".EasyOCR" / "model"
    return round(tot / 1e6, 2) if md.is_dir() and (tot := sum(p.stat().st_size for p in md.glob("*.pth") if p.is_file())) > 0 else round(float(fallback_mb), 2)


def run_task_3_ocr_pareto(models_dir: Path, work_dir: Path, *, n_ocr: int = DEFAULT_N_OCR, cpu_timing_n: int = DEFAULT_CPU_TIMING_N, bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    import numpy as np
    from scripts.autoresearch_read_v21 import ensure_tesseract_ben
    from shobdo import ReadONNX
    from shobdo_read.vocab import ctc_decode_with_conf, normalize_ocr_nfc
    splits, rmeta = _load_ocr_splits(work_dir, n_per_split=n_ocr, seed=seed), load_shipped_read_meta(models_dir)
    rev, dp, rp = str(rmeta["revision"]), models_dir / str(rmeta["det_file"]), models_dir / str(rmeta["rec_file"])
    if not rp.is_file(): raise FileNotFoundError(f"Missing Shobdo Read recognizer ONNX: {rp}")
    rdisk, read_eng, max_w = (round((dp.stat().st_size + rp.stat().st_size) / 1e6, 2) if dp.is_file() else measure_local_onnx_mb(rp, float(rmeta["disk_mb"]))), ReadONNX(models_dir, threads=1), int(rmeta.get("max_w") or 512)
    det_in = np.zeros((1, 3, 512, 512), dtype=np.float32); read_eng.det.run(None, {"image": det_in})
    det_512, rss, split_reports, anc_cache = round(statistics.mean([((t0 := time.perf_counter()), read_eng.det.run(None, {"image": det_in}), (time.perf_counter() - t0) * 1000.0)[-1] for _ in range(3)]), 2), get_current_rss_mb(), {}, {}
    for sp_name, items in splits.items():
        if not items: continue
        refs, hyps, wms = [normalize_ocr_nfc(t) for _, t in items], [], 0.0
        for img, _ in items:
            im = img.convert("RGB"); w = ((max(16, min(max_w, int(round(im.width * (48.0 / max(im.height, 1)))))) + 3) // 4) * 4
            x = np.transpose((np.asarray(im.resize((w, 48)), dtype=np.float32) / 255.0 - 0.5) / 0.5, (2, 0, 1))[None].astype(np.float32)
            t0 = time.perf_counter(); lp = read_eng.rec.run(None, {"line_img": x})[0][0]; wms += (time.perf_counter() - t0) * 1000.0
            hyps.append(ctc_decode_with_conf(list(zip(lp.argmax(axis=-1).tolist(), np.exp(lp.max(axis=-1)).tolist())))[0]); rss = max(rss, get_current_rss_mb())
        n, mpl, sc = len(items), round(wms / len(items), 2), score_text_predictions(refs, hyps, mode="ocr")
        rec = {"model_id": "shobdo_read_v21_int8", "model_revision": rev, "experiment_id": rmeta.get("experiment_id"), "preset": rmeta.get("preset"), "display_name": rmeta["display_label"], "source_id": f"{rmeta['det_file']} + {rmeta['rec_file']}", "det_file": rmeta["det_file"], "rec_file": rmeta["rec_file"], "status": "ok", "n": n, "cer_pct": sc["cer_pct"], "wer_pct": sc["wer_pct"], "exact_pct": sc["exact_pct"], "cpu_1t_ms_per_line": mpl, "det_512_ms": det_512, "page_10lines_ms": round(det_512 + 10.0 * mpl, 2), "cpu_1t_timing_n": n, "disk_mb": rdisk, "peak_rss_mb": round(rss, 2), "param_millions": float(rmeta["param_millions"]), "license": "Apache-2.0", **compute_pareto_efficiency(shobdo_disk_mb=rdisk, shobdo_speed_metric=mpl, shobdo_err_pct=sc["cer_pct"], baseline_disk_mb=rdisk, baseline_speed_metric=mpl, baseline_err_pct=sc["cer_pct"], is_anchor=True), "paired_vs_shobdo_read": None, "examples": [{"ref": r, "hyp": h} for r, h in zip(refs[:3], hyps[:3])]}
        anc_cache[sp_name], split_reports[sp_name] = {"score": sc, "refs": refs, "disk_mb": rdisk, "cpu_1t_ms_per_line": mpl, "cer_pct": sc["cer_pct"]}, {"n": n, "anchor_model": "shobdo_read_v21_int8", "read_revision": rev, "models": {"shobdo_read_v21_int8": rec}}
    del read_eng; gc.collect()
    tdisk = _find_tesseract_ben_disk_mb()
    if ensure_tesseract_ben():
        tenv, tpng = {**os.environ, "OMP_THREAD_LIMIT": "1"}, work_dir / "_sota_tess_line.png"
        for sp_idx, (sp_name, items) in enumerate(splits.items()):
            if not items or sp_name not in split_reports: continue
            refs, hyps, wms, rpk = anc_cache[sp_name]["refs"], [], 0.0, get_current_rss_mb()
            for img, _ in items:
                img.convert("RGB").save(tpng); t0 = time.perf_counter()
                res = subprocess.run(["tesseract", str(tpng), "stdout", "-l", "ben", "--psm", "7"], capture_output=True, text=True, env=tenv, check=False)
                wms += (time.perf_counter() - t0) * 1000.0; hyps.append(normalize_ocr_nfc(res.stdout.strip().replace("\n", " ")))
            tpng.unlink(missing_ok=True); n, mpl, sc, anc = len(items), round(wms / len(items), 2), score_text_predictions(refs, hyps, mode="ocr"), anc_cache[sp_name]
            split_reports[sp_name]["models"]["tesseract_5_ben"] = {"model_id": "tesseract_5_ben", "status": "ok", "n": n, "cer_pct": sc["cer_pct"], "wer_pct": sc["wer_pct"], "exact_pct": sc["exact_pct"], "cpu_1t_ms_per_line": mpl, "page_10lines_ms": round(10.0 * mpl, 2), "cpu_1t_timing_n": n, "disk_mb": tdisk, "peak_rss_mb": round(rpk, 2), "param_millions": None, "license": "Apache-2.0", **compute_pareto_efficiency(shobdo_disk_mb=anc["disk_mb"], shobdo_speed_metric=anc["cpu_1t_ms_per_line"], shobdo_err_pct=anc["cer_pct"], baseline_disk_mb=tdisk, baseline_speed_metric=mpl, baseline_err_pct=sc["cer_pct"]), "paired_vs_shobdo_read": compute_paired_comparison(anc["score"], sc, metrics=("cer", "wer"), n_resamples=bootstrap_resamples, seed=seed + 300 + sp_idx * 41), "examples": [{"ref": r, "hyp": h} for r, h in zip(refs[:3], hyps[:3])]}
    else:
        for rep in split_reports.values(): rep["models"]["tesseract_5_ben"] = {"model_id": "tesseract_5_ben", "status": "skipped", "skip_reason": "tesseract ben unavailable", "license": "Apache-2.0"}
    easy_skip = None
    try:
        import easyocr, torch
        ug = bool(torch.cuda.is_available()); r_acc = easyocr.Reader(["bn"], gpu=ug, verbose=False); r_cpu = r_acc if not ug else easyocr.Reader(["bn"], gpu=False, verbose=False)
        edisk, erss = _measure_easyocr_disk_mb(), get_current_rss_mb()
        try: epm = round(sum(int(p.numel()) for a in ("detector", "recognizer") if hasattr(sub := getattr(r_cpu, a, None), "parameters") for p in sub.parameters()) / 1e6, 2) or 25.0
        except Exception: epm = 25.0
        def _e_read(rdr, arr):
            try: return rdr.recognize(arr, detail=0)
            except Exception: return rdr.readtext(arr, detail=0)
        for sp_idx, (sp_name, items) in enumerate(splits.items()):
            if not items or sp_name not in split_reports: continue
            refs, hyps = anc_cache[sp_name]["refs"], [normalize_ocr_nfc(" ".join(str(x) for x in (_e_read(r_acc, np.asarray(im.convert("RGB"))) or []))) for im, _ in items]
            pt, tn, wms = torch.get_num_threads(), min(len(items), max(1, int(cpu_timing_n))), 0.0
            try:
                torch.set_num_threads(1); _e_read(r_cpu, np.asarray(items[0][0].convert("RGB")))
                for im, _ in items[:tn]:
                    t0 = time.perf_counter(); _e_read(r_cpu, np.asarray(im.convert("RGB"))); wms += (time.perf_counter() - t0) * 1000.0; erss = max(erss, get_current_rss_mb())
            finally: torch.set_num_threads(pt)
            mpl, sc, anc = round(wms / max(tn, 1), 2), score_text_predictions(refs, hyps, mode="ocr"), anc_cache[sp_name]
            split_reports[sp_name]["models"]["easyocr_bn"] = {"model_id": "easyocr_bn", "status": "ok", "n": len(items), "cer_pct": sc["cer_pct"], "wer_pct": sc["wer_pct"], "exact_pct": sc["exact_pct"], "cpu_1t_ms_per_line": mpl, "page_10lines_ms": round(10.0 * mpl, 2), "cpu_1t_timing_n": tn, "disk_mb": edisk, "peak_rss_mb": round(erss, 2), "param_millions": epm, "license": "Apache-2.0", **compute_pareto_efficiency(shobdo_disk_mb=anc["disk_mb"], shobdo_speed_metric=anc["cpu_1t_ms_per_line"], shobdo_err_pct=anc["cer_pct"], baseline_disk_mb=edisk, baseline_speed_metric=mpl, baseline_err_pct=sc["cer_pct"]), "paired_vs_shobdo_read": compute_paired_comparison(anc["score"], sc, metrics=("cer", "wer"), n_resamples=bootstrap_resamples, seed=seed + 500 + sp_idx * 43), "examples": [{"ref": r, "hyp": h} for r, h in zip(refs[:3], hyps[:3])]}
        del r_acc, r_cpu; gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    except Exception as exc: easy_skip = f"easyocr unavailable: {exc}"
    if easy_skip is not None:
        for rep in split_reports.values(): rep["models"].setdefault("easyocr_bn", {"model_id": "easyocr_bn", "status": "skipped", "skip_reason": easy_skip, "license": "Apache-2.0"})
    for rep in split_reports.values(): rep["pareto_frontier"] = compute_split_pareto_frontier(rep["models"], speed_key="cpu_1t_ms_per_line", error_key="cer_pct")
    return {"task_name": "ocr_head_to_head_pareto", "anchor_model": "shobdo_read_v21_int8", "read_revision": rev, "read_experiment_id": rmeta.get("experiment_id"), "read_preset": rmeta.get("preset"), "read_meta_path": rmeta.get("meta_path"), "splits": split_reports}


def _load_tts_test_sentences(work_dir: Path, n_tts: int) -> list[dict[str, str]]:
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow as pa, pyarrow.parquet as pq
    from shobdo_voice.ingest import is_allowed_subak_row, split_of
    from shobdo_voice.text import normalize_bangla
    api, targets, seen = HfApi(), {"in_female": max(2, n_tts // 4), "in_male": max(2, n_tts // 4), "bd_female": max(2, n_tts // 4), "bd_male": max(2, n_tts - 3 * max(2, n_tts // 4))}, set()
    by_v: dict[str, list[dict[str, str]]] = {k: [] for k in targets}
    for rel in sorted(f for f in api.list_repo_files("SPRINGLab/IndicTTS_Bengali", repo_type="dataset") if f.endswith(".parquet")):
        if len(by_v["in_female"]) >= targets["in_female"] and len(by_v["in_male"]) >= targets["in_male"]: break
        lp = Path(hf_hub_download("SPRINGLab/IndicTTS_Bengali", rel, repo_type="dataset", local_dir=str(work_dir / "hf_ind")))
        if not (kcols := [c for c in pq.read_schema(lp).names if c in ("utterance_id", "filename", "id", "text", "sentence", "transcription")]): continue
        tbl = pq.read_table(lp, columns=kcols)
        for row in tbl.to_pylist():
            if len(by_v["in_female"]) >= targets["in_female"] and len(by_v["in_male"]) >= targets["in_male"]: break
            spk, txt = ("in_female" if "female" in str(row.get("utterance_id") or row.get("filename") or row.get("id") or "").lower() else "in_male"), normalize_bn_nfc(str(row.get("text") or row.get("sentence") or row.get("transcription") or ""))
            if len(by_v[spk]) >= targets[spk] or not (8 <= len(txt) <= 150) or txt in seen or split_of(norm := normalize_bangla(txt), 40, 40) != "test": continue
            try: ph = phonemize(norm, rules="v2", schema=2, normalize=True)
            except ValueError: continue
            if not ph.unknown and 6 <= len(ph) <= 400: seen.add(txt); by_v[spk].append({"voice": spk, "locale": "bn-IN", "origin": "IndicTTS_Bengali", "text": txt})
        del tbl; pa.default_memory_pool().release_unused(); gc.collect()
    bdt = 0
    for rel in sorted(f for f in api.list_repo_files("SUST-CSE-Speech/SUBAK.KO", repo_type="dataset") if f.startswith("data/") and "/test-" in f and f.endswith(".parquet"))[:2]:
        if len(by_v["bd_female"]) >= targets["bd_female"] and len(by_v["bd_male"]) >= targets["bd_male"]: break
        lp = Path(hf_hub_download("SUST-CSE-Speech/SUBAK.KO", rel, repo_type="dataset", local_dir=str(work_dir / "hf_subak"))); sc = pq.read_schema(lp)
        if not (tcol := next((c for c in ("transcription", "sentence", "text") if c in sc.names), None)): continue
        tbl = pq.read_table(lp, columns=[c for c in (tcol, "file_path") if c in sc.names])
        for idx, row in enumerate(tbl.to_pylist()):
            if len(by_v["bd_female"]) >= targets["bd_female"] and len(by_v["bd_male"]) >= targets["bd_male"]: break
            if not is_allowed_subak_row({"path": row.get("file_path", ""), "id": str(idx)}) or not (8 <= len(txt := normalize_bn_nfc(str(row.get(tcol) or ""))) <= 150) or txt in seen: continue
            try: ph = phonemize(normalize_bangla(txt), rules="v2", schema=2, normalize=True)
            except ValueError: continue
            if ph.unknown or not (6 <= len(ph) <= 400): continue
            spk = "bd_female" if (bdt % 2 == 0) else "bd_male"
            if len(by_v[spk]) >= targets[spk]: spk = "bd_male" if spk == "bd_female" else "bd_female"
            if len(by_v[spk]) >= targets[spk]: continue
            bdt += 1; seen.add(txt); by_v[spk].append({"voice": spk, "locale": "bn-BD", "origin": "SUBAK.KO", "text": txt})
        del tbl; pa.default_memory_pool().release_unused(); gc.collect()
    return [r for sp in ("in_female", "in_male", "bd_female", "bd_male") for r in by_v[sp]]


def run_task_4_tts_pareto(models_dir: Path, work_dir: Path, *, n_tts: int = DEFAULT_N_TTS, bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    import numpy as np, torch
    from shobdo import VoiceONNX
    if not (rows := _load_tts_test_sentences(work_dir, n_tts=n_tts)):
        return {"task_name": "tts_head_to_head_pareto", "evaluator_asr": "bangla-speech-processing/BanglaASR", "anchor_model": "shobdo_voice_v2_pro_int8", "n": 0, "datasets": ["SPRINGLab/IndicTTS_Bengali", "SUST-CSE-Speech/SUBAK.KO"], "models": {}, "pareto_frontier": {"point_count": 0, "frontier_ids": [], "dominated_ids": [], "hypervolume_normalized": 0.0}}
    refs, n, synth_16k, meta_by_m = [r["text"] for r in rows], len(rows), {}, {}
    for spec in TTS_MODELS_CATALOG:
        if not (ox := spec.get("onnx_file")): continue
        mk, vp = str(spec["key"]), models_dir / str(ox)
        if not vp.is_file():
            meta_by_m[mk] = {"model_id": mk, "status": "skipped", "skip_reason": f"Missing {vp}", "license": spec["license"]}; continue
        eng, rss, w16, ws, as_ = VoiceONNX(vp, threads=1), get_current_rss_mb(), [], 0.0, 0.0
        for r in rows:
            t0 = time.perf_counter(); pcm, sr = eng.speak(r["text"], voice=r["voice"], speed=1.0, normalize=True); ws += time.perf_counter() - t0
            arr = np.asarray(pcm, dtype=np.float32); as_ += len(arr) / float(sr); w16.append(_resample_to_16k_norm(arr, int(sr))); rss = max(rss, get_current_rss_mb())
        synth_16k[mk] = w16
        meta_by_m[mk] = {"model_id": mk, "source_id": str(ox), "status": "ok", "n": n, "cpu_1t_rtf": round(ws / max(as_, 1e-6), 4), "cpu_1t_speed_x_rt": round(as_ / max(ws, 1e-6), 2), "cpu_1t_ms_per_utt": round((ws * 1000.0) / n, 2), "sample_rate_hz": int(spec["sample_rate_hz"]), "disk_mb": measure_local_onnx_mb(vp, float(spec["default_disk_mb"])), "peak_rss_mb": round(rss, 2), "param_millions": float(spec["default_param_millions"]), "license": spec["license"]}
        del eng; gc.collect()
    mms_spec = next(s for s in TTS_MODELS_CATALOG if s["key"] == "mms_tts_ben"); mms_id, pt = str(mms_spec["hf_id"]), torch.get_num_threads()
    try:
        from transformers import AutoTokenizer, VitsModel
        torch.set_num_threads(1); tok, mms_m = AutoTokenizer.from_pretrained(mms_id), VitsModel.from_pretrained(mms_id).to("cpu").eval()
        msr, rss, w16, ws, as_ = int(getattr(mms_m.config, "sampling_rate", 16000)), get_current_rss_mb(), [], 0.0, 0.0
        with torch.inference_mode():
            if (wi := tok(rows[0]["text"], return_tensors="pt"))["input_ids"].numel() > 0: _ = mms_m(**wi).waveform
            for ri, r in enumerate(rows):
                inp = tok(r["text"], return_tensors="pt"); inp = tok("বাংলা", return_tensors="pt") if inp["input_ids"].numel() == 0 else inp
                torch.manual_seed(int(seed) + ri); t0 = time.perf_counter(); wave = mms_m(**inp).waveform[0].cpu().numpy().astype(np.float32); ws += time.perf_counter() - t0
                as_ += len(wave) / float(msr); w16.append(_resample_to_16k_norm(wave, msr)); rss = max(rss, get_current_rss_mb())
        synth_16k["mms_tts_ben"] = w16
        meta_by_m["mms_tts_ben"] = {"model_id": "mms_tts_ben", "source_id": mms_id, "status": "ok", "n": n, "cpu_1t_rtf": round(ws / max(as_, 1e-6), 4), "cpu_1t_speed_x_rt": round(as_ / max(ws, 1e-6), 2), "cpu_1t_ms_per_utt": round((ws * 1000.0) / n, 2), "sample_rate_hz": msr, "disk_mb": measure_hf_cache_disk_mb(mms_id, float(mms_spec["default_disk_mb"])), "peak_rss_mb": round(rss, 2), "param_millions": measure_torch_param_millions(mms_m, float(mms_spec["default_param_millions"])), "license": mms_spec["license"], "eval_only": True}
        del mms_m, tok; gc.collect()
    except Exception as exc: meta_by_m["mms_tts_ben"] = {"model_id": "mms_tts_ben", "source_id": mms_id, "status": "error", "error": str(exc), "license": mms_spec["license"], "eval_only": True}
    finally: torch.set_num_threads(pt)
    judge, scores_by_m, hyps_by_m = _HFASRRunner("bangla-speech-processing/BanglaASR", force_bn_whisper=False, default_disk_mb=967.0, default_param_m=241.7), {}, {}
    try:
        for mk, wavs in synth_16k.items():
            hyps_by_m[mk] = judge.transcribe_all(wavs, batch_size=8 if judge.has_cuda else 1)[0]; scores_by_m[mk] = score_text_predictions(refs, hyps_by_m[mk], mode="tts", compute_per=True)
    finally: judge.close()
    ak, ameta, asc, models_out = "shobdo_voice_v2_pro_int8", (meta_by_m.get("shobdo_voice_v2_pro_int8") or {}), (scores_by_m.get("shobdo_voice_v2_pro_int8") or {}), {}
    for idx, spec in enumerate(TTS_MODELS_CATALOG):
        mk = str(spec["key"]); mm = dict(meta_by_m.get(mk) or {"model_id": mk, "status": "skipped"})
        if mm.get("status") != "ok" or mk not in scores_by_m: models_out[mk] = mm; continue
        sc, is_anc = scores_by_m[mk], (mk == ak)
        pe = compute_pareto_efficiency(shobdo_disk_mb=float(ameta["disk_mb"]), shobdo_speed_metric=float(ameta["cpu_1t_rtf"]), shobdo_err_pct=float(asc["per_pct"]), baseline_disk_mb=float(mm["disk_mb"]), baseline_speed_metric=float(mm["cpu_1t_rtf"]), baseline_err_pct=float(sc["per_pct"]), is_anchor=is_anc) if ameta.get("status") == "ok" and asc else {"size_ratio_vs_shobdo": None, "cpu_speedup_vs_shobdo": None, "pareto_dominated_by_shobdo": False}
        models_out[mk] = {**mm, "per_pct": sc["per_pct"], "cer_pct": sc["cer_pct"], "wer_pct": sc["wer_pct"], "exact_pct": sc["exact_pct"], **pe, "paired_vs_shobdo_pro": None if (is_anc or not asc) else compute_paired_comparison(asc, sc, metrics=("per", "cer", "wer"), n_resamples=bootstrap_resamples, seed=seed + 700 + idx * 31), "examples": [{"ref": r, "asr_hyp": h} for r, h in zip(refs[:3], hyps_by_m[mk][:3])]}
    return {"task_name": "tts_head_to_head_pareto", "evaluator_asr": "bangla-speech-processing/BanglaASR", "anchor_model": ak, "n": n, "datasets": ["SPRINGLab/IndicTTS_Bengali", "SUST-CSE-Speech/SUBAK.KO"], "models": models_out, "pareto_frontier": compute_split_pareto_frontier(models_out, speed_key="cpu_1t_rtf", error_key="per_pct")}


def _load_sense_splits(work_dir: Path, n_sense: int) -> dict[str, list[dict[str, str]]]:
    from huggingface_hub import snapshot_download
    splits: dict[str, list[dict[str, str]]] = {k: [] for k in SENSE_SPLITS}
    per_r = max(1, int(n_sense) // len(VASHANTOR_REGIONS))
    try:
        vdir, by_reg = Path(snapshot_download("zmsali/bangla-dialect-normalization", repo_type="dataset", local_dir=str(work_dir / "vash"))), {r: [] for r in VASHANTOR_REGIONS}
        if (tj := vdir / "test.jsonl").is_file():
            for line in tj.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip(): continue
                row = json.loads(line); reg = str(row.get("region") or row.get("dialect_region") or "").strip()
                src, ref = normalize_bn_nfc(str(row.get("dialect_bangla") or row.get("regional_bangla") or row.get("src") or "")), normalize_bn_nfc(str(row.get("standard_bangla") or row.get("standard_bn") or row.get("tgt") or ""))
                if reg in by_reg and len(by_reg[reg]) < per_r and len(src) >= 3 and len(ref) >= 3: by_reg[reg].append({"src": src, "ref": ref, "region": reg, "mode": "<dialect>"})
        for reg in VASHANTOR_REGIONS: splits["vashantor_dialect_test"].extend(by_reg[reg])
    except Exception as exc: print(f"[sota-bench][Sense] Vashantor warning: {exc}", flush=True)
    try:
        tdir = Path(snapshot_download("aplycaebous/BanglaTLit", repo_type="dataset", local_dir=str(work_dir / "tlit")))
        tcsv = tdir / "BanglaTLiT_test.csv" if (tdir / "BanglaTLiT_test.csv").is_file() else tdir / "BanglaTLit_test.csv"
        if tcsv.is_file():
            with tcsv.open(encoding="utf-8", errors="replace") as fh:
                for row in csv.DictReader(fh):
                    if len(splits["banglatlit_bn_test"]) >= int(n_sense): break
                    src, ref = " ".join(str(row.get("text_english") or row.get("text_banglish") or "").split()), normalize_bn_nfc(str(row.get("text_bengali") or row.get("bengali") or ""))
                    if len(src) >= 3 and len(ref) >= 3: splits["banglatlit_bn_test"].append({"src": src, "ref": ref, "region": "", "mode": "<bn>"})
    except Exception as exc: print(f"[sota-bench][Sense] BanglaTLit warning: {exc}", flush=True)
    return splits


def _build_published_banglat5_vashantor_record(sense_disk_mb: float, sense_per_region: Mapping[str, Mapping[str, Any]], *, bootstrap_resamples: int, seed: int) -> dict[str, Any]:
    pub_r, pub_disk, sc_v, pc_v, sw_v, pw_v, per_cmp = PUBLISHED_BANGLAT5_REF["per_region"], float(PUBLISHED_BANGLAT5_REF["size_mb"]), [], [], [], [], {}
    for reg in VASHANTOR_REGIONS:
        pr, sr = pub_r[reg], sense_per_region.get(reg)
        if sr and sr.get("cer_pct") is not None and sr.get("wer_pct") is not None:
            sc_f, sw_f, pc_f, pw_f = float(sr["cer_pct"]), float(sr["wer_pct"]), float(pr["cer_pct"]), float(pr["wer_pct"])
            sc_v.append(sc_f); pc_v.append(pc_f); sw_v.append(sw_f); pw_v.append(pw_f)
            per_cmp[reg] = {"shobdo_sense_cer_pct": round(sc_f, 2), "published_banglat5_cer_pct": round(pc_f, 2), "delta_cer_sense_minus_banglat5_pp": round(sc_f - pc_f, 2), "shobdo_sense_wer_pct": round(sw_f, 2), "published_banglat5_wer_pct": round(pw_f, 2), "delta_wer_sense_minus_banglat5_pp": round(sw_f - pw_f, 2)}
    paired = {m: {**paired_bootstrap_ci(sv, pv, n_resamples=bootstrap_resamples, seed=seed + o), "direction": "shobdo_minus_baseline_negative_is_better", "n_resamples": int(bootstrap_resamples), "unit": "vashantor_region"} for m, sv, pv, o in (("cer", sc_v, pc_v, 0), ("wer", sw_v, pw_v, 101))} if len(sc_v) >= 2 else None
    return {"model_id": "banglat5_247m_published", "source_id": PUBLISHED_BANGLAT5_REF["source"], "status": "published_reference", "blocked_from_download": True, "provenance_policy": "csebuetnlp/banglat5 is blocked in data/provenance_registry.json and never downloaded or distilled; numbers cite verified published Vashantor 5-region benchmarks only.", "n_regions": len(per_cmp), "cer_pct": round(float(PUBLISHED_BANGLAT5_REF["mean_cer_pct"]), 2), "wer_pct": round(float(PUBLISHED_BANGLAT5_REF["mean_wer_pct"]), 2), "bleu": round(float(PUBLISHED_BANGLAT5_REF["mean_bleu"]), 2), "disk_mb": pub_disk, "param_millions": round(float(PUBLISHED_BANGLAT5_REF["params"]) / 1e6, 2), "num_modes": int(PUBLISHED_BANGLAT5_REF["num_modes"]), "size_ratio_vs_shobdo": round(pub_disk / max(float(sense_disk_mb), 1e-6), 2), "license": "published_reference_only", "per_region": per_cmp, "paired_5region_vs_shobdo_sense": paired}


def run_task_5_sense_pareto(models_dir: Path, work_dir: Path, *, n_sense: int = DEFAULT_N_SENSE, cpu_timing_n: int = DEFAULT_CPU_TIMING_N, bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    from shobdo import SenseONNX
    smeta = load_shipped_sense_meta(models_dir); sdisk = float(smeta["disk_mb"])
    if not (models_dir / str(smeta["encoder_file"])).is_file() or not (models_dir / str(smeta["decoder_file"])).is_file():
        raise FileNotFoundError(f"Missing Shobdo Sense ONNX artifacts in {models_dir}")
    splits, sense_eng, srss, split_reports, anc_cache = _load_sense_splits(work_dir, n_sense=n_sense), SenseONNX(models_dir, threads=1), get_current_rss_mb(), {}, {}
    for sp_name, items in splits.items():
        if not items: continue
        refs, hyps, pregs, wms = [it["ref"] for it in items], [], [], 0.0
        for it in items:
            t0 = time.perf_counter(); ro = sense_eng.run(it["src"], mode=it["mode"], max_new_tokens=96, beam_size=1); wms += (time.perf_counter() - t0) * 1000.0
            pr, ch = _strip_sense_dialect_output(ro) if it["mode"] == "<dialect>" else (None, normalize_bn_nfc(ro))
            pregs.append(pr); hyps.append(ch); srss = max(srss, get_current_rss_mb())
        n, mps, sc, per_reg, r_acc = len(items), round(wms / len(items), 2), score_text_predictions(refs, hyps, mode="ocr"), {}, None
        if sp_name == "vashantor_dialect_test":
            rh = 0
            for reg in VASHANTOR_REGIONS:
                if not (idxs := [i for i, it in enumerate(items) if it["region"] == reg]): continue
                rsc = score_text_predictions([refs[i] for i in idxs], [hyps[i] for i in idxs], mode="ocr")
                hr = sum(1 for i in idxs if (pregs[i] or "").lower() == reg.lower()); rh += hr
                per_reg[reg] = {"n": len(idxs), "cer_pct": rsc["cer_pct"], "wer_pct": rsc["wer_pct"], "exact_pct": rsc["exact_pct"], "region_id_acc_pct": round(100.0 * hr / len(idxs), 2)}
            r_acc = round(100.0 * rh / n, 2)
        srec = {"model_id": "shobdo_sense_v2_int8", "model_revision": smeta["revision"], "display_name": smeta["display_label"], "source_id": f"{smeta['encoder_file']} + {smeta['decoder_file']}", "status": "ok", "n": n, "cer_pct": sc["cer_pct"], "wer_pct": sc["wer_pct"], "exact_pct": sc["exact_pct"], "cpu_1t_ms_per_sent": mps, "cpu_1t_timing_n": n, "disk_mb": sdisk, "peak_rss_mb": round(srss, 2), "param_millions": float(smeta["param_millions"]), "num_modes": 10, "license": "Apache-2.0", **({"region_id_acc_pct": r_acc, "per_region": per_reg} if per_reg else {}), **compute_pareto_efficiency(shobdo_disk_mb=sdisk, shobdo_speed_metric=mps, shobdo_err_pct=sc["cer_pct"], baseline_disk_mb=sdisk, baseline_speed_metric=mps, baseline_err_pct=sc["cer_pct"], is_anchor=True), "paired_vs_shobdo_sense": None, "examples": [{"src": it["src"], "ref": r, "hyp": h} for it, r, h in zip(items[:3], refs[:3], hyps[:3])]}
        anc_cache[sp_name], split_reports[sp_name] = {"score": sc, "refs": refs, "disk_mb": sdisk, "cpu_1t_ms_per_sent": mps, "cer_pct": sc["cer_pct"], "per_region": per_reg}, {"n": n, "anchor_model": "shobdo_sense_v2_int8", "models": {"shobdo_sense_v2_int8": srec}}
    del sense_eng; gc.collect()
    flan_id = "google/flan-t5-small"
    try:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        tok, fm = AutoTokenizer.from_pretrained(flan_id), AutoModelForSeq2SeqLM.from_pretrained(flan_id).eval()
        fdisk, fpm, ug = measure_hf_cache_disk_mb(flan_id, 308.0), measure_torch_param_millions(fm, 77.0), bool(torch.cuda.is_available())
        adev = torch.device("cuda" if ug else "cpu"); fm.to(adev)
        for sp_idx, (sp_name, items) in enumerate(splits.items()):
            if not items or sp_name not in split_reports: continue
            prompts = [(f"Normalize this Bengali dialect sentence to standard Bengali: {it['src']}" if it["mode"] == "<dialect>" else f"Transliterate this Banglish text into Bengali script: {it['src']}") for it in items]
            hyps = []
            with torch.inference_mode():
                bs = 8 if ug else 1
                for i in range(0, len(prompts), bs):
                    hyps.extend(normalize_bn_nfc(s) for s in tok.batch_decode(fm.generate(**tok(prompts[i : i + bs], return_tensors="pt", padding=True, truncation=True, max_length=256).to(adev), max_new_tokens=96), skip_special_tokens=True))
            pt, tn, wms, frss = torch.get_num_threads(), min(len(prompts), max(1, int(cpu_timing_n))), 0.0, get_current_rss_mb()
            try:
                torch.set_num_threads(1); fm.to("cpu")
                with torch.inference_mode():
                    _ = fm.generate(**tok([prompts[0]], return_tensors="pt", truncation=True, max_length=256), max_new_tokens=64)
                    for pt_s in prompts[:tn]:
                        enc = tok([pt_s], return_tensors="pt", truncation=True, max_length=256); t0 = time.perf_counter(); _ = fm.generate(**enc, max_new_tokens=64); wms += (time.perf_counter() - t0) * 1000.0; frss = max(frss, get_current_rss_mb())
            finally:
                torch.set_num_threads(pt)
                if ug: fm.to(adev)
            mps, anc, sc = round(wms / max(tn, 1), 2), anc_cache[sp_name], score_text_predictions(anc_cache[sp_name]["refs"], hyps, mode="ocr")
            split_reports[sp_name]["models"]["flan_t5_small_cleanroom"] = {"model_id": "flan_t5_small_cleanroom", "source_id": flan_id, "status": "ok", "n": len(items), "cer_pct": sc["cer_pct"], "wer_pct": sc["wer_pct"], "exact_pct": sc["exact_pct"], "cpu_1t_ms_per_sent": mps, "cpu_1t_timing_n": tn, "disk_mb": fdisk, "peak_rss_mb": round(frss, 2), "param_millions": fpm, "num_modes": 1, "license": "Apache-2.0", "accuracy_device": "cuda" if ug else "cpu", **compute_pareto_efficiency(shobdo_disk_mb=anc["disk_mb"], shobdo_speed_metric=anc["cpu_1t_ms_per_sent"], shobdo_err_pct=anc["cer_pct"], baseline_disk_mb=fdisk, baseline_speed_metric=mps, baseline_err_pct=sc["cer_pct"]), "paired_vs_shobdo_sense": compute_paired_comparison(anc["score"], sc, metrics=("cer", "wer"), n_resamples=bootstrap_resamples, seed=seed + 911 + sp_idx * 37), "examples": [{"src": it["src"], "ref": r, "hyp": h} for it, r, h in zip(items[:3], anc["refs"][:3], hyps[:3])]}
        del fm, tok; gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    except Exception as exc:
        for rep in split_reports.values(): rep["models"]["flan_t5_small_cleanroom"] = {"model_id": "flan_t5_small_cleanroom", "source_id": flan_id, "status": "error", "error": str(exc), "license": "Apache-2.0"}
    pub_bt5 = _build_published_banglat5_vashantor_record(sdisk, anc_cache["vashantor_dialect_test"]["per_region"], bootstrap_resamples=bootstrap_resamples, seed=seed + 977) if "vashantor_dialect_test" in anc_cache else None
    if pub_bt5 is not None: split_reports["vashantor_dialect_test"]["published_banglat5_reference"] = pub_bt5
    for rep in split_reports.values(): rep["pareto_frontier"] = compute_split_pareto_frontier(rep["models"], speed_key="cpu_1t_ms_per_sent", error_key="cer_pct")
    return {"task_name": "sense_head_to_head_pareto", "anchor_model": "shobdo_sense_v2_int8", "sense_revision": smeta["revision"], "sense_disk_mb": sdisk, "cleanroom_live_baseline": flan_id, "provenance_note": "csebuetnlp/banglat5 is strictly blocked in data/provenance_registry.json and never downloaded or distilled; head-to-head combines live clean-room Apache-2.0 google/flan-t5-small with verified published BanglaT5 (247M, 1000 MB) Vashantor figures.", "published_banglat5_reference": pub_bt5, "splits": split_reports}


def _dry_perturb_bn(text: str, rng: random.Random, err_rate: float) -> str:
    return "".join(("ক" if rng.random() < 0.5 else "র") if (ch != " " and rng.random() < err_rate) else ch for ch in text)


def run_dry_run_benchmark(models_dir: Path, tasks: Sequence[str], *, seed: int = DEFAULT_SEED, bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES, provenance_report: dict[str, Any], ear_lm_path: Path | None = None, ear_lm_weight: float = DEFAULT_EAR_KN3_LM_WEIGHT, ear_word_bonus: float = DEFAULT_EAR_KN3_WORD_BONUS, ear_char_backoff_weight: float = DEFAULT_EAR_KN3_CHAR_BACKOFF_WEIGHT) -> dict[str, Any]:
    rng, refs, n_dry, rss_now = random.Random(int(seed)), list(_DRY_RUN_SENTENCES), len(_DRY_RUN_SENTENCES), get_current_rss_mb()
    ear_mb, rmeta, smeta = measure_local_onnx_mb(models_dir / "shobdo-ear-fc22-int8.onnx", 23.31), load_shipped_read_meta(models_dir), load_shipped_sense_meta(models_dir)
    rrev, rdisk, sdisk = str(rmeta["revision"]), float(rmeta["disk_mb"]), float(smeta["disk_mb"])
    vpro_mb, vlite_mb = measure_local_onnx_mb(models_dir / "shobdo-voice-v2-pro-int8.onnx", 9.95), measure_local_onnx_mb(models_dir / "shobdo-voice-v2-lite-int8.onnx", 9.13)
    tasks_out: dict[str, Any] = {}
    if "asr" in tasks:
        from shobdo.ear import load_ear_lm
        from shobdo.kn_lm import ModifiedKneserNeyLM
        if (kp := resolve_ear_kn3_lm_path(models_dir, ear_lm_path)) is not None: dk, kgz, kart, kloaded = load_ear_lm(kp), int(kp.stat().st_size), kp.name, True
        else: dk = ModifiedKneserNeyLM.from_texts(refs * 4); kgz, kart, kloaded = len(dk.to_gzip_bytes()), DEFAULT_EAR_KN3_LM_FILENAME, False
        kmb, ksv = round(kgz / 1e6, 2), int((getattr(dk, "meta", None) or {}).get("schema_version", 2))
        er = {"shobdo_ear_v14_beam8": 0.14, "shobdo_ear_v14_greedy": 0.18, "whisper_tiny": 0.48, "whisper_base": 0.36, "whisper_small": 0.24, "bangla_asr": 0.16, "whisper_large_v3_turbo": 0.08}
        rt = {"shobdo_ear_v14_beam8": 0.031, "shobdo_ear_v14_greedy": 0.027, "whisper_tiny": 0.185, "whisper_base": 0.340, "whisper_small": 0.920, "bangla_asr": 0.910, "whisper_large_v3_turbo": 2.450}
        asplits, ksum = {}, {}
        for spi, spn in enumerate(ASR_SPLITS):
            hmap = {str(s["key"]): [_dry_perturb_bn(r, rng, er[str(s["key"])]) for r in refs] for s in ASR_MODELS_CATALOG}
            smap = {mk: score_text_predictions(refs, hyps, mode="asr") for mk, hyps in hmap.items()}
            asc, artf = smap["shobdo_ear_v14_beam8"], rt["shobdo_ear_v14_beam8"]
            mdict = {(mk := str(s["key"])): {"model_id": mk, "source_id": s.get("hf_id") or s.get("onnx_file"), "status": "dry_run_synthetic", "n": n_dry, "cer_pct": (sc := smap[mk])["cer_pct"], "wer_pct": sc["wer_pct"], "exact_pct": sc["exact_pct"], "cpu_1t_rtf": (rtf := rt[mk]), "cpu_1t_ms_per_utt": round(rtf * 3200.0, 2), "cpu_1t_timing_n": n_dry, "streaming_chunk_ms": 8.66 if s["is_streaming"] else None, "disk_mb": (d := ear_mb if s.get("onnx_file") else float(s["default_disk_mb"])), "peak_rss_mb": rss_now, "param_millions": float(s["default_param_millions"]), "license": s["license"], "is_streaming": bool(s["is_streaming"]), "accuracy_device": "dry_run_stdlib", **compute_pareto_efficiency(shobdo_disk_mb=ear_mb, shobdo_speed_metric=artf, shobdo_err_pct=asc["cer_pct"], baseline_disk_mb=d, baseline_speed_metric=rtf, baseline_err_pct=sc["cer_pct"], is_anchor=(mk == "shobdo_ear_v14_beam8")), "paired_vs_shobdo_beam8": None if mk == "shobdo_ear_v14_beam8" else compute_paired_comparison(asc, sc, metrics=("cer", "wer"), n_resamples=bootstrap_resamples, seed=seed + spi * 97 + mi * 13), "examples": [{"ref": r, "hyp": h} for r, h in zip(refs[:2], hmap[mk][:2])]} for mi, s in enumerate(ASR_MODELS_CATALOG)}
            khyps, _ = rescore_ear_nbest_hypotheses([[(bh, -1.20), (rt_txt, -1.26)] for bh, rt_txt in zip(hmap["shobdo_ear_v14_beam8"], refs)], dk, lm_weight=ear_lm_weight, word_bonus=ear_word_bonus, char_backoff_weight=ear_char_backoff_weight)
            ksc, ktd, krtf = score_text_predictions(refs, khyps, mode="asr"), round(ear_mb + kmb, 2), 0.0315
            kdcer, kdwer = round(ksc["cer_pct"] - asc["cer_pct"], 2), round(ksc["wer_pct"] - asc["wer_pct"], 2)
            kp_stat = compute_paired_comparison(ksc, asc, metrics=("cer", "wer"), n_resamples=bootstrap_resamples, seed=seed + 503 + spi * 47)
            krec = {"model_id": "shobdo_ear_v14_beam8_kn3_lm", "display_name": "Shobdo Ear v1.4 INT8 (Beam-8 + KN3 LM, 320ms Streaming)", "source_id": f"shobdo-ear-fc22-int8.onnx + {kart}", "lm_artifact": kart, "lm_schema_version": ksv, "lm_gzip_bytes": kgz, "lm_disk_mb": kmb, "lm_weight": float(ear_lm_weight), "word_bonus": float(ear_word_bonus), "char_backoff_weight": float(ear_char_backoff_weight), "status": "dry_run_synthetic", "n": n_dry, "cer_pct": ksc["cer_pct"], "wer_pct": ksc["wer_pct"], "exact_pct": ksc["exact_pct"], "delta_cer_vs_beam8_pp": kdcer, "delta_wer_vs_beam8_pp": kdwer, "cpu_1t_rtf": krtf, "rescore_ms_per_utt": 0.85, "cpu_1t_ms_per_utt": round(krtf * 3200.0, 2), "cpu_1t_timing_n": n_dry, "streaming_chunk_ms": 8.66, "disk_mb": ktd, "peak_rss_mb": rss_now, "param_millions": 20.56, "license": "Apache-2.0", "is_streaming": True, "accuracy_device": "dry_run_stdlib", **compute_pareto_efficiency(shobdo_disk_mb=ear_mb, shobdo_speed_metric=artf, shobdo_err_pct=asc["cer_pct"], baseline_disk_mb=ktd, baseline_speed_metric=krtf, baseline_err_pct=ksc["cer_pct"]), "paired_vs_shobdo_beam8": kp_stat, "examples": [{"ref": r, "beam8": b, "kn3_lm": h} for r, b, h in zip(refs[:2], hmap["shobdo_ear_v14_beam8"][:2], khyps[:2])]}
            ksum[spn] = {"beam8_cer_pct": asc["cer_pct"], "beam8_wer_pct": asc["wer_pct"], "kn3_cer_pct": ksc["cer_pct"], "kn3_wer_pct": ksc["wer_pct"], "delta_cer_pp": kdcer, "delta_wer_pp": kdwer, "rescore_ms_per_utt": 0.85, "p_value_cer": kp_stat["cer"]["p_value"], "p_value_wer": kp_stat["wer"]["p_value"]}
            asplits[spn] = {"n": n_dry, "total_audio_s": round(n_dry * 3.2, 2), "anchor_model": "shobdo_ear_v14_beam8", "models": mdict, "ear_kn3_lm": krec, "pareto_frontier": compute_split_pareto_frontier(mdict, speed_key="cpu_1t_rtf", error_key="cer_pct"), "pareto_frontier_with_kn3_lm": compute_split_pareto_frontier({**mdict, "shobdo_ear_v14_beam8_kn3_lm": krec}, speed_key="cpu_1t_rtf", error_key="cer_pct")}
        tasks_out["asr"] = {"task_name": "asr_head_to_head_pareto", "anchor_model": "shobdo_ear_v14_beam8", "ear_kn3_lm": {"lm_artifact": kart, "loaded": kloaded, "lm_schema_version": ksv, "lm_disk_mb": kmb, "lm_gzip_bytes": kgz, "lm_weight": float(ear_lm_weight), "word_bonus": float(ear_word_bonus), "char_backoff_weight": float(ear_char_backoff_weight), "skip_reason": None, "per_split": ksum}, "splits": asplits}
    if "snr" in tasks:
        clean_p = [0.5 * math.sin(2.0 * math.pi * 440.0 * i / 16000.0) for i in range(1600)]
        ach = {("clean" if l == "clean" else f"{int(l)}db"): (None if l == "clean" else round(measure_snr_db(clean_p, add_noise_at_snr_db(clean_p, l, seed=seed + li * 997, noise_type="pink")), 4)) for li, l in enumerate(SNR_LEVELS)}
        sbase, spen = {"shobdo_ear_v14_beam8": 0.12, "whisper_tiny": 0.45, "whisper_base": 0.34}, {"clean": 0.0, "20db": 0.03, "10db": 0.09, "5db": 0.16, "0db": 0.25}
        rsc = {mk: {("clean" if l == "clean" else f"{int(l)}db"): score_text_predictions(refs, [_dry_perturb_bn(r, rng, min(0.95, sbase[mk] + spen["clean" if l == "clean" else f"{int(l)}db"])) for r in refs], mode="asr") for l in SNR_LEVELS} for mk in SNR_MODELS}
        cout = {}
        for mk in SNR_MODELS:
            cc, cw = rsc[mk]["clean"]["cer_pct"], rsc[mk]["clean"]["wer_pct"]
            ld = {("clean" if l == "clean" else f"{int(l)}db"): {"status": "dry_run_synthetic", "snr_db": None if l == "clean" else int(l), "achieved_mean_snr_db": ach[lk], "n": n_dry, "cer_pct": (sc := rsc[mk][lk])["cer_pct"], "wer_pct": sc["wer_pct"], "exact_pct": sc["exact_pct"], "cer_degradation_pp": round(sc["cer_pct"] - cc, 2), "wer_degradation_pp": round(sc["wer_pct"] - cw, 2), "paired_vs_shobdo_beam8": None if mk == "shobdo_ear_v14_beam8" else compute_paired_comparison(rsc["shobdo_ear_v14_beam8"][lk], sc, metrics=("cer", "wer"), n_resamples=bootstrap_resamples, seed=seed + 200 + li * 37)} for li, l in enumerate(SNR_LEVELS) for lk in ["clean" if l == "clean" else f"{int(l)}db"]}
            cout[mk] = {"levels": ld, "cer_degradation_clean_to_0db_pp": ld["0db"]["cer_degradation_pp"], "wer_degradation_clean_to_0db_pp": ld["0db"]["wer_degradation_pp"]}
        tasks_out["snr"] = {"task_name": "noise_robustness_snr_sweep", "split": "subakko_bd_test", "n": n_dry, "noise_type": "pink", "snr_levels": [str(x) if x == "clean" else int(x) for x in SNR_LEVELS], "achieved_mean_snr_db": ach, "models": cout}
    if "ocr" in tasks:
        oerr, oms, osplits = {"shobdo_read_v21_int8": 0.08, "tesseract_5_ben": 0.32, "easyocr_bn": 0.28}, {"shobdo_read_v21_int8": 18.5, "tesseract_5_ben": 145.0, "easyocr_bn": 210.0}, {}
        for spi, spn in enumerate(OCR_SPLITS):
            smap = {str(s["key"]): score_text_predictions(refs, [_dry_perturb_bn(r, rng, oerr[str(s["key"])]) for r in refs], mode="ocr") for s in OCR_MODELS_CATALOG}; asc = smap["shobdo_read_v21_int8"]
            mdict = {(mk := str(s["key"])): {"model_id": mk, **({"model_revision": rrev, "experiment_id": rmeta.get("experiment_id"), "preset": rmeta.get("preset"), "display_name": rmeta["display_label"], "source_id": f"{rmeta['det_file']} + {rmeta['rec_file']}", "det_file": rmeta["det_file"], "rec_file": rmeta["rec_file"]} if mk == "shobdo_read_v21_int8" else {}), "status": "dry_run_synthetic", "n": n_dry, "cer_pct": (sc := smap[mk])["cer_pct"], "wer_pct": sc["wer_pct"], "exact_pct": sc["exact_pct"], "cpu_1t_ms_per_line": (ml := oms[mk]), "page_10lines_ms": round((48.0 if mk == "shobdo_read_v21_int8" else 0.0) + 10.0 * ml, 2), "cpu_1t_timing_n": n_dry, "disk_mb": (d := rdisk if mk == "shobdo_read_v21_int8" else float(s["default_disk_mb"])), "peak_rss_mb": rss_now, "param_millions": float(rmeta["param_millions"]) if mk == "shobdo_read_v21_int8" else s["default_param_millions"], "license": s["license"], **compute_pareto_efficiency(shobdo_disk_mb=rdisk, shobdo_speed_metric=oms["shobdo_read_v21_int8"], shobdo_err_pct=asc["cer_pct"], baseline_disk_mb=d, baseline_speed_metric=ml, baseline_err_pct=sc["cer_pct"], is_anchor=(mk == "shobdo_read_v21_int8")), "paired_vs_shobdo_read": None if mk == "shobdo_read_v21_int8" else compute_paired_comparison(asc, sc, metrics=("cer", "wer"), n_resamples=bootstrap_resamples, seed=seed + 400 + spi * 59 + mi * 17)} for mi, s in enumerate(OCR_MODELS_CATALOG)}
            osplits[spn] = {"n": n_dry, "anchor_model": "shobdo_read_v21_int8", "read_revision": rrev, "models": mdict, "pareto_frontier": compute_split_pareto_frontier(mdict, speed_key="cpu_1t_ms_per_line", error_key="cer_pct")}
        tasks_out["ocr"] = {"task_name": "ocr_head_to_head_pareto", "anchor_model": "shobdo_read_v21_int8", "read_revision": rrev, "read_experiment_id": rmeta.get("experiment_id"), "read_preset": rmeta.get("preset"), "read_meta_path": rmeta.get("meta_path"), "splits": osplits}
    if "tts" in tasks:
        terr, trtf, tdsk = {"shobdo_voice_v2_pro_int8": 0.10, "shobdo_voice_v2_lite_int8": 0.14, "mms_tts_ben": 0.24}, {"shobdo_voice_v2_pro_int8": 0.048, "shobdo_voice_v2_lite_int8": 0.041, "mms_tts_ben": 0.420}, {"shobdo_voice_v2_pro_int8": vpro_mb, "shobdo_voice_v2_lite_int8": vlite_mb, "mms_tts_ben": 145.0}
        smap = {str(s["key"]): score_text_predictions(refs, [_dry_perturb_bn(r, rng, terr[str(s["key"])]) for r in refs], mode="tts", compute_per=True) for s in TTS_MODELS_CATALOG}; asc = smap["shobdo_voice_v2_pro_int8"]
        mdict = {(mk := str(s["key"])): {"model_id": mk, "source_id": s.get("hf_id") or s.get("onnx_file"), "status": "dry_run_synthetic", "n": n_dry, "per_pct": (sc := smap[mk])["per_pct"], "cer_pct": sc["cer_pct"], "wer_pct": sc["wer_pct"], "exact_pct": sc["exact_pct"], "cpu_1t_rtf": (rtf := trtf[mk]), "cpu_1t_speed_x_rt": round(1.0 / max(rtf, 1e-6), 2), "cpu_1t_ms_per_utt": round(rtf * 3000.0, 2), "sample_rate_hz": int(s["sample_rate_hz"]), "disk_mb": (d := tdsk[mk]), "peak_rss_mb": rss_now, "param_millions": float(s["default_param_millions"]), "license": s["license"], **compute_pareto_efficiency(shobdo_disk_mb=vpro_mb, shobdo_speed_metric=trtf["shobdo_voice_v2_pro_int8"], shobdo_err_pct=asc["per_pct"], baseline_disk_mb=d, baseline_speed_metric=rtf, baseline_err_pct=sc["per_pct"], is_anchor=(mk == "shobdo_voice_v2_pro_int8")), "paired_vs_shobdo_pro": None if mk == "shobdo_voice_v2_pro_int8" else compute_paired_comparison(asc, sc, metrics=("per", "cer", "wer"), n_resamples=bootstrap_resamples, seed=seed + 600 + mi * 29)} for mi, s in enumerate(TTS_MODELS_CATALOG)}
        tasks_out["tts"] = {"task_name": "tts_head_to_head_pareto", "evaluator_asr": "bangla-speech-processing/BanglaASR", "anchor_model": "shobdo_voice_v2_pro_int8", "n": n_dry, "datasets": ["SPRINGLab/IndicTTS_Bengali", "SUST-CSE-Speech/SUBAK.KO"], "models": mdict, "pareto_frontier": compute_split_pareto_frontier(mdict, speed_key="cpu_1t_rtf", error_key="per_pct")}
    if "sense" in tasks:
        srng, serr, sms, sdsk, ssplits, pub_dry = random.Random(int(seed) + 9991), {"shobdo_sense_v2_int8": 0.11, "flan_t5_small_cleanroom": 0.52}, {"shobdo_sense_v2_int8": 92.4, "flan_t5_small_cleanroom": 310.0}, {"shobdo_sense_v2_int8": sdisk, "flan_t5_small_cleanroom": 308.0}, {}, None
        for spi, spn in enumerate(SENSE_SPLITS):
            hmap = {mk: [_dry_perturb_bn(r, srng, serr[mk]) for r in refs] for mk in ("shobdo_sense_v2_int8", "flan_t5_small_cleanroom")}
            smap = {mk: score_text_predictions(refs, hyps, mode="ocr") for mk, hyps in hmap.items()}; asc, pr_dry = smap["shobdo_sense_v2_int8"], {}
            if spn == "vashantor_dialect_test":
                for ri, reg in enumerate(VASHANTOR_REGIONS):
                    rsc = score_text_predictions(refs, [_dry_perturb_bn(r, srng, 0.08 + 0.03 * ri) for r in refs], mode="ocr")
                    pr_dry[reg] = {"n": n_dry, "cer_pct": rsc["cer_pct"], "wer_pct": rsc["wer_pct"], "exact_pct": rsc["exact_pct"], "region_id_acc_pct": 92.5}
                pub_dry = _build_published_banglat5_vashantor_record(sdisk, pr_dry, bootstrap_resamples=bootstrap_resamples, seed=seed + 977)
            mdict = {mk: {"model_id": mk, "source_id": f"{smeta['encoder_file']} + {smeta['decoder_file']}" if (is_anc := mk == "shobdo_sense_v2_int8") else "google/flan-t5-small", **({"model_revision": smeta["revision"], "display_name": smeta["display_label"]} if is_anc else {}), "status": "dry_run_synthetic", "n": n_dry, "cer_pct": (sc := smap[mk])["cer_pct"], "wer_pct": sc["wer_pct"], "exact_pct": sc["exact_pct"], "cpu_1t_ms_per_sent": (ms := sms[mk]), "cpu_1t_timing_n": n_dry, "disk_mb": (d := sdsk[mk]), "peak_rss_mb": rss_now, "param_millions": float(smeta["param_millions"]) if is_anc else 77.0, "num_modes": 10 if is_anc else 1, "license": "Apache-2.0", "accuracy_device": "dry_run_stdlib", **({"region_id_acc_pct": 92.5, "per_region": pr_dry} if (is_anc and pr_dry) else {}), **compute_pareto_efficiency(shobdo_disk_mb=sdisk, shobdo_speed_metric=sms["shobdo_sense_v2_int8"], shobdo_err_pct=asc["cer_pct"], baseline_disk_mb=d, baseline_speed_metric=ms, baseline_err_pct=sc["cer_pct"], is_anchor=is_anc), "paired_vs_shobdo_sense": None if is_anc else compute_paired_comparison(asc, sc, metrics=("cer", "wer"), n_resamples=bootstrap_resamples, seed=seed + 911 + spi * 37 + mi * 11), "examples": [{"src": r, "ref": r, "hyp": h} for r, h in zip(refs[:2], hmap[mk][:2])]} for mi, mk in enumerate(("shobdo_sense_v2_int8", "flan_t5_small_cleanroom"))}
            sp_ent: dict[str, Any] = {"n": n_dry, "anchor_model": "shobdo_sense_v2_int8", "models": mdict, "pareto_frontier": compute_split_pareto_frontier(mdict, speed_key="cpu_1t_ms_per_sent", error_key="cer_pct")}
            if spn == "vashantor_dialect_test" and pub_dry is not None: sp_ent["published_banglat5_reference"] = pub_dry
            ssplits[spn] = sp_ent
        tasks_out["sense"] = {"task_name": "sense_head_to_head_pareto", "anchor_model": "shobdo_sense_v2_int8", "sense_revision": smeta["revision"], "sense_disk_mb": sdisk, "cleanroom_live_baseline": "google/flan-t5-small", "provenance_note": "csebuetnlp/banglat5 is strictly blocked in data/provenance_registry.json and never downloaded or distilled; head-to-head combines live clean-room Apache-2.0 google/flan-t5-small with verified published BanglaT5 (247M, 1000 MB) Vashantor figures.", "published_banglat5_reference": pub_dry, "splits": ssplits}
    return build_sota_payload(dry_run=True, seed=seed, bootstrap_resamples=bootstrap_resamples, tasks_requested=list(tasks), models_dir=models_dir, provenance_report=provenance_report, tasks_payload=tasks_out, elapsed_s=0.0)


def _collect_environment_info(dry_run: bool) -> dict[str, Any]:
    env = {"python": platform.python_version(), "platform": platform.platform(), "cpu_count": os.cpu_count() or 1, "gpu": None if dry_run else "CPU"}
    if not dry_run:
        try:
            import torch
            if torch.cuda.is_available(): env["gpu"] = torch.cuda.get_device_name(0)
        except Exception: pass
    return env


def _summarize_payload(tasks_payload: Mapping[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for tk, skey in (("asr", "asr_models_pareto_dominated_by_shobdo"), ("ocr", "ocr_models_pareto_dominated_by_shobdo"), ("sense", "sense_models_pareto_dominated_by_shobdo")):
        if tk in tasks_payload:
            summary[skey] = {sp: [mk for mk, rec in (rep.get("models") or {}).items() if rec.get("pareto_dominated_by_shobdo") is True] for sp, rep in (tasks_payload[tk].get("splits") or {}).items()}
    if "asr" in tasks_payload and (kd := {sp: {"delta_cer_vs_beam8_pp": kn3.get("delta_cer_vs_beam8_pp"), "delta_wer_vs_beam8_pp": kn3.get("delta_wer_vs_beam8_pp")} for sp, rep in (tasks_payload["asr"].get("splits") or {}).items() if isinstance(kn3 := rep.get("ear_kn3_lm"), Mapping) and kn3.get("status") in ("ok", "dry_run_synthetic")}):
        summary["asr_ear_kn3_lm_delta_vs_beam8"] = kd
    if "ocr" in tasks_payload and tasks_payload["ocr"].get("read_revision"): summary["ocr_read_revision"] = tasks_payload["ocr"]["read_revision"]
    if "tts" in tasks_payload: summary["tts_models_pareto_dominated_by_shobdo"] = [mk for mk, rec in (tasks_payload["tts"].get("models") or {}).items() if rec.get("pareto_dominated_by_shobdo") is True]
    if "snr" in tasks_payload: summary["snr_clean_to_0db_cer_degradation_pp"] = {mk: rec.get("cer_degradation_clean_to_0db_pp") for mk, rec in (tasks_payload["snr"].get("models") or {}).items()}
    if "sense" in tasks_payload and isinstance(pub := tasks_payload["sense"].get("published_banglat5_reference"), Mapping): summary["sense_size_ratio_vs_banglat5_247m"] = pub.get("size_ratio_vs_shobdo")
    return summary


def build_sota_payload(*, dry_run: bool, seed: int, bootstrap_resamples: int, tasks_requested: Sequence[str], models_dir: Path, provenance_report: Mapping[str, Any], tasks_payload: Mapping[str, Any], elapsed_s: float) -> dict[str, Any]:
    return {"experiment_id": EXPERIMENT_ID, "schema_version": SCHEMA_VERSION, "dry_run": bool(dry_run), "data_provenance": "synthetic_dry_run_not_live_results" if dry_run else "live_measured_head_to_head", "seed": int(seed), "bootstrap_resamples": int(bootstrap_resamples), "tasks_requested": list(tasks_requested), "models_dir": str(models_dir), "elapsed_s": round(float(elapsed_s), 2), "environment": _collect_environment_info(dry_run=dry_run), "provenance": dict(provenance_report), "tasks": dict(tasks_payload), "summary": _summarize_payload(tasks_payload)}


def _validate_paired_block(block: Any, path: str, errors: list[str]) -> None:
    if not isinstance(block, Mapping) or not block:
        errors.append(f"{path}: expected non-empty paired metric dictionary"); return
    for mk, rec in block.items():
        if not isinstance(rec, Mapping): errors.append(f"{path}.{mk}: expected mapping"); continue
        for k in ("diff_mean", "ci_low", "ci_high", "p_value"):
            if not isinstance(rec.get(k), (int, float)) or not math.isfinite(float(rec[k])): errors.append(f"{path}.{mk}.{k}: expected finite number")


def validate_sota_baselines_payload(payload: Mapping[str, Any]) -> list[str]:
    errors = [f"Missing top-level key {k!r}" for k in ("experiment_id", "schema_version", "dry_run", "data_provenance", "seed", "bootstrap_resamples", "tasks_requested", "elapsed_s", "environment", "provenance", "tasks", "summary") if k not in payload]
    if payload.get("experiment_id") != EXPERIMENT_ID: errors.append(f"Unexpected experiment_id {payload.get('experiment_id')!r}")
    if not isinstance(payload.get("dry_run"), bool): errors.append("dry_run must be a boolean")
    if payload.get("dry_run") and payload.get("data_provenance") == "live_measured_head_to_head": errors.append("dry_run=True payload must never claim live_measured_head_to_head provenance")
    try: json.dumps(payload, allow_nan=False)
    except (TypeError, ValueError) as exc: errors.append(f"Strict JSON allow_nan=False check failed: {exc}")
    tasks, req = payload.get("tasks") or {}, payload.get("tasks_requested") or []
    def _chk_split_models(tname: str, req_fields: tuple[str, ...], anchor: str, pkey: str) -> None:
        if not isinstance(t := tasks.get(tname), Mapping) or not isinstance(t.get("splits"), Mapping):
            errors.append(f"tasks.{tname} missing splits mapping"); return
        for sp, rep in t["splits"].items():
            for mk, rec in (rep.get("models") or {}).items():
                if rec.get("status") in ("skipped", "error", "published_reference"): continue
                for fk in req_fields:
                    if fk not in rec: errors.append(f"{tname}.{sp}.{mk} missing field {fk!r}")
                if mk != anchor: _validate_paired_block(rec.get(pkey), f"{tname}.{sp}.{mk}.paired", errors)
            if tname == "asr" and isinstance(kr := rep.get("ear_kn3_lm"), Mapping) and kr.get("status") not in ("skipped", "error"):
                for fk in ("n", "cer_pct", "wer_pct", "exact_pct", "delta_cer_vs_beam8_pp", "delta_wer_vs_beam8_pp", "cpu_1t_rtf", "cpu_1t_ms_per_utt", "disk_mb", "lm_artifact"):
                    if fk not in kr: errors.append(f"asr.{sp}.ear_kn3_lm missing field {fk!r}")
                _validate_paired_block(kr.get("paired_vs_shobdo_beam8"), f"asr.{sp}.ear_kn3_lm.paired", errors)
    if "asr" in req: _chk_split_models("asr", ("n", "cer_pct", "wer_pct", "exact_pct", "cpu_1t_rtf", "cpu_1t_ms_per_utt", "streaming_chunk_ms", "disk_mb", "peak_rss_mb", "param_millions", "license", "is_streaming", "size_ratio_vs_shobdo", "cpu_speedup_vs_shobdo", "pareto_dominated_by_shobdo"), "shobdo_ear_v14_beam8", "paired_vs_shobdo_beam8")
    if "snr" in req:
        if not isinstance(snr := tasks.get("snr"), Mapping) or not isinstance(snr.get("models"), Mapping): errors.append("tasks.snr missing models mapping")
        else:
            for mk, mrec in snr["models"].items():
                lvls = mrec.get("levels") or {}
                for el in ("clean", "20db", "10db", "5db", "0db"):
                    if el not in lvls: errors.append(f"snr.{mk} missing level {el!r}")
                    elif lvls[el].get("status") not in ("skipped", "error"):
                        for fk in ("n", "cer_pct", "wer_pct", "cer_degradation_pp", "wer_degradation_pp"):
                            if fk not in lvls[el]: errors.append(f"snr.{mk}.{el} missing {fk!r}")
    if "ocr" in req: _chk_split_models("ocr", ("n", "cer_pct", "wer_pct", "cpu_1t_ms_per_line", "page_10lines_ms", "disk_mb", "peak_rss_mb", "size_ratio_vs_shobdo", "cpu_speedup_vs_shobdo", "pareto_dominated_by_shobdo"), "shobdo_read_v21_int8", "paired_vs_shobdo_read")
    if "tts" in req:
        if not isinstance(tts := tasks.get("tts"), Mapping) or not isinstance(tts.get("models"), Mapping): errors.append("tasks.tts missing models mapping")
        else:
            for mk, rec in tts["models"].items():
                if rec.get("status") in ("skipped", "error"): continue
                for fk in ("n", "per_pct", "cer_pct", "wer_pct", "cpu_1t_rtf", "disk_mb", "peak_rss_mb", "size_ratio_vs_shobdo", "cpu_speedup_vs_shobdo", "pareto_dominated_by_shobdo"):
                    if fk not in rec: errors.append(f"tts.{mk} missing field {fk!r}")
                if mk != "shobdo_voice_v2_pro_int8": _validate_paired_block(rec.get("paired_vs_shobdo_pro"), f"tts.{mk}.paired", errors)
    if "sense" in req: _chk_split_models("sense", ("n", "cer_pct", "wer_pct", "cpu_1t_ms_per_sent", "disk_mb", "peak_rss_mb", "size_ratio_vs_shobdo", "cpu_speedup_vs_shobdo", "pareto_dominated_by_shobdo"), "shobdo_sense_v2_int8", "paired_vs_shobdo_sense")
    return errors


def _resolve_dry_run_out_dir(out_dir: Path) -> Path:
    try: out_dir.mkdir(parents=True, exist_ok=True); return out_dir
    except PermissionError:
        if out_dir == DEFAULT_OUT_DIR:
            fb = Path(tempfile.gettempdir()) / "shobdo_sota_baselines_dry_run"; fb.mkdir(parents=True, exist_ok=True); return fb
        raise


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    for f, tp, df in (("--models-dir", Path, DEFAULT_MODELS_DIR), ("--out-dir", Path, DEFAULT_OUT_DIR), ("--work-dir", Path, DEFAULT_WORK_DIR), ("--tasks", str, "asr,snr,ocr,tts"), ("--n-asr", int, DEFAULT_N_ASR), ("--n-snr", int, DEFAULT_N_SNR), ("--n-ocr", int, DEFAULT_N_OCR), ("--n-tts", int, DEFAULT_N_TTS), ("--n-sense", int, DEFAULT_N_SENSE), ("--ear-lm-weight", float, DEFAULT_EAR_KN3_LM_WEIGHT), ("--ear-word-bonus", float, DEFAULT_EAR_KN3_WORD_BONUS), ("--ear-char-backoff-weight", float, DEFAULT_EAR_KN3_CHAR_BACKOFF_WEIGHT), ("--seed", int, DEFAULT_SEED), ("--cpu-timing-n", int, DEFAULT_CPU_TIMING_N), ("--cpu-timing-cap-s", float, DEFAULT_CPU_TIMING_CAP_S), ("--bootstrap-resamples", int, DEFAULT_BOOTSTRAP_RESAMPLES)):
        p.add_argument(f, type=tp, default=df)
    p.add_argument("--ear-lm-path", type=Path, default=None); p.add_argument("--include-sense-banglat5", action="store_true"); p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args, t0 = build_parser().parse_args(argv), time.time()
    tasks = parse_tasks_arg(args.tasks)
    if args.include_sense_banglat5 and "sense" not in tasks: tasks.append("sense")
    models_dir = resolve_models_dir(args.models_dir)
    out_dir = _resolve_dry_run_out_dir(args.out_dir) if args.dry_run else args.out_dir
    if not args.dry_run: out_dir.mkdir(parents=True, exist_ok=True)
    prov = verify_sota_provenance(include_sense=("sense" in tasks))
    if args.dry_run:
        payload = run_dry_run_benchmark(models_dir, tasks, seed=args.seed, bootstrap_resamples=args.bootstrap_resamples, provenance_report=prov, ear_lm_path=args.ear_lm_path, ear_lm_weight=args.ear_lm_weight, ear_word_bonus=args.ear_word_bonus, ear_char_backoff_weight=args.ear_char_backoff_weight)
        payload["elapsed_s"] = round(time.time() - t0, 3)
        if (errs := validate_sota_baselines_payload(payload)): raise RuntimeError(f"Dry-run schema validation failed: {errs}")
        out_p = write_strict_json(out_dir / "sota_baselines_v1.json", payload)
        print(f"[sota-bench] DRY-RUN OK in {payload['elapsed_s']}s | tasks={tasks} | wrote {out_p}", flush=True); return 0
    args.work_dir.mkdir(parents=True, exist_ok=True); _ensure_live_packages(tasks); tasks_payload: dict[str, Any] = {}
    asr_splits = _load_asr_splits(args.work_dir, n_per_split=max(int(args.n_asr) if "asr" in tasks else 0, int(args.n_snr) if "snr" in tasks else 0)) if any(t in tasks for t in ("asr", "snr")) else None
    if "asr" in tasks and asr_splits is not None: tasks_payload["asr"] = run_task_1_asr_pareto(models_dir, {k: v[: int(args.n_asr)] for k, v in asr_splits.items()}, cpu_timing_n=args.cpu_timing_n, cpu_timing_cap_s=args.cpu_timing_cap_s, bootstrap_resamples=args.bootstrap_resamples, seed=args.seed, ear_lm_path=args.ear_lm_path, ear_lm_weight=args.ear_lm_weight, ear_word_bonus=args.ear_word_bonus, ear_char_backoff_weight=args.ear_char_backoff_weight)[0]
    if "snr" in tasks and asr_splits is not None: tasks_payload["snr"] = run_task_2_snr_sweep(models_dir, asr_splits.get("subakko_bd_test") or [], n_snr=args.n_snr, noise_type="pink", bootstrap_resamples=args.bootstrap_resamples, seed=args.seed)
    del asr_splits; gc.collect()
    if "ocr" in tasks: tasks_payload["ocr"] = run_task_3_ocr_pareto(models_dir, args.work_dir, n_ocr=args.n_ocr, cpu_timing_n=args.cpu_timing_n, bootstrap_resamples=args.bootstrap_resamples, seed=args.seed)
    if "tts" in tasks: tasks_payload["tts"] = run_task_4_tts_pareto(models_dir, args.work_dir, n_tts=args.n_tts, bootstrap_resamples=args.bootstrap_resamples, seed=args.seed)
    if "sense" in tasks: tasks_payload["sense"] = run_task_5_sense_pareto(models_dir, args.work_dir, n_sense=args.n_sense, cpu_timing_n=args.cpu_timing_n, bootstrap_resamples=args.bootstrap_resamples, seed=args.seed)
    payload = build_sota_payload(dry_run=False, seed=args.seed, bootstrap_resamples=args.bootstrap_resamples, tasks_requested=tasks, models_dir=models_dir, provenance_report=prov, tasks_payload=tasks_payload, elapsed_s=time.time() - t0)
    if (errs := validate_sota_baselines_payload(payload)): raise RuntimeError(f"sota_baselines_v1.json schema validation failed: {errs}")
    out_p = write_strict_json(out_dir / "sota_baselines_v1.json", payload)
    print(f"[sota-bench] LIVE BENCHMARK DONE in {payload['elapsed_s']}s | wrote {out_p}", flush=True); return 0


if __name__ == "__main__":
    raise SystemExit(main())
