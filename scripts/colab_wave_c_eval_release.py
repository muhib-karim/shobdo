"""Colab Wave C (CPU/T4 Full Release Audit): 4-Modality ONNX Verification, Zero-Shot Rambler-Bangla, and Real Cross-Modal (Ear->Sense, Read->Sense) Evaluation."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import gc
import io
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any

REPO_ROOT = Path("/content/shobdo/repo") if Path("/content/shobdo/repo").is_dir() else Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_WORK = Path("/content/shobdo/wave_c_eval")
DEFAULT_OUT = Path("/content/shobdo/out")
DEFAULT_BUNDLES = Path("/content/shobdo/bundles")
DEFAULT_UPLOADED_MODELS = Path("/content/shobdo/models")

MAX_EDGE_FILE_BYTES = 30_000_000
READ_CONF_THRESHOLD = 0.92
WAVE_C_GUARD_CONF_THRESHOLD = 0.60
WAVE_C_GUARD_MAX_EDIT_RATIO = 0.08
WAVE_C_EAR_KN3_LM_FILENAME = "shobdo-ear-kn3-lm.json.gz"
WAVE_C_EAR_KN3_LM_WEIGHT = 0.20
WAVE_C_EAR_KN3_WORD_BONUS = 0.15
WAVE_C_EAR_KN3_CHAR_BACKOFF_WEIGHT = 0.0
WAVE_C_EAR_LM_FILENAME = "shobdo-ear-lm-v1.json"
WAVE_C_EAR_LM_WEIGHT = 0.10
WAVE_C_EAR_WORD_BONUS = 0.20
WAVE_C_READ_SPLIT_KEYS: tuple[str, ...] = (
    "printed_multifont",
    "wild_camera_printed",
    "bengali_ocr_synthetic_test",
)

BUNDLE_TARBALL_ORDER: tuple[str, ...] = (
    "voice_v2_bundle.tar.gz",
    "ear_v1_bundle.tar.gz",
    "read_v1_bundle.tar.gz",
    "sense_v2_bundle.tar.gz",
    "sense_v21_bundle.tar.gz",
)

VOICE_MODEL_SPECS: tuple[tuple[str, str], ...] = (
    ("voice_v2_lite", "shobdo-voice-v2-lite-int8.onnx"),
    ("voice_v2_pro", "shobdo-voice-v2-pro-int8.onnx"),
    ("voice_v01_lite", "shobdo-voice-lite-v0.1.onnx"),
    ("voice_v01_full", "shobdo-voice-v0.1.onnx"),
)

VOICE_SMOKE_PROBES: tuple[str, ...] = (
    "আমি বাংলায় গান গাই, আমি বাংলার গান গাই।",
    "বিজ্ঞান ও প্রযুক্তির উন্নতিতে আজ আমাদের জীবন অনেক সহজ হয়ে গেছে।",
    "বাড়ি থেকে বারি আনতে গিয়ে কাঁটা ফুটে গেল।",
    "আজ সকালে ঢাকা থেকে চট্টগ্রামগামী ট্রেন ঠিক সময়ে ছেড়েছে।",
)

SENSE_SMOKE_PROBES_V1: tuple[tuple[str, str], ...] = (
    ("<bn>", "ami banglay gan gai"),
    ("<mix>", "kal amar office e meeting ache"),
    ("<dialect>", "তোর নাম কিতা?"),
    ("<fix>", "আমি আজ সকালে বারি যাব"),
)

SENSE_SMOKE_PROBES_V2: tuple[tuple[str, str], ...] = (
    ("<roman>", "আমি বাংলায় গান গাই।"),
    ("<norm>", "আজকে খরচ হয়েছে ৳১,২৫০ টাকা।"),
    ("<g2p>", "বিজ্ঞান ও শিক্ষা"),
    ("<en>", "আমি বাংলায় গান গাই।"),
    ("<register>", "তাহারা বিদ্যালয়ে যাইতেছে।"),
    ("<punct>", "আমি কাল ঢাকা যাব তুমি কি যাবে"),
)

_FB_NP = None
_WIN_NP = None


def _ensure_pkgs(need_hf: bool = True, need_raqm: bool = True) -> None:
    if need_raqm and os.name == "posix" and Path("/usr/bin/apt-get").is_file() and os.geteuid() == 0:
        try:
            from PIL import features

            raqm_ok = bool(features.check("raqm"))
        except Exception:
            raqm_ok = False
        if not raqm_ok:
            subprocess.run(["apt-get", "update", "-qq"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(
                ["apt-get", "install", "-y", "-qq", "libraqm-dev", "libharfbuzz-dev", "fonts-noto-core", "fonts-lohit-beng-bengali"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    pkgs = ["onnx", "onnxruntime", "numpy", "sacrebleu", "Pillow"]
    if need_hf:
        pkgs.extend(["huggingface_hub", "pyarrow", "soundfile", "scipy"])
    missing = []
    for p in pkgs:
        mod_name = "PIL" if p == "Pillow" else p
        try:
            __import__(mod_name)
        except ImportError:
            missing.append(p)
    if missing:
        print(f"[wave-c] Installing {missing}...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


def _extract_bundle(tar_path: Path, dst: Path) -> list[Path]:
    """Safely extract flat ONNX/JSON artifacts from a release tarball (rejecting path traversal)."""
    dst.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            raw_name = m.name
            if Path(raw_name).is_absolute() or ".." in Path(raw_name).parts:
                continue
            name = Path(raw_name).name
            if not name or name.startswith("."):
                continue
            with tf.extractfile(m) as fh:
                if fh is not None:
                    target = dst / name
                    target.write_bytes(fh.read())
                    extracted.append(target)
    return extracted


def _copy_model_files(src_dir: Path, dst_dir: Path) -> list[str]:
    copied: list[str] = []
    if not src_dir.is_dir():
        return copied
    dst_dir.mkdir(parents=True, exist_ok=True)
    for p in sorted(src_dir.iterdir()):
        if (
            p.is_file()
            and (p.suffix in (".onnx", ".json") or p.name.endswith(".json.gz"))
            and p.name != "manifest.v2.json"
        ):
            shutil.copy2(p, dst_dir / p.name)
            copied.append(p.name)
    return copied


def resolve_models_dir(
    work_dir: Path,
    *,
    models_dir: Path | None = None,
    bundles_dir: Path | None = None,
    uploaded_models_dir: Path | None = None,
    repo_root: Path = REPO_ROOT,
    include_telemetry_bundles: bool = True,
) -> tuple[Path, dict[str, Any]]:
    """Stage all 4-modality ONNX artifacts with deterministic precedence (explicit > bundles > uploaded > repo)."""
    staged = work_dir / "models"
    staged.mkdir(parents=True, exist_ok=True)
    sources: dict[str, Any] = {
        "web_models_copied": [],
        "telemetry_bundles_extracted": [],
        "uploaded_models_copied": [],
        "bundles_extracted": [],
        "explicit_models_copied": [],
    }

    # 1. Lowest precedence: committed web/models/
    sources["web_models_copied"] = _copy_model_files(repo_root / "web" / "models", staged)

    # 2. Repo-bundled telemetry tarballs (e.g. results/telemetry/voice_v2_bundle.tar.gz)
    if include_telemetry_bundles:
        tdir = repo_root / "results" / "telemetry"
        for bname in BUNDLE_TARBALL_ORDER:
            bp = tdir / bname
            if bp.is_file():
                files = _extract_bundle(bp, staged)
                sources["telemetry_bundles_extracted"].append({"bundle": bname, "files": [f.name for f in files]})

    # 3. Uploaded unpacked models (/content/shobdo/models/)
    up_dir = uploaded_models_dir if uploaded_models_dir is not None else DEFAULT_UPLOADED_MODELS
    if up_dir.is_dir():
        sources["uploaded_models_copied"] = _copy_model_files(up_dir, staged)

    # 4. Uploaded packed release tarballs (/content/shobdo/bundles/*.tar.gz)
    bdir = bundles_dir if bundles_dir is not None else DEFAULT_BUNDLES
    if bdir.is_dir():
        seen_b: set[str] = set()
        for bname in BUNDLE_TARBALL_ORDER:
            bp = bdir / bname
            if bp.is_file():
                seen_b.add(bname)
                files = _extract_bundle(bp, staged)
                sources["bundles_extracted"].append({"bundle": bname, "files": [f.name for f in files]})
        for bp in sorted(bdir.glob("*_bundle.tar.gz")):
            if bp.name not in seen_b and bp.is_file():
                files = _extract_bundle(bp, staged)
                sources["bundles_extracted"].append({"bundle": bp.name, "files": [f.name for f in files]})

    # 5. Highest precedence: explicit --models-dir CLI override
    if models_dir is not None and models_dir.is_dir():
        sources["explicit_models_copied"] = _copy_model_files(models_dir, staged)

    return staged, sources


def verify_rambler_blocklist_integrity(
    eval_rows: list[dict[str, Any]],
    blocklist_path: Path,
    *,
    train_rows: list[dict[str, Any]] | None = None,
    telemetry_dir: Path | None = None,
) -> dict[str, Any]:
    """Verify frozen_blocklist.json integrity, holdout protection coverage, and zero train overlap."""
    from scripts.antileak_global import LeakageError, assert_zero_leakage, canon_text, salted_sha256

    if not blocklist_path.is_file():
        raise FileNotFoundError(f"Missing frozen blocklist: {blocklist_path}")
    raw = blocklist_path.read_text(encoding="utf-8")
    if any("\u0980" <= ch <= "\u09ff" for ch in raw):
        raise ValueError(f"Raw Bengali text leaked into frozen blocklist {blocklist_path}")
    bl = json.loads(raw)
    salt = bl.get("salt", "shobdo-eval-blocklist-v1")
    ram_set = (bl.get("sets") or {}).get("rambler_bangla_dictation") or {}
    bl_hashes = set(ram_set.get("salted_sha256") or [])

    eval_texts: list[str] = []
    for r in eval_rows:
        txt = str(r.get("say") or r.get("ref") or r.get("tgt") or r.get("text") or "").strip()
        if txt:
            eval_texts.append(txt)
    protected = sum(1 for txt in eval_texts if salted_sha256(canon_text(txt), salt=salt) in bl_hashes)

    train_violations = 0
    if train_rows is not None:
        held_for_check = [{"src": t, "tgt": t, "source": "rambler_eval"} for t in eval_texts]
        audit = assert_zero_leakage(train_rows, held_for_check, blocklist_path=blocklist_path)
        train_violations = int(audit.get("violations", 0))

    tel_violations: int | None = None
    if telemetry_dir is not None:
        s2_path = telemetry_dir / "sense_v2.json"
        if s2_path.is_file():
            s2 = json.loads(s2_path.read_text(encoding="utf-8"))
            if "leakage_violations" in s2:
                tel_violations = int(s2["leakage_violations"])
                if tel_violations != 0:
                    raise LeakageError(f"sense_v2.json reports non-zero leakage_violations={tel_violations}")

    return {
        "blocklist_path": str(blocklist_path),
        "blocklist_present": True,
        "blocklist_schema_version": int(bl.get("schema_version", 0)),
        "blocklist_hashes": len(bl_hashes),
        "eval_rows_checked": len(eval_texts),
        "eval_rows_protected_by_blocklist": protected,
        "train_overlap_violations": train_violations,
        "telemetry_leakage_violations": tel_violations if tel_violations is not None else 0,
        "zero_overlap_verified": (train_violations == 0 and (tel_violations in (None, 0)) and len(bl_hashes) >= 158),
    }


def _find_rambler_jsonl(explicit: Path | None, bundles_dir: Path, uploaded_models_dir: Path, repo_root: Path) -> Path | None:
    cands = [
        explicit,
        bundles_dir / "bangla_eval.jsonl",
        uploaded_models_dir / "bangla_eval.jsonl",
        repo_root / "eval" / "bangla_eval.jsonl",
    ]
    for p in cands:
        if p is not None and p.is_file():
            return p
    return None


def eval_rambler_zero_shot(
    models_root: Path,
    rambler_jsonl: Path,
    out_dir: Path,
    *,
    blocklist_path: Path,
    limit: int = 160,
    train_rows: list[dict[str, Any]] | None = None,
    telemetry_dir: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Run strictly zero-shot Rambler-Bangla Greedy + Beam-4 ONNX eval with frozen-blocklist verification."""
    from scripts.eval_sense_rambler import corrupt_dictation_bn, run_onnx_eval, score_lists

    rows = [json.loads(l) for l in rambler_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    bn_rows = [r for r in rows if r.get("lang") == "bn"][: limit // 2]
    mx_rows = [r for r in rows if r.get("lang") == "mixed"][: limit - len(bn_rows)]
    chosen = bn_rows + mx_rows

    blocklist_audit = verify_rambler_blocklist_integrity(
        chosen,
        blocklist_path,
        train_rows=train_rows,
        telemetry_dir=telemetry_dir,
    )

    rng = random.Random(20261205)
    refs = [r["say"].strip() for r in chosen]
    noisy = [corrupt_dictation_bn(ref, rng) for ref in refs]
    before_scores = score_lists(refs, noisy)

    out_dir.mkdir(parents=True, exist_ok=True)
    greedy_p = out_dir / "rambler_eval_v2_greedy.json"
    beam4_p = out_dir / "rambler_eval.json"

    rambler_greedy = run_onnx_eval(models_root, rambler_jsonl, greedy_p, limit=limit, beam_size=1)
    rambler_beam4 = run_onnx_eval(models_root, rambler_jsonl, beam4_p, limit=limit, beam_size=4)

    for payload, dst in ((rambler_greedy, greedy_p), (rambler_beam4, beam4_p)):
        payload["before_exact_pct"] = before_scores["exact_pct"]
        payload["before_chrf2"] = before_scores.get("chrf2")
        payload["mean_latency_ms"] = round(1000.0 * float(payload["elapsed_s"]) / max(int(payload["n"]), 1), 2)
        payload["blocklist_audit"] = blocklist_audit
        dst.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return rambler_greedy, rambler_beam4, blocklist_audit


def _fast_log_mel_16k(pcm16_np):
    """Vectorized NumPy log-mel matching shobdo_ear.frontend.extract_log_mel (exact HTK bank + LOG_FLOOR)."""
    global _FB_NP, _WIN_NP
    import numpy as np
    from shobdo_ear.frontend import HOP, LOG_FLOOR, N_BINS, N_FFT, N_MELS, PREEMPH, SR, WIN, build_hann_window, build_htk_mel_bank

    x = np.asarray(pcm16_np, dtype=np.float32)
    if x.size < WIN:
        return np.zeros((0, N_MELS), dtype=np.float32)
    if _WIN_NP is None:
        _WIN_NP = np.asarray(build_hann_window(WIN), dtype=np.float32)
    if _FB_NP is None:
        fb = np.zeros((N_MELS, N_BINS), dtype=np.float32)
        for m, sparse in enumerate(build_htk_mel_bank(SR, N_FFT, N_MELS)):
            for k, w in sparse:
                fb[m, k] = w
        _FB_NP = fb
    pe = np.empty_like(x)
    pe[0] = x[0]
    pe[1:] = x[1:] - PREEMPH * x[:-1]
    n_frames = 1 + (len(pe) - WIN) // HOP
    idx = np.arange(WIN)[None, :] + (np.arange(n_frames) * HOP)[:, None]
    frames = pe[idx] * _WIN_NP[None, :]
    spec = np.fft.rfft(frames, n=N_FFT, axis=-1)
    power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
    return np.log(np.maximum(power @ _FB_NP.T, LOG_FLOOR)).astype(np.float32)


def _decode_audio_16k(aud_bytes: bytes, max_sec: float = 16.0):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    wav, sr = sf.read(io.BytesIO(aud_bytes), dtype="float64", always_2d=True)
    wav = wav.mean(axis=1) if wav.shape[1] > 1 else wav[:, 0]
    if sr != 16000:
        g = math.gcd(sr, 16000)
        wav = resample_poly(wav, 16000 // g, sr // g)
    dur = len(wav) / 16000.0
    if dur < 0.7 or dur > max_sec:
        return None, 0.0
    peak = float(np.abs(wav).max()) if wav.size else 0.0
    if peak < 1e-4:
        return None, 0.0
    return (0.95 * wav / peak).astype(np.float32), dur


def _stream_ear_log_probs_fast(ear_engine: Any, pcm16_np) -> tuple[list[list[float]], float]:
    """Run EarONNX in true 320 ms causal chunks using vectorized HTK log-mel parity; returns (active_log_probs, wall_ms)."""
    import numpy as np
    from shobdo_ear.frontend import LOG_FLOOR

    mel = _fast_log_mel_16k(pcm16_np)
    if len(mel) == 0:
        return [], 0.0
    log_floor = math.log(LOG_FLOOR)
    if (m_mean := ear_engine.meta.get("mel_mean")) and (m_inv := ear_engine.meta.get("mel_inv_std")):
        mean_v = np.asarray(m_mean, dtype=np.float32)
        inv_v = np.asarray(m_inv, dtype=np.float32)
        mel = (mel - mean_v[None, :]) * inv_v[None, :]
        pad_vec = ((log_floor - mean_v) * inv_v).astype(np.float32)
    else:
        pad_vec = np.full((mel.shape[1],), log_floor, dtype=np.float32)

    chunk_frames = int(ear_engine.meta.get("chunk_mel_frames", 32))
    caches = ear_engine.reset_caches()
    lp_rows: list[list[float]] = []
    raw_len = len(mel)
    out_index = {name: idx for idx, name in enumerate(getattr(ear_engine, "_output_names", ()))}
    lp_idx = out_index.get("log_probs", 0)
    t0 = time.perf_counter()
    for st in range(0, raw_len, chunk_frames):
        chunk = mel[st : st + chunk_frames]
        if len(chunk) < chunk_frames:
            pad_n = chunk_frames - len(chunk)
            chunk = np.concatenate((chunk, np.broadcast_to(pad_vec[None, :], (pad_n, mel.shape[1]))), axis=0)
        outs = ear_engine.session.run(None, {"mel": chunk[None, :, :], **caches})
        caches = {k: outs[out_index.get(f"next_{k}", i + 1)] for i, k in enumerate(ear_engine._cache_names)}
        lp_rows.extend(outs[lp_idx][0].tolist())
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return lp_rows[: max(raw_len // 8, 1)], wall_ms


def _transcribe_ear_streaming_fast(ear_engine: Any, pcm16_np) -> tuple[str, float]:
    """Run EarONNX in true 320 ms causal chunks using vectorized HTK log-mel parity; returns (transcript, wall_ms)."""
    from shobdo_ear.frontend import ctc_prefix_beam_decode

    active_lp, wall_ms = _stream_ear_log_probs_fast(ear_engine, pcm16_np)
    if not active_lp:
        return "", 0.0
    blank_id = int(getattr(ear_engine, "blank_id", 0))
    return ctc_prefix_beam_decode(active_lp, ear_engine.pieces, beam_size=8, blank_id=blank_id), wall_ms


def evaluate_guarded_repair_chain(
    refs: list[str],
    raw_hyps: list[str],
    repaired_hyps: list[str],
    confidences: list[float | None],
    *,
    guard: Any | None = None,
    modality: str = "asr",
) -> dict[str, Any]:
    """Evaluate CalibratedRepairGuard over (ref, raw, candidate_rewrite, confidence) tuples.

    Returns strictly additive Wave C fields (guarded_cer_pct, guarded_wer_pct,
    guarded_routed, guarded_bypassed, guarded_abstained, ...).
    """
    from scripts.eval_sense_rambler import score_lists
    from shobdo.pipeline import CalibratedRepairGuard

    if guard is None:
        if modality == "ocr":
            guard = CalibratedRepairGuard.for_ocr(
                conf_threshold=WAVE_C_GUARD_CONF_THRESHOLD,
                max_edit_ratio=WAVE_C_GUARD_MAX_EDIT_RATIO,
            )
        else:
            guard = CalibratedRepairGuard.for_asr(
                conf_threshold=WAVE_C_GUARD_CONF_THRESHOLD,
                max_edit_ratio=WAVE_C_GUARD_MAX_EDIT_RATIO,
            )

    guarded_hyps: list[str] = []
    routed_cnt = 0
    bypassed_cnt = 0
    accepted_cnt = 0
    abstained_cnt = 0
    rejection_reasons: Counter[str] = Counter()

    for raw_txt, cand_txt, conf in zip(raw_hyps, repaired_hyps, confidences):
        dec = guard.repair(raw_txt, lambda _t, _c=cand_txt: _c, confidence=conf)
        guarded_hyps.append(dec.text)
        if dec.bypassed:
            bypassed_cnt += 1
        else:
            routed_cnt += 1
            if dec.accepted:
                accepted_cnt += 1
            else:
                abstained_cnt += 1
                rejection_reasons[dec.reason] += 1

    raw_scores = score_lists(refs, raw_hyps)
    guarded_scores = score_lists(refs, guarded_hyps)
    return {
        "guarded_cer_pct": guarded_scores["cer_pct"],
        "guarded_wer_pct": guarded_scores["wer_pct"],
        "guarded_exact_pct": guarded_scores["exact_pct"],
        "guarded_delta_cer_pct": round(guarded_scores["cer_pct"] - raw_scores["cer_pct"], 2),
        "guarded_delta_wer_pct": round(guarded_scores["wer_pct"] - raw_scores["wer_pct"], 2),
        "guarded_routed": routed_cnt,
        "guarded_bypassed": bypassed_cnt,
        "guarded_accepted": accepted_cnt,
        "guarded_abstained": abstained_cnt,
        "guarded_conf_threshold": float(guard.conf_threshold),
        "guarded_max_edit_ratio": float(guard.max_edit_ratio),
        "guarded_rejection_reasons": dict(sorted(rejection_reasons.items())),
    }


def _load_optional_ear_lm(models_root: Path) -> tuple[Any | None, str | None, int]:
    """Load optional Ear LM from staged models_root, preferring shobdo-ear-kn3-lm.json.gz with fallback to bigram v1."""
    root = Path(models_root)
    lm_path: Path | None = None
    for fname in (WAVE_C_EAR_KN3_LM_FILENAME, WAVE_C_EAR_LM_FILENAME):
        cand = root / fname
        if cand.is_file():
            lm_path = cand
            break
    if lm_path is None:
        return None, None, 0
    from shobdo.ear import load_ear_lm

    lm = load_ear_lm(lm_path)
    return lm, lm_path.name, int(lm_path.stat().st_size)


def evaluate_ear_nbest_lm_rescoring(
    refs: list[str],
    nbest_lists: list[list[tuple[str, float]]],
    lm: Any | None,
    *,
    lm_source: str | None = None,
    lm_bytes: int = 0,
    lm_weight: float | None = None,
    word_bonus: float | None = None,
    char_backoff_weight: float | None = None,
) -> dict[str, Any]:
    """Optionally compute Beam-8 N-best LM rescoring via KN3 (lw=0.20, wb=0.15, cw=0.0) or CompactBigramLM fallback."""
    if lm is None:
        return {}
    from scripts.eval_sense_rambler import score_lists
    from shobdo.kn_lm import ModifiedKneserNeyLM, rescore_ctc_nbest_with_kn_lm
    from shobdo_ear.lm_rescore import rescore_ctc_beam_hypotheses

    is_kn3 = isinstance(lm, ModifiedKneserNeyLM)
    eff_lw = float(
        (WAVE_C_EAR_KN3_LM_WEIGHT if is_kn3 else WAVE_C_EAR_LM_WEIGHT)
        if lm_weight is None
        else lm_weight
    )
    eff_wb = float(
        (WAVE_C_EAR_KN3_WORD_BONUS if is_kn3 else WAVE_C_EAR_WORD_BONUS)
        if word_bonus is None
        else word_bonus
    )
    eff_cw = float(
        WAVE_C_EAR_KN3_CHAR_BACKOFF_WEIGHT
        if char_backoff_weight is None
        else char_backoff_weight
    )

    beam_hyps: list[str] = []
    lm_hyps: list[str] = []
    for nb_pairs in nbest_lists:
        base_hyp = nb_pairs[0][0] if nb_pairs else ""
        beam_hyps.append(base_hyp)
        if nb_pairs:
            if is_kn3:
                rescored = rescore_ctc_nbest_with_kn_lm(
                    nb_pairs,
                    lm,
                    lm_weight=eff_lw,
                    word_bonus=eff_wb,
                    char_backoff_weight=eff_cw,
                )
            else:
                rescored = rescore_ctc_beam_hypotheses(
                    nb_pairs,
                    lm,
                    lm_weight=eff_lw,
                    word_bonus=eff_wb,
                )
            lm_hyps.append(rescored[0]["text"] if rescored else base_hyp)
        else:
            lm_hyps.append("")

    beam_scores = score_lists(refs, beam_hyps)
    lm_scores = score_lists(refs, lm_hyps)
    if int(lm_bytes) > 0:
        eff_bytes = int(lm_bytes)
    elif hasattr(lm, "to_gzip_bytes"):
        eff_bytes = len(lm.to_gzip_bytes())
    elif hasattr(lm, "to_json_bytes"):
        eff_bytes = len(lm.to_json_bytes())
    else:
        eff_bytes = 0
    default_src = WAVE_C_EAR_KN3_LM_FILENAME if is_kn3 else WAVE_C_EAR_LM_FILENAME
    res: dict[str, Any] = {
        "beam8_lm_cer_pct": lm_scores["cer_pct"],
        "beam8_lm_wer_pct": lm_scores["wer_pct"],
        "beam8_lm_exact_pct": lm_scores["exact_pct"],
        "beam8_lm_delta_cer_pct": round(lm_scores["cer_pct"] - beam_scores["cer_pct"], 2),
        "beam8_lm_delta_wer_pct": round(lm_scores["wer_pct"] - beam_scores["wer_pct"], 2),
        "lm_source": str(lm_source or default_src),
        "lm_kind": "kn3" if is_kn3 else "bigram",
        "lm_bytes": eff_bytes,
        "lm_weight": eff_lw,
        "word_bonus": eff_wb,
    }
    if is_kn3:
        res["char_backoff_weight"] = eff_cw
    return res


def _load_heldout_ear_splits(n_per_split: int = 150) -> dict[str, list[dict[str, Any]]]:
    """Load real held-out SUBAK.KO (bn-BD, excluding YouTube) + google/fleurs (bn_in) test audio."""
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow as pa
    import pyarrow.parquet as pq
    from scripts.antileak_global import assert_registered_source
    from shobdo_ear.vocab import normalize_transcript_nfc
    from shobdo_voice.ingest import is_allowed_subak_row

    assert_registered_source("SUST-CSE-Speech/SUBAK.KO")
    assert_registered_source("google/fleurs")

    splits: dict[str, list[dict[str, Any]]] = {"subakko_bd_test": [], "fleurs_bn_test": []}

    # 1. SUST-CSE-Speech/SUBAK.KO held-out test split (exclude YT rows)
    api = HfApi()
    sub_files = sorted(
        f for f in api.list_repo_files("SUST-CSE-Speech/SUBAK.KO", repo_type="dataset")
        if f.startswith("data/") and "/test-" in f and f.endswith(".parquet")
    )
    for rel in sub_files[:2]:
        if len(splits["subakko_bd_test"]) >= n_per_split:
            break
        lp = Path(hf_hub_download("SUST-CSE-Speech/SUBAK.KO", rel, repo_type="dataset"))
        tbl = pq.read_table(lp)
        for idx, row in enumerate(tbl.to_pylist()):
            if len(splits["subakko_bd_test"]) >= n_per_split:
                break
            if not is_allowed_subak_row({"path": row.get("file_path", ""), "id": str(idx)}):
                continue
            txt = normalize_transcript_nfc(str(row.get("transcription") or row.get("text") or ""))
            aud = row.get("audio")
            if not txt or len(txt) < 4 or not isinstance(aud, dict) or not aud.get("bytes"):
                continue
            pcm, dur = _decode_audio_16k(aud["bytes"], max_sec=14.0)
            if pcm is not None:
                splits["subakko_bd_test"].append({"pcm": pcm, "dur": dur, "ref": txt})
        del tbl
        pa.default_memory_pool().release_unused()
        gc.collect()

    # 2. google/fleurs bn_in held-out test split
    fl_pq = Path(hf_hub_download("google/fleurs", "bn_in/test/0000.parquet", repo_type="dataset", revision="refs/convert/parquet"))
    tbl = pq.read_table(fl_pq)
    cols = set(tbl.column_names)
    txt_col = "transcription" if "transcription" in cols else ("raw_transcription" if "raw_transcription" in cols else "text")
    for row in tbl.to_pylist():
        if len(splits["fleurs_bn_test"]) >= n_per_split:
            break
        txt = normalize_transcript_nfc(str(row.get(txt_col) or ""))
        aud = row.get("audio")
        if not txt or not isinstance(aud, dict) or not aud.get("bytes"):
            continue
        pcm, dur = _decode_audio_16k(aud["bytes"], max_sec=16.0)
        if pcm is not None:
            splits["fleurs_bn_test"].append({"pcm": pcm, "dur": dur, "ref": txt})
    del tbl
    pa.default_memory_pool().release_unused()
    gc.collect()
    return splits


def eval_cross_modal_ear_to_sense(
    models_root: Path,
    *,
    n_per_split: int = 150,
    threads: int = 2,
) -> dict[str, Any]:
    """Real end-to-end EarONNX -> route_to_sense_mode() -> SenseONNX (<fix>/<mix>) + CalibratedRepairGuard + optional LM."""
    from scripts.eval_sense_rambler import score_lists
    from shobdo import EarONNX, SenseONNX
    from shobdo.pipeline import CalibratedRepairGuard
    from shobdo_ear import route_to_sense_mode
    from shobdo_ear.decode import ctc_confidence_metrics
    from shobdo_ear.frontend import ctc_prefix_beam_decode
    from shobdo_ear.lm_rescore import ctc_prefix_beam_with_lm

    ear_onnx = models_root / "shobdo-ear-fc22-int8.onnx"
    sense_meta = models_root / "shobdo-sense-meta.json"
    if not ear_onnx.is_file() or not sense_meta.is_file():
        return {}

    ear = EarONNX(ear_onnx, threads=threads)
    sense = SenseONNX(models_root, threads=threads)
    ear_guard = CalibratedRepairGuard.for_asr(
        conf_threshold=WAVE_C_GUARD_CONF_THRESHOLD,
        max_edit_ratio=WAVE_C_GUARD_MAX_EDIT_RATIO,
    )
    ear_lm, ear_lm_source, ear_lm_bytes = _load_optional_ear_lm(models_root)
    splits = _load_heldout_ear_splits(n_per_split=n_per_split)
    blank_id = int(getattr(ear, "blank_id", 0))

    out: dict[str, Any] = {}
    for split_k, items in splits.items():
        if not items:
            continue
        refs: list[str] = []
        raw_h: list[str] = []
        fix_h: list[str] = []
        calib_confs: list[float] = []
        nbest_lists: list[list[tuple[str, float]]] = []
        examples: list[dict[str, Any]] = []
        route_counts: Counter[str] = Counter()
        ear_ms_tot = sense_ms_tot = audio_s_tot = 0.0

        for it in items:
            active_lp, ear_ms = _stream_ear_log_probs_fast(ear, it["pcm"])
            cm = ctc_confidence_metrics(active_lp, blank_id=blank_id)
            calib_conf = float(cm["calibrated_confidence"])
            if ear_lm is not None:
                nbest = ctc_prefix_beam_with_lm(
                    active_lp,
                    ear.pieces,
                    blank_id=blank_id,
                    beam_size=8,
                    lm=None,
                    lm_weight=0.0,
                    word_bonus=0.0,
                    return_nbest=True,
                )
                hyp = nbest[0]["text"] if nbest else ""
                nbest_lists.append([(str(h["text"]), float(h["acoustic_score"])) for h in nbest])
            else:
                hyp = ctc_prefix_beam_decode(active_lp, ear.pieces, beam_size=8, blank_id=blank_id)

            mode = route_to_sense_mode(hyp)
            route_counts[mode] += 1
            t_s0 = time.perf_counter()
            repaired = sense.run(hyp, mode=mode, max_new_tokens=96, beam_size=1) if hyp.strip() else hyp
            sense_ms = (time.perf_counter() - t_s0) * 1000.0

            refs.append(it["ref"])
            raw_h.append(hyp)
            fix_h.append(repaired)
            calib_confs.append(calib_conf)
            ear_ms_tot += ear_ms
            sense_ms_tot += sense_ms
            audio_s_tot += float(it["dur"])
            if len(examples) < 8:
                examples.append({"ref": it["ref"], "ear_raw": hyp, "routed_mode": mode, "sense_fixed": repaired})

        before = score_lists(refs, raw_h)
        after = score_lists(refs, fix_h)
        guard_metrics = evaluate_guarded_repair_chain(
            refs,
            raw_h,
            fix_h,
            calib_confs,
            guard=ear_guard,
            modality="asr",
        )
        lm_metrics = evaluate_ear_nbest_lm_rescoring(
            refs,
            nbest_lists,
            ear_lm,
            lm_source=ear_lm_source,
            lm_bytes=ear_lm_bytes,
        )
        n = max(len(items), 1)
        out[split_k] = {
            "before": before,
            "after_sense_fix": after,
            "delta_cer_pct": round(after["cer_pct"] - before["cer_pct"], 2),
            "delta_wer_pct": round(after["wer_pct"] - before["wer_pct"], 2),
            "route_mode_counts": dict(route_counts),
            "ear_ms_per_utt": round(ear_ms_tot / n, 2),
            "sense_ms_per_utt": round(sense_ms_tot / n, 2),
            "combined_ms_per_utt": round((ear_ms_tot + sense_ms_tot) / n, 2),
            "ear_rtf": round((ear_ms_tot / 1000.0) / max(audio_s_tot, 1e-6), 4),
            "combined_rtf": round(((ear_ms_tot + sense_ms_tot) / 1000.0) / max(audio_s_tot, 1e-6), 4),
            "total_audio_s": round(audio_s_tot, 2),
            **guard_metrics,
            **lm_metrics,
            "examples": examples,
        }
        lm_note = (
            f" | LM WER {lm_metrics['beam8_lm_wer_pct']}% (CER {lm_metrics['beam8_lm_cer_pct']}%)"
            if lm_metrics
            else ""
        )
        print(
            f"[wave-c] Ear->Sense {split_k} (n={len(items)}): WER {before['wer_pct']}% -> {after['wer_pct']}% "
            f"(guarded={guard_metrics['guarded_wer_pct']}%) | "
            f"CER {before['cer_pct']}% -> {after['cer_pct']}% (guarded={guard_metrics['guarded_cer_pct']}%){lm_note} | "
            f"combined={out[split_k]['combined_ms_per_utt']}ms/utt",
            flush=True,
        )
    return out


def _load_heldout_read_splits(work_dir: Path, n_per_split: int = 200) -> dict[str, list[tuple[Any, str]]]:
    """Load held-out bengali-ocr-synthetic test lines + rendered multi-font printed + wild_camera_printed splits."""
    from huggingface_hub import hf_hub_download, snapshot_download
    from PIL import Image
    import pyarrow.parquet as pq
    from scripts.antileak_global import assert_registered_source
    from scripts.autoresearch_read_v21 import DEFAULT_WILD_SPLIT_SEED, build_wild_camera_printed_split
    from shobdo_read.synth import assert_raqm_available, fetch_ofl_bengali_fonts, render_bangla_line_pil
    from shobdo_read.vocab import normalize_ocr_nfc

    assert_registered_source("rifathridoy/bengali-ocr-synthetic")
    assert_registered_source("aplycaebous/BanglaTLit")
    assert_registered_source("zmsali/bangla-dialect-normalization")

    splits: dict[str, list[tuple[Any, str]]] = {
        "printed_multifont": [],
        "wild_camera_printed": [],
        "bengali_ocr_synthetic_test": [],
    }

    # 1. rifathridoy/bengali-ocr-synthetic held-out test split (CC-BY-4.0)
    syn_te_p = Path(hf_hub_download("rifathridoy/bengali-ocr-synthetic", "data/test-00000-of-00001.parquet", repo_type="dataset"))
    tbl = pq.read_table(syn_te_p, columns=["image", "text"])
    for img_c, txt in zip(tbl.column("image").to_pylist(), tbl.column("text").to_pylist()):
        if len(splits["bengali_ocr_synthetic_test"]) >= n_per_split:
            break
        t = normalize_ocr_nfc(str(txt or ""))
        if not (2 <= len(t) <= 80):
            continue
        raw_b = img_c.get("bytes") if isinstance(img_c, dict) else (img_c if isinstance(img_c, (bytes, bytearray)) else None)
        if not raw_b:
            continue
        im = Image.open(io.BytesIO(raw_b)).convert("RGB")
        if im.width >= 16 and im.height >= 12:
            splits["bengali_ocr_synthetic_test"].append((im, t))
    del tbl

    # 2. Multi-font printed + deterministic Wild Camera Printed stress test lines
    try:
        assert_raqm_available()
        fonts = fetch_ofl_bengali_fonts(work_dir / "ofl_fonts")
        if fonts:
            tlit_dir = Path(snapshot_download("aplycaebous/BanglaTLit", repo_type="dataset", local_dir=str(work_dir / "tlit")))
            vash_dir = Path(snapshot_download("zmsali/bangla-dialect-normalization", repo_type="dataset", local_dir=str(work_dir / "vash")))
            te_texts: list[str] = []
            with (tlit_dir / "BanglaTLiT_test.csv").open(encoding="utf-8", errors="replace") as fh:
                for row in csv.DictReader(fh):
                    t = normalize_ocr_nfc(row.get("text_bengali", ""))
                    if 6 <= len(t) <= 68:
                        te_texts.append(t)
            for l in (vash_dir / "test.jsonl").read_text(encoding="utf-8").splitlines():
                if not l.strip():
                    continue
                t = normalize_ocr_nfc(json.loads(l).get("standard_bangla", ""))
                if 6 <= len(t) <= 68:
                    te_texts.append(t)
            te_texts = list(dict.fromkeys(te_texts))
            start_off = 400 if len(te_texts) >= 400 + n_per_split else 0
            eval_rng = random.Random(20261206)
            for i in range(min(n_per_split, max(0, len(te_texts) - start_off))):
                im, lbl = render_bangla_line_pil(
                    te_texts[start_off + i],
                    fonts[i % len(fonts)],
                    eval_rng,
                    target_h=48,
                    max_w=640,
                    augment=True,
                )
                splits["printed_multifont"].append((im, lbl))
            if splits["printed_multifont"]:
                splits["wild_camera_printed"] = build_wild_camera_printed_split(
                    splits["printed_multifont"],
                    n=min(n_per_split, len(splits["printed_multifont"])),
                    seed=DEFAULT_WILD_SPLIT_SEED,
                )
    except Exception as exc:
        print(f"[wave-c] Multi-font rendering skipped: {exc}", flush=True)

    return splits


def _recognize_read_line_fast(read_engine: Any, img: Any) -> tuple[str, float, float, float]:
    """Run ReadONNX recognizer on a PIL line image; returns (hyp, mean_conf, calibrated_conf, wall_ms)."""
    import numpy as np
    from shobdo_ear.decode import ctc_confidence_metrics
    from shobdo_read.vocab import ctc_decode_with_conf

    im = img.convert("RGB")
    max_w = int((getattr(read_engine, "meta", None) or {}).get("max_w", 640))
    w = max(16, min(max_w, int(round(im.width * (48.0 / max(im.height, 1))))))
    w = ((w + 3) // 4) * 4
    arr = (np.asarray(im.resize((w, 48)), dtype=np.float32) / 255.0 - 0.5) / 0.5
    x = np.transpose(arr, (2, 0, 1))[None].astype(np.float32)

    t_r0 = time.perf_counter()
    lp = read_engine.rec.run(None, {"line_img": x})[0][0]
    read_ms = (time.perf_counter() - t_r0) * 1000.0
    ids = lp.argmax(axis=-1).tolist()
    probs = np.exp(lp.max(axis=-1)).tolist()
    hyp, conf = ctc_decode_with_conf(list(zip(ids, probs)))
    cm = ctc_confidence_metrics(lp, blank_id=0)
    return hyp, float(conf), float(cm["calibrated_confidence"]), read_ms


def eval_cross_modal_read_to_sense(
    models_root: Path,
    work_dir: Path,
    *,
    n_per_split: int = 200,
    conf_threshold: float = READ_CONF_THRESHOLD,
    threads: int = 2,
) -> dict[str, Any]:
    """Real end-to-end ReadONNX -> confidence-gated (<0.92) SenseONNX <fix> + CalibratedRepairGuard on held-out OCR lines."""
    from scripts.eval_sense_rambler import score_lists
    from shobdo import ReadONNX, SenseONNX
    from shobdo.pipeline import CalibratedRepairGuard
    from shobdo_read.postprocess import should_route_to_sense_fix
    from shobdo_read.vocab import normalize_ocr_nfc

    rec_onnx = models_root / "shobdo-read-rec-int8.onnx"
    sense_meta = models_root / "shobdo-sense-meta.json"
    if not rec_onnx.is_file() or not sense_meta.is_file():
        return {}

    read_engine = ReadONNX(models_root, threads=threads)
    sense = SenseONNX(models_root, threads=threads)
    read_guard = CalibratedRepairGuard.for_ocr(
        conf_threshold=WAVE_C_GUARD_CONF_THRESHOLD,
        max_edit_ratio=WAVE_C_GUARD_MAX_EDIT_RATIO,
    )
    splits = _load_heldout_read_splits(work_dir, n_per_split=n_per_split)

    out: dict[str, Any] = {}
    for split_k, items in splits.items():
        if not items:
            continue
        refs: list[str] = []
        raw_h: list[str] = []
        fix_h: list[str] = []
        guard_cands: list[str] = []
        confs: list[float] = []
        calib_confs: list[float] = []
        examples: list[dict[str, Any]] = []
        routed_cnt = bypassed_cnt = 0
        read_ms_tot = sense_ms_tot = 0.0

        for img, ref in items:
            hyp, conf, calib_conf, read_ms = _recognize_read_line_fast(read_engine, img)

            routed = bool(hyp.strip()) and should_route_to_sense_fix(hyp, conf, threshold=conf_threshold)
            if routed:
                t_s0 = time.perf_counter()
                repaired = sense.run(hyp, mode="<fix>", max_new_tokens=96, beam_size=1)
                sense_ms = (time.perf_counter() - t_s0) * 1000.0
                routed_cnt += 1
            else:
                repaired = hyp
                sense_ms = 0.0
                bypassed_cnt += 1

            if read_guard.should_route(hyp, confidence=calib_conf):
                guard_cand = repaired if routed else sense.run(hyp, mode="<fix>", max_new_tokens=96, beam_size=1)
            else:
                guard_cand = hyp

            ref_n = normalize_ocr_nfc(ref)
            refs.append(ref_n)
            raw_h.append(hyp)
            fix_h.append(repaired)
            guard_cands.append(guard_cand)
            confs.append(float(conf))
            calib_confs.append(float(calib_conf))
            read_ms_tot += read_ms
            sense_ms_tot += sense_ms
            if len(examples) < 8:
                examples.append({"ref": ref_n, "read_raw": hyp, "conf": round(float(conf), 4), "routed": routed, "sense_fixed": repaired})

        before = score_lists(refs, raw_h)
        after = score_lists(refs, fix_h)
        guard_metrics = evaluate_guarded_repair_chain(
            refs,
            raw_h,
            guard_cands,
            calib_confs,
            guard=read_guard,
            modality="ocr",
        )
        n = max(len(items), 1)
        out[split_k] = {
            "before": before,
            "after_sense_fix": after,
            "delta_cer_pct": round(after["cer_pct"] - before["cer_pct"], 2),
            "delta_wer_pct": round(after["wer_pct"] - before["wer_pct"], 2),
            "conf_threshold": float(conf_threshold),
            "mean_conf": round(statistics.mean(confs), 4) if confs else 0.0,
            "routed_count": routed_cnt,
            "bypassed_count": bypassed_cnt,
            "bypass_rate_pct": round(100.0 * bypassed_cnt / n, 2),
            "read_ms_per_line": round(read_ms_tot / n, 2),
            "sense_ms_per_routed_line": round(sense_ms_tot / max(routed_cnt, 1), 2) if routed_cnt else 0.0,
            "total_ms_per_line": round((read_ms_tot + sense_ms_tot) / n, 2),
            **guard_metrics,
            "examples": examples,
        }
        print(
            f"[wave-c] Read->Sense {split_k} (n={len(items)}): CER {before['cer_pct']}% -> {after['cer_pct']}% "
            f"(guarded={guard_metrics['guarded_cer_pct']}%, bypass={out[split_k]['bypass_rate_pct']}%) | "
            f"total={out[split_k]['total_ms_per_line']}ms/line",
            flush=True,
        )
    return out


class _CountingDecoderProxy:
    def __init__(self, session: Any, eos_id: int) -> None:
        self._session, self._eos_id = session, eos_id
        self.generated_tokens = 0

    def reset(self) -> None:
        self.generated_tokens = 0

    def get_inputs(self) -> Any:
        return self._session.get_inputs()

    def run(self, output_names: Any, input_feed: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        import numpy as np

        outs = self._session.run(output_names, input_feed, *args, **kwargs)
        self.generated_tokens += int(int(np.argmax(outs[0][0])) != self._eos_id)
        return outs


def audit_onnx_directory(models_root: Path) -> dict[str, Any]:
    """Inspect every *.onnx artifact in models_root for <30 MB size cap and 0 ConvInteger."""
    import onnx

    files_report: dict[str, Any] = {}
    for p in sorted(models_root.glob("*.onnx")):
        sz = p.stat().st_size
        g = onnx.load(str(p))
        op_types = [n.op_type for n in g.graph.node]
        node_names = [n.name for n in g.graph.node]
        files_report[p.name] = {
            "size_bytes": sz,
            "size_mb": round(sz / 1e6, 2),
            "under_30mb": sz < MAX_EDGE_FILE_BYTES,
            "op_count": len(op_types),
            "conv_integer_count": sum(1 for op in op_types if op == "ConvInteger"),
            "matmul_nbits_count": sum(1 for op in op_types if op == "MatMulNBits"),
            "sgm_node_count": sum(1 for nm in node_names if "sgm" in nm.lower()),
        }
    max_b = max((v["size_bytes"] for v in files_report.values()), default=0)
    tot_ci = sum(v["conv_integer_count"] for v in files_report.values())
    return {
        "files": files_report,
        "file_count": len(files_report),
        "max_file_bytes": max_b,
        "max_file_mb": round(max_b / 1e6, 2),
        "all_files_under_30mb": bool(files_report) and all(v["under_30mb"] for v in files_report.values()),
        "total_conv_integer": tot_ci,
        "zero_conv_integer": tot_ci == 0,
    }


def eval_four_modality_smoke_latency(models_root: Path, *, repeats: int = 2) -> dict[str, Any]:
    """Run 1-thread CPU ONNX Runtime smoke & latency matrix across Voice, Sense, Ear, and Read."""
    import numpy as np
    from PIL import Image
    from shobdo import EarONNX, ReadONNX, SenseONNX, VoiceONNX
    from shobdo_ear import EarConfig

    onnx_audit = audit_onnx_directory(models_root)

    # 1. VoiceONNX (v2 Lite & Pro, plus v0.1 fallback if present): strictly 1-thread CPU
    voice_matrix: dict[str, Any] = {}
    for label, fname in VOICE_MODEL_SPECS:
        vp = models_root / fname
        if not vp.is_file() or not vp.with_suffix(".json").is_file():
            continue
        engine = VoiceONNX(vp, threads=1)
        voices = list(engine.meta.get("voices") or ["female"])
        primary_voice = "in_female" if "in_female" in voices else voices[0]
        # Verify every declared speaker synthesizes finite audio
        voices_ok: dict[str, bool] = {}
        for spk in voices:
            pcm0, sr0 = engine.speak(VOICE_SMOKE_PROBES[0], voice=spk)
            voices_ok[spk] = bool(len(pcm0) > 0 and sr0 > 0 and np.isfinite(pcm0).all())
        lats: list[float] = []
        audio_s = wall_s = 0.0
        for _ in range(max(1, repeats)):
            for txt in VOICE_SMOKE_PROBES:
                t0 = time.perf_counter()
                pcm, sr = engine.speak(txt, voice=primary_voice)
                dt = time.perf_counter() - t0
                lats.append(dt * 1000.0)
                wall_s += dt
                audio_s += len(pcm) / float(sr)
        voice_matrix[label] = {
            "file": fname,
            "size_mb": round(vp.stat().st_size / 1e6, 2),
            "symbol_schema": engine.symbol_schema,
            "voices_verified": voices_ok,
            "cpu_1t_rtf_x": round(audio_s / max(wall_s, 1e-9), 2),
            "cpu_1t_inv_rtf": round(wall_s / max(audio_s, 1e-9), 4),
            "mean_latency_ms": round(statistics.mean(lats), 2),
            "smoke_ok": all(voices_ok.values()),
        }

    # 2. SenseONNX: 1-thread CPU tokens/sec & multi-mode smoke
    sense_report: dict[str, Any] = {"smoke_ok": False}
    if (models_root / "shobdo-sense-meta.json").is_file():
        s_eng = SenseONNX(models_root, threads=1)
        proxy = _CountingDecoderProxy(s_eng.dec, eos_id=int(s_eng.meta["config"]["eos_id"]))
        s_eng.dec = proxy
        probes = SENSE_SMOKE_PROBES_V1 + (SENSE_SMOKE_PROBES_V2 if s_eng.frontend_schema >= 2 else ())
        # Warmup
        s_eng.run(probes[0][1], mode=probes[0][0], max_new_tokens=64)
        per_mode: dict[str, list[float]] = {m: [] for m, _ in probes}
        outputs: dict[str, str] = {}
        wall_s = 0.0
        toks = 0
        for _ in range(max(1, repeats)):
            for mode, txt in probes:
                proxy.reset()
                t0 = time.perf_counter()
                out_txt = s_eng.run(txt, mode=mode, max_new_tokens=64)
                dt = time.perf_counter() - t0
                outputs[mode] = out_txt
                per_mode[mode].append(dt * 1000.0)
                wall_s += dt
                toks += max(proxy.generated_tokens, 1)
        enc_p = models_root / s_eng.meta["encoder_file"]
        dec_p = models_root / s_eng.meta["decoder_file"]
        sense_report = {
            "encoder_file": enc_p.name,
            "decoder_file": dec_p.name,
            "encoder_mb": round(enc_p.stat().st_size / 1e6, 2),
            "decoder_mb": round(dec_p.stat().st_size / 1e6, 2),
            "total_mb": round((enc_p.stat().st_size + dec_p.stat().st_size) / 1e6, 2),
            "frontend_schema": s_eng.frontend_schema,
            "modes_smoke_tested": [m for m, _ in probes],
            "cpu_1t_tokens_per_sec": round(toks / max(wall_s, 1e-9), 1),
            "mean_latency_ms": round(1000.0 * wall_s / max(len(probes) * max(1, repeats), 1), 2),
            "per_mode_mean_ms": {m: round(statistics.mean(v), 2) for m, v in per_mode.items()},
            "sample_outputs": outputs,
            "smoke_ok": all(isinstance(v, str) and len(v.strip()) > 0 for v in outputs.values()),
        }

    # 3. EarONNX: 1-thread CPU 320 ms chunk ms & RTF + transcribe() API smoke
    ear_report: dict[str, Any] = {"smoke_ok": False}
    ear_p = models_root / "shobdo-ear-fc22-int8.onnx"
    if ear_p.is_file():
        e_eng = EarONNX(ear_p, threads=1)
        # Public transcribe() smoke on 0.64s synthetic sine probe
        t_grid = np.arange(int(16000 * 0.64), dtype=np.float32) / 16000.0
        probe_pcm = (0.1 * np.sin(2.0 * np.pi * 220.0 * t_grid)).astype(np.float32)
        tx_smoke = e_eng.transcribe(probe_pcm.tolist(), sample_rate=16000)

        chunk_f = int(e_eng.meta.get("chunk_mel_frames", 32))
        n_mels = int(e_eng.meta.get("n_mels", 80))
        caches = e_eng.reset_caches()
        dummy_mel = np.zeros((1, chunk_f, n_mels), dtype=np.float32)
        for _ in range(2):
            outs = e_eng.session.run(None, {"mel": dummy_mel, **caches})
            caches = {k: outs[i + 1] for i, k in enumerate(e_eng._cache_names)}

        chunk_lats: list[float] = []
        for _ in range(max(1, repeats)):
            caches = e_eng.reset_caches()
            for _ in range(10):
                t0 = time.perf_counter()
                outs = e_eng.session.run(None, {"mel": dummy_mel, **caches})
                chunk_lats.append((time.perf_counter() - t0) * 1000.0)
                caches = {k: outs[i + 1] for i, k in enumerate(e_eng._cache_names)}
        mean_chunk_ms = statistics.mean(chunk_lats)
        ear_report = {
            "file": ear_p.name,
            "size_mb": round(ear_p.stat().st_size / 1e6, 2),
            "cache_ram_mb": round(EarConfig().cache_ram_bytes(dtype_bytes=2) / 1e6, 2),
            "cpu_1t_chunk_320ms_ms": round(mean_chunk_ms, 2),
            "cpu_1t_rtf": round((mean_chunk_ms / 1000.0) / 0.320, 4),
            "transcribe_smoke_ok": isinstance(tx_smoke, str),
            "smoke_ok": isinstance(tx_smoke, str) and mean_chunk_ms > 0.0,
        }

    # 4. ReadONNX: 1-thread CPU 10-line page ms + read_image() API smoke
    read_report: dict[str, Any] = {"smoke_ok": False}
    det_p = models_root / "shobdo-read-det-int8.onnx"
    rec_p = models_root / "shobdo-read-rec-int8.onnx"
    if det_p.is_file() and rec_p.is_file():
        r_eng = ReadONNX(models_root, threads=1)
        det_in = np.zeros((1, 3, 512, 512), dtype=np.float32)
        rec_in = np.zeros((1, 3, 48, 320), dtype=np.float32)
        r_eng.det.run(None, {"image": det_in})
        r_eng.rec.run(None, {"line_img": rec_in})

        det_lats = []
        for _ in range(max(3, repeats + 1)):
            t0 = time.perf_counter()
            r_eng.det.run(None, {"image": det_in})
            det_lats.append((time.perf_counter() - t0) * 1000.0)

        rec_lats = []
        for _ in range(max(1, repeats)):
            t0 = time.perf_counter()
            for w in (224, 256, 288, 320, 352, 320, 288, 256, 320, 384):
                r_eng.rec.run(None, {"line_img": np.zeros((1, 3, 48, w), dtype=np.float32)})
            rec_lats.append((time.perf_counter() - t0) * 1000.0)

        det_ms = statistics.mean(det_lats)
        rec10_ms = statistics.mean(rec_lats)
        smoke_lines = r_eng.read_image(Image.new("RGB", (512, 128), (250, 250, 250)))
        read_report = {
            "det_file": det_p.name,
            "rec_file": rec_p.name,
            "det_mb": round(det_p.stat().st_size / 1e6, 2),
            "rec_mb": round(rec_p.stat().st_size / 1e6, 2),
            "total_mb": round((det_p.stat().st_size + rec_p.stat().st_size) / 1e6, 2),
            "cpu_1t_det_512_ms": round(det_ms, 2),
            "cpu_1t_rec_10lines_ms": round(rec10_ms, 2),
            "cpu_1t_page_10lines_total_ms": round(det_ms + rec10_ms, 2),
            "read_image_smoke_ok": isinstance(smoke_lines, list),
            "smoke_ok": isinstance(smoke_lines, list) and (det_ms + rec10_ms) > 0.0,
        }

    voice_ok = bool(voice_matrix) and all(v.get("smoke_ok") for v in voice_matrix.values())
    all_smoke_ok = bool(voice_ok and sense_report.get("smoke_ok") and ear_report.get("smoke_ok") and read_report.get("smoke_ok"))
    return {
        "onnx_audit": onnx_audit,
        "voice": voice_matrix,
        "sense": sense_report,
        "ear": ear_report,
        "read": read_report,
        "gates": {
            "all_files_under_30mb": onnx_audit["all_files_under_30mb"],
            "zero_conv_integer": onnx_audit["zero_conv_integer"],
            "all_four_modalities_smoke_ok": all_smoke_ok,
        },
    }


def build_wave_c_payload(
    *,
    elapsed_s: float,
    models_dir: str,
    model_sources: dict[str, Any],
    rambler_blocklist_audit: dict[str, Any],
    rambler_greedy: dict[str, Any],
    rambler_beam4: dict[str, Any],
    ear_to_sense: dict[str, Any],
    read_to_sense: dict[str, Any],
    four_modality_smoke_latency: dict[str, Any],
) -> dict[str, Any]:
    """Assemble wave_c_release_eval.json matching axis_04, axis_06, axis_07, latex.py, and benchmarks.js."""
    sm_gates = four_modality_smoke_latency.get("gates") or {}
    return {
        "wave": "wave_c_zeroshot_crossmodal",
        "schema_version": 2,
        "elapsed_s": round(float(elapsed_s), 1),
        "models_dir": models_dir,
        "model_sources": model_sources,
        "rambler_blocklist_audit": rambler_blocklist_audit,
        "rambler_zero_shot_greedy": rambler_greedy,
        "rambler_zero_shot_beam4": rambler_beam4,
        "cross_modal_ear_to_sense": ear_to_sense,
        "cross_modal_read_to_sense": read_to_sense,
        "four_modality_smoke_latency": four_modality_smoke_latency,
        "gates": {
            "all_onnx_under_30mb": bool(sm_gates.get("all_files_under_30mb", False)),
            "zero_conv_integer": bool(sm_gates.get("zero_conv_integer", False)),
            "rambler_blocklist_zero_overlap": bool(rambler_blocklist_audit.get("zero_overlap_verified", False)),
            "all_four_modalities_smoke_ok": bool(sm_gates.get("all_four_modalities_smoke_ok", False)),
        },
    }


def validate_wave_c_payload(payload: dict[str, Any], rambler_payload: dict[str, Any] | None = None) -> list[str]:
    """Validate emitted Wave C & Rambler payloads against all downstream schema consumers."""
    errors: list[str] = []
    for req_k in (
        "wave",
        "elapsed_s",
        "rambler_blocklist_audit",
        "rambler_zero_shot_greedy",
        "rambler_zero_shot_beam4",
        "cross_modal_ear_to_sense",
        "cross_modal_read_to_sense",
        "four_modality_smoke_latency",
        "gates",
    ):
        if req_k not in payload:
            errors.append(f"wave_c payload missing top-level key {req_k!r}")

    for rk in ("rambler_zero_shot_greedy", "rambler_zero_shot_beam4"):
        r = payload.get(rk) or {}
        if r:
            for fk in ("n", "beam_size", "before_cer_pct", "before_wer_pct", "after_cer_pct", "after_wer_pct", "after_exact_pct"):
                if fk not in r:
                    errors.append(f"{rk} missing required field {fk!r}")

    if rambler_payload:
        for fk in ("n", "beam_size", "before_cer_pct", "before_wer_pct", "after_cer_pct", "after_wer_pct", "after_exact_pct"):
            if fk not in rambler_payload:
                errors.append(f"rambler_eval.json missing required field {fk!r}")

    for cm_key in ("cross_modal_ear_to_sense", "cross_modal_read_to_sense"):
        grp = payload.get(cm_key) or {}
        for split_k, obj in grp.items():
            for st_k in ("before", "after_sense_fix"):
                sub = obj.get(st_k)
                if not isinstance(sub, dict):
                    errors.append(f"{cm_key}.{split_k} missing dict {st_k!r}")
                    continue
                for mk in ("n", "cer_pct", "wer_pct", "exact_pct"):
                    if mk not in sub:
                        errors.append(f"{cm_key}.{split_k}.{st_k} missing metric {mk!r}")
            if cm_key == "cross_modal_read_to_sense":
                for extra_k in ("bypass_rate_pct", "total_ms_per_line", "conf_threshold"):
                    if extra_k not in obj:
                        errors.append(f"{cm_key}.{split_k} missing field {extra_k!r}")
            else:
                for extra_k in ("route_mode_counts", "combined_ms_per_utt"):
                    if extra_k not in obj:
                        errors.append(f"{cm_key}.{split_k} missing field {extra_k!r}")

    sm = payload.get("four_modality_smoke_latency") or {}
    for sk in ("onnx_audit", "voice", "sense", "ear", "read", "gates"):
        if sk not in sm:
            errors.append(f"four_modality_smoke_latency missing key {sk!r}")
    return errors


def run_wave_c_dry_run(args: argparse.Namespace) -> dict[str, Any]:
    """Zero-GPU / zero-network contract self-check for Wave C v2 staging (.json.gz), KN3 LM rescoring, and Wild Camera split."""
    from scripts.autoresearch_read_v21 import DEFAULT_WILD_SPLIT_SEED, build_wild_camera_printed_split

    with tempfile.TemporaryDirectory(prefix="shobdo_wave_c_dry_") as td:
        tmp_root = Path(td)
        staged, sources = resolve_models_dir(
            tmp_root / "work",
            models_dir=args.models_dir,
            bundles_dir=tmp_root / "no_bundles",
            uploaded_models_dir=tmp_root / "no_uploaded",
            repo_root=REPO_ROOT,
            include_telemetry_bundles=False,
        )
        copied = list(sources.get("web_models_copied") or [])
        kn3_copied = WAVE_C_EAR_KN3_LM_FILENAME in copied or (staged / WAVE_C_EAR_KN3_LM_FILENAME).is_file()

        ear_lm, lm_source, lm_bytes = _load_optional_ear_lm(staged)
        lm_rescore_check: dict[str, Any] = {}
        if ear_lm is not None:
            lm_rescore_check = evaluate_ear_nbest_lm_rescoring(
                ["বিজ্ঞান ও প্রযুক্তির উন্নতি"],
                [[("বিগ্যান ও প্রযুক্তির উন্নতি", -1.10), ("বিজ্ঞান ও প্রযুক্তির উন্নতি", -1.20)]],
                ear_lm,
                lm_source=lm_source,
                lm_bytes=lm_bytes,
            )

        # Verify clean fallback to bigram v1 when KN3 gzip file is absent
        fb_dir = tmp_root / "fallback_bigram"
        fb_dir.mkdir(parents=True, exist_ok=True)
        bi_src = staged / WAVE_C_EAR_LM_FILENAME
        fb_info: dict[str, Any] = {"tested": False}
        if bi_src.is_file():
            shutil.copy2(bi_src, fb_dir / WAVE_C_EAR_LM_FILENAME)
            fb_lm, fb_name, fb_bytes = _load_optional_ear_lm(fb_dir)
            fb_metrics = evaluate_ear_nbest_lm_rescoring(
                ["আমি আজ অফিসে যাব"],
                [[("আমি আজ অফিসে যাব", -1.0), ("আমি আজ অপিসে যাব", -1.1)]],
                fb_lm,
                lm_source=fb_name,
                lm_bytes=fb_bytes,
            )
            fb_info = {
                "tested": True,
                "lm_source": fb_name,
                "lm_kind": fb_metrics.get("lm_kind"),
                "lm_weight": fb_metrics.get("lm_weight"),
                "word_bonus": fb_metrics.get("word_bonus"),
            }

        # Verify Wild Camera Printed split builder deterministically without PIL/network
        grid = [
            [(20, 20, 22) if (5 <= y <= 17 and (x % 8 < 3 or y == 6)) else (246, 244, 240) for x in range(64)]
            for y in range(24)
        ]
        wild_sample = build_wild_camera_printed_split([(grid, "বাংলা পরীক্ষা")] * 3, n=3, seed=DEFAULT_WILD_SPLIT_SEED)

        blocklist_audit = verify_rambler_blocklist_integrity(
            [],
            REPO_ROOT / "eval" / "frozen_blocklist.json",
            telemetry_dir=None,
        )

        # Validate synthetic Wave C v2 payload containing wild_camera_printed & KN3 LM fields
        mock_payload = build_wave_c_payload(
            elapsed_s=1.0,
            models_dir=str(staged),
            model_sources=sources,
            rambler_blocklist_audit=blocklist_audit,
            rambler_greedy={},
            rambler_beam4={},
            ear_to_sense={
                "subakko_bd_test": {
                    "before": {"n": 1, "cer_pct": 6.67, "wer_pct": 18.31, "exact_pct": 40.0},
                    "after_sense_fix": {"n": 1, "cer_pct": 6.40, "wer_pct": 16.95, "exact_pct": 42.0},
                    "route_mode_counts": {"<fix>": 1},
                    "combined_ms_per_utt": 120.0,
                    **lm_rescore_check,
                }
            },
            read_to_sense={
                sp: {
                    "before": {"n": 3, "cer_pct": 1.87, "wer_pct": 6.5, "exact_pct": 70.0},
                    "after_sense_fix": {"n": 3, "cer_pct": 1.75, "wer_pct": 6.0, "exact_pct": 73.0},
                    "bypass_rate_pct": 80.0,
                    "total_ms_per_line": 18.5,
                    "conf_threshold": READ_CONF_THRESHOLD,
                }
                for sp in WAVE_C_READ_SPLIT_KEYS
            },
            four_modality_smoke_latency={
                "onnx_audit": {"all_files_under_30mb": True, "zero_conv_integer": True},
                "voice": {},
                "sense": {},
                "ear": {},
                "read": {},
                "gates": {"all_files_under_30mb": True, "zero_conv_integer": True, "all_four_modalities_smoke_ok": True},
            },
        )
        schema_errs = validate_wave_c_payload(mock_payload)
        if schema_errs:
            raise RuntimeError(f"Wave C dry-run schema validation failed: {schema_errs}")

    return {
        "mode": "dry_run",
        "wave": "wave_c_v2_zeroshot_crossmodal",
        "staged_copy_self_check": {
            "copied_files_count": len(copied),
            "kn3_gzip_copied": kn3_copied,
            "json_gz_files": sorted(f for f in copied if f.endswith(".json.gz")),
        },
        "ear_lm_self_check": {
            "preferred_lm_source": lm_source,
            "preferred_lm_bytes": lm_bytes,
            "preferred_lm_kind": lm_rescore_check.get("lm_kind"),
            "preferred_lm_weight": lm_rescore_check.get("lm_weight"),
            "preferred_word_bonus": lm_rescore_check.get("word_bonus"),
            "preferred_char_backoff_weight": lm_rescore_check.get("char_backoff_weight"),
            "bigram_fallback": fb_info,
        },
        "read_splits_self_check": {
            "declared_splits": list(WAVE_C_READ_SPLIT_KEYS),
            "wild_camera_printed_included": "wild_camera_printed" in WAVE_C_READ_SPLIT_KEYS,
            "wild_camera_sample_len": len(wild_sample),
        },
        "rambler_blocklist_self_check": {
            "zero_overlap_verified": bool(blocklist_audit.get("zero_overlap_verified")),
            "blocklist_hashes": int(blocklist_audit.get("blocklist_hashes", 0)),
        },
        "schema_errors": schema_errs,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true", help="Zero-GPU / zero-network self-checks for Wave C v2")
    p.add_argument("--models-dir", type=Path, default=None, help="Explicit ONNX models directory (highest precedence)")
    p.add_argument("--bundles-dir", type=Path, default=DEFAULT_BUNDLES, help="Directory holding *_bundle.tar.gz & bangla_eval.jsonl")
    p.add_argument("--uploaded-models-dir", type=Path, default=DEFAULT_UPLOADED_MODELS, help="Optional uploaded unpacked models dir")
    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK, help="Working directory for staged models & fonts")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT, help="Output directory for wave_c_release_eval.json & rambler_eval.json")
    p.add_argument("--rambler-jsonl", type=Path, default=None, help="Optional path to Rambler-Bangla bangla_eval.jsonl")
    p.add_argument("--sense-train-jsonl", type=Path, default=None, help="Optional Sense train.jsonl for live zero-overlap audit")
    p.add_argument("--rambler-limit", type=int, default=160, help="Max Rambler-Bangla utterances to evaluate")
    p.add_argument("--ear-n", type=int, default=150, help="Held-out audio utterances per split (SUBAK.KO & FLEURS)")
    p.add_argument("--read-n", type=int, default=200, help="Held-out OCR lines per split (bengali-ocr-synthetic, multi-font & wild_camera_printed)")
    p.add_argument("--threads", type=int, default=2, help="ORT threads for cross-modal eval (smoke latency always uses 1 thread)")
    p.add_argument("--smoke-repeats", type=int, default=2, help="Timed repeats for 4-modality 1T smoke/latency matrix")
    p.add_argument("--skip-hf", action="store_true", help="Skip HuggingFace cross-modal dataset downloads (run local Rambler + smoke only)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.dry_run:
        res = run_wave_c_dry_run(args)
        print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
        return 0
    t0 = time.time()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    _ensure_pkgs(need_hf=not args.skip_hf, need_raqm=not args.skip_hf)

    models_root, model_sources = resolve_models_dir(
        args.work_dir,
        models_dir=args.models_dir,
        bundles_dir=args.bundles_dir,
        uploaded_models_dir=args.uploaded_models_dir,
        repo_root=REPO_ROOT,
    )
    print(f"[wave-c] Staged ONNX models in {models_root}: {[p.name for p in sorted(models_root.glob('*.onnx'))]}", flush=True)

    blocklist_path = REPO_ROOT / "eval" / "frozen_blocklist.json"
    telemetry_dir = REPO_ROOT / "results" / "telemetry"
    train_rows = None
    if args.sense_train_jsonl is not None and args.sense_train_jsonl.is_file():
        train_rows = [json.loads(l) for l in args.sense_train_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]

    # (a) Zero-shot Rambler-Bangla dictation eval (Greedy + Beam-4) + frozen_blocklist.json zero-overlap audit
    rambler_jsonl = _find_rambler_jsonl(args.rambler_jsonl, args.bundles_dir, args.uploaded_models_dir, REPO_ROOT)
    rambler_greedy: dict[str, Any] = {}
    rambler_beam4: dict[str, Any] = {}
    if rambler_jsonl is not None and (models_root / "shobdo-sense-meta.json").is_file():
        rambler_greedy, rambler_beam4, blocklist_audit = eval_rambler_zero_shot(
            models_root,
            rambler_jsonl,
            args.out_dir,
            blocklist_path=blocklist_path,
            limit=args.rambler_limit,
            train_rows=train_rows,
            telemetry_dir=telemetry_dir,
        )
        print(
            f"[wave-c] Rambler zero-shot Greedy WER={rambler_greedy['after_wer_pct']}% | "
            f"Beam-4 WER={rambler_beam4['after_wer_pct']}% | blocklist_zero_overlap={blocklist_audit['zero_overlap_verified']}",
            flush=True,
        )
    else:
        blocklist_audit = verify_rambler_blocklist_integrity([], blocklist_path, train_rows=train_rows, telemetry_dir=telemetry_dir)
        print("[wave-c] NOTE: bangla_eval.jsonl not found; ran blocklist integrity audit without Rambler inference.", flush=True)

    # (b) Real Cross-Modal Ear -> route_to_sense_mode() -> Sense <fix>/<mix> on SUBAK.KO + FLEURS (n=150 each)
    ear_to_sense: dict[str, Any] = {}
    if not args.skip_hf:
        ear_to_sense = eval_cross_modal_ear_to_sense(models_root, n_per_split=args.ear_n, threads=args.threads)

    # (c) Real Cross-Modal Read -> confidence-gated (<0.92) Sense <fix> on bengali-ocr-synthetic + multi-font (n=200 each)
    read_to_sense: dict[str, Any] = {}
    if not args.skip_hf:
        read_to_sense = eval_cross_modal_read_to_sense(
            models_root,
            args.work_dir,
            n_per_split=args.read_n,
            conf_threshold=READ_CONF_THRESHOLD,
            threads=args.threads,
        )

    # (d) 4-Modality ONNX Runtime Smoke & 1-Thread CPU Latency Matrix (<30 MB/file & 0 ConvInteger)
    four_modality = eval_four_modality_smoke_latency(models_root, repeats=args.smoke_repeats)

    payload = build_wave_c_payload(
        elapsed_s=time.time() - t0,
        models_dir=str(models_root),
        model_sources=model_sources,
        rambler_blocklist_audit=blocklist_audit,
        rambler_greedy=rambler_greedy,
        rambler_beam4=rambler_beam4,
        ear_to_sense=ear_to_sense,
        read_to_sense=read_to_sense,
        four_modality_smoke_latency=four_modality,
    )
    schema_errs = validate_wave_c_payload(payload, rambler_beam4 or None)
    if schema_errs:
        raise RuntimeError(f"Wave C output schema validation failed: {schema_errs}")

    out_path = args.out_dir / "wave_c_release_eval.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[wave-c] DONE in {payload['elapsed_s']}s | gates={payload['gates']} | wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
