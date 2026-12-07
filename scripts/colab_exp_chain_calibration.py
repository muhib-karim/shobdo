"""EXP-CHAIN-001: Calibrated Selective Edit-Guarded Cross-Modal Calibration (Ear->Sense & Read->Sense).

Evaluates a full 2D calibration grid over:
  conf_threshold in (0.60, 0.70, 0.80, 0.85, 0.90, 0.92, 0.95)
  max_edit_ratio in (0.08, 0.12, 0.18, 0.25, 1.00)
across held-out Ear v1.2 (SUBAK.KO, FLEURS-bn) and Read v2.0 (printed_multifont,
bengali_ocr_synthetic_test) benchmarks chained into Sense v2.0 <fix>.

Uses cache-once, sweep-exact execution so the full 35-cell grid runs in ~6-8 min
on Colab CPU, and supports --dry-run with zero GPU/network/ONNX for fast unit tests.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import gc
import io
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path("/content/shobdo/repo") if Path("/content/shobdo/repo").is_dir() else Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.metrics_core import cer, edit_distance, paired_bootstrap_ci, wer  # noqa: E402
from shobdo.pipeline import CalibratedRepairGuard  # noqa: E402
from shobdo_ear.decode import ctc_confidence_metrics  # noqa: E402
from shobdo_sense.frontend import normalize_input  # noqa: E402

EXPERIMENT_ID = "EXP-CHAIN-001"
SCHEMA_VERSION = 1

CONF_THRESHOLDS: tuple[float, ...] = (0.60, 0.70, 0.80, 0.85, 0.90, 0.92, 0.95)
MAX_EDIT_RATIOS: tuple[float, ...] = (0.08, 0.12, 0.18, 0.25, 1.00)

DEFAULT_OUT_PATH = Path("/content/shobdo/out/chain_calibration_v1.json")
DEFAULT_WORK_DIR = Path("/content/shobdo/exp_chain_calibration")
DEFAULT_BOOTSTRAP_RESAMPLES = 1000
DEFAULT_BOOTSTRAP_SEED = 20261206

_FB_NP = None
_WIN_NP = None


@dataclass(frozen=True)
class CalibrationSample:
    """Cached single-pass upstream + Sense <fix> record for exact 2D calibration sweeps."""

    sample_id: str
    ref: str
    raw: str
    sense_fixed: str
    calibrated_confidence: float
    mean_nonblank_prob: float
    min_span_prob: float
    mean_frame_entropy: float
    blank_ratio: float
    upstream_ms: float
    sense_ms: float
    audio_s: float = 0.0
    read_raw_mean_conf: float | None = None


def sanitize_json_value(value: Any) -> Any:
    """Recursively replace non-finite floats with None so strict JSON (allow_nan=False) never fails."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, int):
        return value
    if isinstance(value, dict):
        return {str(k): sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json_value(v) for v in value]
    if hasattr(value, "item") and callable(value.item):
        try:
            scalar = value.item()
            if scalar is not value:
                return sanitize_json_value(scalar)
        except Exception:
            pass
    return value


def write_strict_json(path: Path, payload: Any) -> Any:
    """Sanitize non-finite values and atomically write strict JSON (allow_nan=False)."""
    clean = sanitize_json_value(payload)
    text = json.dumps(clean, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return clean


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
    pkgs = ["onnxruntime", "numpy", "Pillow"]
    if need_hf:
        pkgs.extend(["huggingface_hub", "pyarrow", "soundfile", "scipy"])
    missing = []
    for pkg in pkgs:
        mod_name = "PIL" if pkg == "Pillow" else pkg
        try:
            __import__(mod_name)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"[exp-chain] Installing {missing}...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


def _resolve_models_dir(explicit: Path | None) -> Path:
    required = ("shobdo-ear-fc22-int8.onnx", "shobdo-read-rec-int8.onnx", "shobdo-sense-meta.json")
    cands = [
        explicit,
        Path("/content/shobdo/models"),
        REPO_ROOT / "web" / "models",
    ]
    for p in cands:
        if p is not None and p.is_dir() and all((p / f).is_file() for f in required):
            return p
    return explicit if explicit is not None else (REPO_ROOT / "web" / "models")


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
    from scipy.signal import resample_poly
    import soundfile as sf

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


def _transcribe_ear_with_confidence(
    ear_engine: Any,
    pcm16_np,
    *,
    beam_size: int = 8,
    temperature: float = 1.0,
) -> tuple[str, dict[str, float | int], float]:
    """Run causal 320 ms EarONNX chunks and return (transcript, ctc_confidence_metrics, wall_ms)."""
    import numpy as np
    from shobdo_ear.frontend import LOG_FLOOR, ctc_prefix_beam_decode

    mel = _fast_log_mel_16k(pcm16_np)
    if len(mel) == 0:
        return "", ctc_confidence_metrics([], blank_id=ear_engine.blank_id, temperature=temperature), 0.0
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
    active_lp = lp_rows[: max(raw_len // 8, 1)]
    hyp = ctc_prefix_beam_decode(active_lp, ear_engine.pieces, beam_size=beam_size, blank_id=ear_engine.blank_id)
    metrics = ctc_confidence_metrics(active_lp, blank_id=ear_engine.blank_id, temperature=temperature)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return hyp, metrics, wall_ms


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

    api = HfApi()
    sub_files = sorted(
        f
        for f in api.list_repo_files("SUST-CSE-Speech/SUBAK.KO", repo_type="dataset")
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
                splits["subakko_bd_test"].append({"id": f"subakko_{len(splits['subakko_bd_test']):04d}", "pcm": pcm, "dur": dur, "ref": txt})
        del tbl
        pa.default_memory_pool().release_unused()
        gc.collect()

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
            splits["fleurs_bn_test"].append({"id": f"fleurs_{len(splits['fleurs_bn_test']):04d}", "pcm": pcm, "dur": dur, "ref": txt})
    del tbl
    pa.default_memory_pool().release_unused()
    gc.collect()
    return splits


def _load_heldout_read_splits(work_dir: Path, n_per_split: int = 200) -> dict[str, list[tuple[str, Any, str]]]:
    """Load held-out bengali-ocr-synthetic test lines + rendered multi-font printed held-out lines."""
    from huggingface_hub import hf_hub_download, snapshot_download
    from PIL import Image
    import pyarrow.parquet as pq
    from scripts.antileak_global import assert_registered_source
    from shobdo_read.synth import assert_raqm_available, fetch_ofl_bengali_fonts, render_bangla_line_pil
    from shobdo_read.vocab import normalize_ocr_nfc

    assert_registered_source("rifathridoy/bengali-ocr-synthetic")
    assert_registered_source("aplycaebous/BanglaTLit")
    assert_registered_source("zmsali/bangla-dialect-normalization")

    splits: dict[str, list[tuple[str, Any, str]]] = {"printed_multifont": [], "bengali_ocr_synthetic_test": []}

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
            sid = f"ocr_syn_{len(splits['bengali_ocr_synthetic_test']):04d}"
            splits["bengali_ocr_synthetic_test"].append((sid, im, t))
    del tbl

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
            for line in (vash_dir / "test.jsonl").read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                t = normalize_ocr_nfc(json.loads(line).get("standard_bangla", ""))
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
                    max_w=480,
                    augment=True,
                )
                splits["printed_multifont"].append((f"multifont_{i:04d}", im, lbl))
    except Exception as exc:
        print(f"[exp-chain] Multi-font rendering skipped: {exc}", flush=True)

    return splits


def collect_ear_samples(
    models_root: Path,
    *,
    n_per_split: int = 150,
    threads: int = 2,
    ear_beam_size: int = 8,
    sense_beam_size: int = 1,
    temperature: float = 1.0,
) -> dict[str, list[CalibrationSample]]:
    """Run single-pass EarONNX + SenseONNX <fix> over SUBAK.KO & FLEURS-bn and cache per-item outputs."""
    from shobdo import EarONNX, SenseONNX

    ear_onnx = models_root / "shobdo-ear-fc22-int8.onnx"
    sense_meta = models_root / "shobdo-sense-meta.json"
    if not ear_onnx.is_file() or not sense_meta.is_file():
        raise FileNotFoundError(f"Missing Ear or Sense ONNX artifacts in {models_root}")

    ear = EarONNX(ear_onnx, threads=threads)
    sense = SenseONNX(models_root, threads=threads)
    raw_splits = _load_heldout_ear_splits(n_per_split=n_per_split)

    cached: dict[str, list[CalibrationSample]] = {}
    for split_k, items in raw_splits.items():
        samples: list[CalibrationSample] = []
        for it in items:
            raw_hyp, cm, ear_ms = _transcribe_ear_with_confidence(
                ear,
                it["pcm"],
                beam_size=ear_beam_size,
                temperature=temperature,
            )
            if raw_hyp.strip():
                t_s0 = time.perf_counter()
                fixed = sense.run(raw_hyp, mode="<fix>", max_new_tokens=96, beam_size=sense_beam_size)
                sense_ms = (time.perf_counter() - t_s0) * 1000.0
            else:
                fixed = raw_hyp
                sense_ms = 0.0
            samples.append(
                CalibrationSample(
                    sample_id=str(it["id"]),
                    ref=str(it["ref"]),
                    raw=raw_hyp,
                    sense_fixed=fixed,
                    calibrated_confidence=float(cm["calibrated_confidence"]),
                    mean_nonblank_prob=float(cm["mean_nonblank_prob"]),
                    min_span_prob=float(cm["min_span_prob"]),
                    mean_frame_entropy=float(cm["mean_frame_entropy"]),
                    blank_ratio=float(cm["blank_ratio"]),
                    upstream_ms=ear_ms,
                    sense_ms=sense_ms,
                    audio_s=float(it["dur"]),
                )
            )
        cached[split_k] = samples
        print(f"[exp-chain] Cached Ear->Sense {split_k}: n={len(samples)}", flush=True)
    return cached


def collect_read_samples(
    models_root: Path,
    work_dir: Path,
    *,
    n_per_split: int = 200,
    threads: int = 2,
    sense_beam_size: int = 1,
    temperature: float = 1.0,
) -> dict[str, list[CalibrationSample]]:
    """Run single-pass Read rec ONNX + SenseONNX <fix> over printed_multifont & bengali_ocr_synthetic_test."""
    import numpy as np
    import onnxruntime as ort
    from shobdo import SenseONNX
    from shobdo_read.vocab import ctc_decode_with_conf, normalize_ocr_nfc

    rec_onnx = models_root / "shobdo-read-rec-int8.onnx"
    sense_meta = models_root / "shobdo-sense-meta.json"
    if not rec_onnx.is_file() or not sense_meta.is_file():
        raise FileNotFoundError(f"Missing Read rec or Sense ONNX artifacts in {models_root}")

    opts = ort.SessionOptions()
    opts.intra_op_num_threads, opts.inter_op_num_threads = threads, 1
    rec_sess = ort.InferenceSession(str(rec_onnx), opts, providers=["CPUExecutionProvider"])
    sense = SenseONNX(models_root, threads=threads)
    raw_splits = _load_heldout_read_splits(work_dir, n_per_split=n_per_split)

    cached: dict[str, list[CalibrationSample]] = {}
    for split_k, items in raw_splits.items():
        samples: list[CalibrationSample] = []
        for sid, img, ref in items:
            im = img.convert("RGB")
            w = max(16, min(512, int(round(im.width * (48.0 / max(im.height, 1))))))
            w = ((w + 3) // 4) * 4
            arr = (np.asarray(im.resize((w, 48)), dtype=np.float32) / 255.0 - 0.5) / 0.5
            x = np.transpose(arr, (2, 0, 1))[None].astype(np.float32)

            t_r0 = time.perf_counter()
            lp = rec_sess.run(None, {"line_img": x})[0][0]
            ids = lp.argmax(axis=-1).tolist()
            probs = np.exp(lp.max(axis=-1)).tolist()
            raw_hyp, read_mean_conf = ctc_decode_with_conf(list(zip(ids, probs)))
            cm = ctc_confidence_metrics(lp, blank_id=0, temperature=temperature)
            read_ms = (time.perf_counter() - t_r0) * 1000.0

            if raw_hyp.strip():
                t_s0 = time.perf_counter()
                fixed = sense.run(raw_hyp, mode="<fix>", max_new_tokens=96, beam_size=sense_beam_size)
                sense_ms = (time.perf_counter() - t_s0) * 1000.0
            else:
                fixed = raw_hyp
                sense_ms = 0.0

            samples.append(
                CalibrationSample(
                    sample_id=sid,
                    ref=normalize_ocr_nfc(ref),
                    raw=raw_hyp,
                    sense_fixed=fixed,
                    calibrated_confidence=float(cm["calibrated_confidence"]),
                    mean_nonblank_prob=float(cm["mean_nonblank_prob"]),
                    min_span_prob=float(cm["min_span_prob"]),
                    mean_frame_entropy=float(cm["mean_frame_entropy"]),
                    blank_ratio=float(cm["blank_ratio"]),
                    upstream_ms=read_ms,
                    sense_ms=sense_ms,
                    read_raw_mean_conf=float(read_mean_conf),
                )
            )
        cached[split_k] = samples
        print(f"[exp-chain] Cached Read->Sense {split_k}: n={len(samples)}", flush=True)
    return cached


def _make_synthetic_log_probs(peak_probs: list[float], vocab_size: int = 16) -> list[list[float]]:
    """Construct realistic CTC log-probability frames (blank + non-blank peaks) for dry-run tests."""
    rows: list[list[float]] = []
    blank_rem = 0.004 / float(vocab_size - 1)
    blank_row = [math.log(0.996)] + [math.log(blank_rem)] * (vocab_size - 1)
    rows.append(blank_row)
    for idx, peak in enumerate(peak_probs):
        p = min(0.999, max(1.0 / float(vocab_size) + 0.01, float(peak)))
        rem = (1.0 - p) / float(vocab_size - 1)
        tok = 1 + (idx % (vocab_size - 1))
        row = [math.log(max(rem, 1e-9))] * vocab_size
        row[tok] = math.log(p)
        rows.append(row)
        rows.append(blank_row)
    return rows


def build_dry_run_samples(
    *,
    ear_n: int = 40,
    read_n: int = 40,
    temperature: float = 1.0,
) -> tuple[dict[str, list[CalibrationSample]], dict[str, list[CalibrationSample]]]:
    """Generate deterministic Bengali Ear/Read dry-run fixtures exercising real CTC metrics and guardrails."""
    ear_templates: list[tuple[str, str, str, list[float]]] = [
        # High-confidence clean utterances where unconditional Sense over-rewrites/corrupts
        (
            "আমি আজ সকালে বাড়ি যাব",
            "আমি আজ সকালে বাড়ি যাব",
            "আমি আজ সকালে বারি যামু আর কলকাতা",
            [0.98, 0.97, 0.98, 0.96, 0.99],
        ),
        (
            "বাংলাদেশের রাজধানী ঢাকা শহর",
            "বাংলাদেশের রাজধানী ঢাকা শহর",
            "বাংলাদেশের রাজধানী ঢাকা শহর শহর শহর শহর",
            [0.97, 0.98, 0.96, 0.97, 0.98],
        ),
        # Moderate/low-confidence utterances with surgical Bengali spelling/nukta fixes (Guard ACCEPTS)
        (
            "আজ সকালে বাড়ি যাব এবং বই পড়ব",
            "আজ সকালে বারি যাব এবং বই পরব",
            "আজ সকালে বাড়ি যাব এবং বই পড়ব",
            [0.94, 0.93, 0.62, 0.94, 0.95, 0.58],
        ),
        (
            "বিজ্ঞান ও প্রযুক্তির উন্নতিতে জীবন সহজ হয়েছে",
            "বিগ্যান ও প্রযুক্তির উন্নতিতে জীবন সহজ হয়েছে",
            "বিজ্ঞান ও প্রযুক্তির উন্নতিতে জীবন সহজ হয়েছে",
            [0.54, 0.94, 0.93, 0.95, 0.92, 0.94],
        ),
        (
            "রবীন্দ্রনাথ ঠাকুর বিশ্বকবি হিসেবে পরিচিত",
            "রবিন্দ্রনাথ থাকুর বিশ্বকবি হিসেবে পরিচিত",
            "রবীন্দ্রনাথ ঠাকুর বিশ্বকবি হিসেবে পরিচিত",
            [0.64, 0.68, 0.94, 0.95, 0.96],
        ),
        # Low-confidence noisy fragments where Sense hallucinates, truncates, loops, or switches script (Guard REJECTS)
        (
            "সোনারগাঁও বাণিজ্য ক্ষেত্রে কিছুটা প্রাধান্য লাভ করে",
            "সোনারগাঁও বা বাণিজ্য্য ক্ষেত্রে কিছুটাাধান্য লাভ করে",
            "সোনারগাঁও বাংলা বাণিজ্য ক্ষেত্রে কিছুটা কিছু কিছু কিছু Hello world",
            [0.52, 0.48, 0.55, 0.45, 0.60],
        ),
        (
            "ডাক্তার কী করে জানব স্যার রোগী কোনো কথাই বলে না",
            "ডাক্তার কী করে জানব স্যার রগ রোগী কোনো কথাই বলে না",
            "ডাক্তার জানেন না",
            [0.72, 0.68, 0.50, 0.74, 0.62],
        ),
        (
            "তাদের উন্নয়নের স্তর ও দায়িত্ব অনেক বড়",
            "তাদের উন্নয়নের স্তর ও দায়িত্ব অনেক বর",
            "তাদের উন্নয়নের স্তর ও দায়িত্ব অনেক বড় বড় বড় বড়",
            [0.82, 0.78, 0.80, 0.55, 0.60],
        ),
    ]

    read_templates: list[tuple[str, str, str, list[float]]] = [
        # High-confidence clean OCR lines (bypass Sense at 0 ms; unconditional Sense harms them)
        (
            "আন্তর্জাতিক রেকর্ড সংগ্রহ করা হয়েছে",
            "আন্তর্জাতিক রেকর্ড সংগ্রহ করা হয়েছে",
            "আন্তর্জাতিক রেকর্ড করা হয়েছে।",
            [0.99, 0.98, 0.99, 0.97, 0.98],
        ),
        (
            "খুবই সুন্দর বাংলা সাহিত্য চর্চা",
            "খুবই সুন্দর বাংলা সাহিত্য চর্চা",
            "খুবই সুন্দর বাংলা সাহিত্য চর্চা চর্চা চর্চা",
            [0.98, 0.99, 0.97, 0.98, 0.99],
        ),
        # Low-confidence lines with genuine OCR glyph errors fixed cleanly by Sense (Guard ACCEPTS)
        (
            "আত্মজীবনী ও সাহিত্য আলোচনা",
            "আহ্মজীবনী ও সাহিত্য আলোচনা",
            "আত্মজীবনী ও সাহিত্য আলোচনা",
            [0.66, 0.96, 0.97, 0.95],
        ),
        (
            "রেলগাড়ি সময়মতো স্টেশনে পৌঁছেছে",
            "রেলগারী সময়মতো স্টেশনে পৌঁছেছে",
            "রেলগাড়ি সময়মতো স্টেশনে পৌঁছেছে",
            [0.68, 0.95, 0.96, 0.94],
        ),
        (
            "বাংলাদেশের নদীমাতৃক প্রকৃতি অপূর্ব",
            "বাংলাদেশের নদীমাতৃক প্রকৃতি অপুর্ব",
            "বাংলাদেশের নদীমাতৃক প্রকৃতি অপূর্ব",
            [0.96, 0.95, 0.94, 0.62],
        ),
        # Low-confidence lines where Sense deletes/hallucinates/switches script (Guard REJECTS)
        (
            "হজম করা সহজ নয় কিন্তু জরুরি",
            "হজম করা সহজ নয় কিন্তু জরুরি",
            "হজ করা অনেক কঠিন কাজ ছিল কিন্তু এখন অন্য কিছু",
            [0.82, 0.85, 0.84, 0.78],
        ),
        (
            "নেক্সট প্রমাণ বিডি আই এক্স এর দাবি",
            "নেক্সট প্রমাণ বিডি আই এক্স এর দাবি",
            "next proof bd ix claim",
            [0.75, 0.80, 0.72, 0.76],
        ),
        (
            "পানাম নগরের ঐতিহাসিক স্থাপত্য",
            "পানাম নগরের ঐতিহাসিক স্থাপত্য",
            "পানাম",
            [0.79, 0.81, 0.74, 0.77],
        ),
    ]

    rng = random.Random(DEFAULT_BOOTSTRAP_SEED)

    def _expand(prefix: str, templates: list[tuple[str, str, str, list[float]]], count: int, up_ms: float, se_ms: float) -> list[CalibrationSample]:
        out: list[CalibrationSample] = []
        for idx in range(count):
            ref, raw, fixed, peaks = templates[idx % len(templates)]
            jittered = [min(0.995, max(0.25, p + rng.uniform(-0.03, 0.03))) for p in peaks]
            lp = _make_synthetic_log_probs(jittered, vocab_size=16)
            cm = ctc_confidence_metrics(lp, blank_id=0, temperature=temperature)
            out.append(
                CalibrationSample(
                    sample_id=f"{prefix}_{idx:04d}",
                    ref=ref,
                    raw=raw,
                    sense_fixed=fixed,
                    calibrated_confidence=float(cm["calibrated_confidence"]),
                    mean_nonblank_prob=float(cm["mean_nonblank_prob"]),
                    min_span_prob=float(cm["min_span_prob"]),
                    mean_frame_entropy=float(cm["mean_frame_entropy"]),
                    blank_ratio=float(cm["blank_ratio"]),
                    upstream_ms=round(up_ms + rng.uniform(-3.0, 3.0), 2),
                    sense_ms=round(se_ms + rng.uniform(-15.0, 15.0), 2),
                    audio_s=round(rng.uniform(2.5, 8.5), 2) if prefix.startswith(("subak", "fleurs")) else 0.0,
                    read_raw_mean_conf=float(cm["mean_nonblank_prob"]) if prefix.startswith(("printed", "ocr")) else None,
                )
            )
        return out

    ear_splits = {
        "subakko_bd_test": _expand("subakko", ear_templates, ear_n, up_ms=520.0, se_ms=610.0),
        "fleurs_bn_test": _expand("fleurs", ear_templates[1:] + ear_templates[:1], ear_n, up_ms=580.0, se_ms=490.0),
    }
    read_splits = {
        "printed_multifont": _expand("printed", read_templates, read_n, up_ms=24.0, se_ms=260.0),
        "bengali_ocr_synthetic_test": _expand("ocr_syn", read_templates[1:] + read_templates[:1], read_n, up_ms=16.0, se_ms=195.0),
    }
    return ear_splits, read_splits


def _score_hypotheses(
    refs: list[str],
    hyps: list[str],
    *,
    pair_cache: dict[tuple[str, str], tuple[int, int, int, int, bool, float, float]] | None = None,
) -> tuple[dict[str, Any], list[float], list[float], list[float]]:
    """Compute corpus & per-item CER/WER/Exact Match using bench.metrics_core."""
    ced = ctot = wed = wtot = exact = 0
    item_cers: list[float] = []
    item_wers: list[float] = []
    item_exacts: list[float] = []
    for r_raw, h_raw in zip(refs, hyps):
        key = (r_raw, h_raw)
        cached = pair_cache.get(key) if pair_cache is not None else None
        if cached is None:
            rc, hc = normalize_input(r_raw), normalize_input(h_raw)
            is_exact = rc == hc
            r_ch, h_ch = list(rc.replace(" ", "")), list(hc.replace(" ", ""))
            rw, hw = rc.split(), hc.split()
            c_ed = edit_distance(r_ch, h_ch)
            c_len = max(len(r_ch), 1)
            w_ed = edit_distance(rw, hw)
            w_len = max(len(rw), 1)
            ic = 100.0 * cer(rc, hc)
            iw = 100.0 * wer(rc, hc)
            cached = (c_ed, c_len, w_ed, w_len, is_exact, ic, iw)
            if pair_cache is not None:
                pair_cache[key] = cached
        c_ed, c_len, w_ed, w_len, is_exact, ic, iw = cached
        exact += int(is_exact)
        ced += c_ed
        ctot += c_len
        wed += w_ed
        wtot += w_len
        item_cers.append(ic)
        item_wers.append(iw)
        item_exacts.append(100.0 if is_exact else 0.0)
    n = max(len(refs), 1)
    summary = {
        "n": len(refs),
        "cer_pct": round(100.0 * ced / max(ctot, 1), 4),
        "wer_pct": round(100.0 * wed / max(wtot, 1), 4),
        "exact_pct": round(100.0 * exact / n, 2),
        "mean_item_cer_pct": round(sum(item_cers) / n, 4),
        "mean_item_wer_pct": round(sum(item_wers) / n, 4),
    }
    return summary, item_cers, item_wers, item_exacts


def evaluate_guard_cell(
    samples: list[CalibrationSample],
    *,
    conf_threshold: float,
    max_edit_ratio: float,
    raw_summary: dict[str, Any],
    unc_summary: dict[str, Any],
    unc_amortized_ms: float,
    pair_cache: dict[tuple[str, str], tuple[int, int, int, int, bool, float, float]] | None = None,
) -> tuple[dict[str, Any], list[float], list[float], list[float], list[dict[str, Any]]]:
    """Evaluate one (conf_threshold, max_edit_ratio) operating point over cached samples."""
    guard = CalibratedRepairGuard(conf_threshold=conf_threshold, max_edit_ratio=max_edit_ratio)
    refs: list[str] = []
    hyps: list[str] = []
    reasons: Counter[str] = Counter()
    bypass_cnt = routed_cnt = accepted_cnt = accepted_changed_cnt = rejected_cnt = 0
    up_ms_tot = sense_ms_tot = 0.0
    traces: list[dict[str, Any]] = []

    for s in samples:
        dec = guard.repair(s.raw, lambda _t, _f=s.sense_fixed: _f, confidence=s.calibrated_confidence)
        refs.append(s.ref)
        hyps.append(dec.text)
        up_ms_tot += s.upstream_ms
        if dec.bypassed:
            bypass_cnt += 1
        else:
            routed_cnt += 1
            sense_ms_tot += s.sense_ms
            if dec.accepted:
                accepted_cnt += 1
                if dec.reason == "accepted":
                    accepted_changed_cnt += 1
            else:
                rejected_cnt += 1
                reasons[dec.reason] += 1
        traces.append(
            {
                "sample_id": s.sample_id,
                "ref": s.ref,
                "raw": s.raw,
                "sense_fixed": s.sense_fixed,
                "output": dec.text,
                "calibrated_confidence": round(s.calibrated_confidence, 4),
                "bypassed": dec.bypassed,
                "accepted": dec.accepted,
                "reason": dec.reason,
                "edit_ratio": round(dec.edit_ratio, 4),
                "length_ratio": round(dec.length_ratio, 4),
            }
        )

    scores, item_cers, item_wers, item_exacts = _score_hypotheses(refs, hyps, pair_cache=pair_cache)
    n = max(len(samples), 1)
    amortized_ms = (up_ms_tot + sense_ms_tot) / n
    cell = {
        "conf_threshold": float(conf_threshold),
        "max_edit_ratio": float(max_edit_ratio),
        **scores,
        "bypass_count": bypass_cnt,
        "routed_count": routed_cnt,
        "accepted_count": accepted_cnt,
        "accepted_changed_count": accepted_changed_cnt,
        "rejected_count": rejected_cnt,
        "bypass_rate_pct": round(100.0 * bypass_cnt / n, 2),
        "routed_rate_pct": round(100.0 * routed_cnt / n, 2),
        "accepted_rate_pct": round(100.0 * accepted_cnt / n, 2),
        "rejection_rate_pct": round(100.0 * rejected_cnt / n, 2),
        "rejection_rate_of_routed_pct": round(100.0 * rejected_cnt / max(routed_cnt, 1), 2) if routed_cnt else 0.0,
        "rejection_reasons": dict(sorted(reasons.items())),
        "upstream_ms_per_item": round(up_ms_tot / n, 2),
        "sense_ms_amortized_per_item": round(sense_ms_tot / n, 2),
        "amortized_ms_per_item": round(amortized_ms, 2),
        "speedup_vs_unconditional_x": round(unc_amortized_ms / max(amortized_ms, 1e-6), 3),
        "delta_cer_vs_raw_pct": round(scores["cer_pct"] - raw_summary["cer_pct"], 4),
        "delta_wer_vs_raw_pct": round(scores["wer_pct"] - raw_summary["wer_pct"], 4),
        "delta_exact_vs_raw_pct": round(scores["exact_pct"] - raw_summary["exact_pct"], 2),
        "delta_cer_vs_unconditional_pct": round(scores["cer_pct"] - unc_summary["cer_pct"], 4),
        "delta_wer_vs_unconditional_pct": round(scores["wer_pct"] - unc_summary["wer_pct"], 4),
        "delta_exact_vs_unconditional_pct": round(scores["exact_pct"] - unc_summary["exact_pct"], 2),
    }
    return cell, item_cers, item_wers, item_exacts, traces


def _select_illustrative_examples(traces: list[dict[str, Any]], limit: int = 10) -> list[dict[str, Any]]:
    chosen: list[dict[str, Any]] = []
    seen: set[str] = set()
    buckets = (
        [t for t in traces if (not t["bypassed"]) and t["accepted"] and t["reason"] == "accepted"],
        [t for t in traces if (not t["bypassed"]) and (not t["accepted"])],
        [t for t in traces if t["bypassed"]],
    )
    for bucket in buckets:
        for t in bucket[:4]:
            if t["sample_id"] not in seen and len(chosen) < limit:
                seen.add(t["sample_id"])
                chosen.append(t)
    for t in traces:
        if t["sample_id"] not in seen and len(chosen) < limit:
            seen.add(t["sample_id"])
            chosen.append(t)
    return chosen


def evaluate_split_calibration(
    samples: list[CalibrationSample],
    *,
    conf_thresholds: tuple[float, ...] = CONF_THRESHOLDS,
    max_edit_ratios: tuple[float, ...] = MAX_EDIT_RATIOS,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Run full 2D grid + Raw vs Unconditional vs Optimal paired bootstrap 95% CIs on one split."""
    if not samples:
        return {"n": 0, "grid": [], "examples": []}

    refs = [s.ref for s in samples]
    raws = [s.raw for s in samples]
    uncs = [s.sense_fixed for s in samples]
    n = len(samples)

    pair_cache: dict[tuple[str, str], tuple[int, int, int, int, bool, float, float]] = {}
    raw_summary, raw_cers, raw_wers, raw_exacts = _score_hypotheses(refs, raws, pair_cache=pair_cache)
    unc_summary, unc_cers, unc_wers, unc_exacts = _score_hypotheses(refs, uncs, pair_cache=pair_cache)

    raw_ms = sum(s.upstream_ms for s in samples) / n
    unc_ms = sum(s.upstream_ms + s.sense_ms for s in samples) / n
    raw_block = {**raw_summary, "amortized_ms_per_item": round(raw_ms, 2)}
    unc_block = {
        **unc_summary,
        "amortized_ms_per_item": round(unc_ms, 2),
        "sense_ms_per_item": round(sum(s.sense_ms for s in samples) / n, 2),
        "delta_cer_vs_raw_pct": round(unc_summary["cer_pct"] - raw_summary["cer_pct"], 4),
        "delta_wer_vs_raw_pct": round(unc_summary["wer_pct"] - raw_summary["wer_pct"], 4),
        "delta_exact_vs_raw_pct": round(unc_summary["exact_pct"] - raw_summary["exact_pct"], 2),
    }

    exact_confs = [s.calibrated_confidence for s, ex in zip(samples, raw_exacts) if ex >= 100.0]
    err_confs = [s.calibrated_confidence for s, ex in zip(samples, raw_exacts) if ex < 100.0]
    conf_summary = {
        "mean_calibrated_confidence": round(statistics.mean(s.calibrated_confidence for s in samples), 4),
        "mean_nonblank_prob": round(statistics.mean(s.mean_nonblank_prob for s in samples), 4),
        "mean_min_span_prob": round(statistics.mean(s.min_span_prob for s in samples), 4),
        "mean_frame_entropy": round(statistics.mean(s.mean_frame_entropy for s in samples), 4),
        "mean_blank_ratio": round(statistics.mean(s.blank_ratio for s in samples), 4),
        "mean_conf_exact_match": round(statistics.mean(exact_confs), 4) if exact_confs else None,
        "mean_conf_with_error": round(statistics.mean(err_confs), 4) if err_confs else None,
    }

    grid_cells: list[dict[str, Any]] = []
    best_key: tuple[float, float, float, float] | None = None
    best_bundle: tuple[dict[str, Any], list[float], list[float], list[float], list[dict[str, Any]]] | None = None

    for ct in conf_thresholds:
        for er in max_edit_ratios:
            cell, c_cers, c_wers, c_exacts, traces = evaluate_guard_cell(
                samples,
                conf_threshold=ct,
                max_edit_ratio=er,
                raw_summary=raw_summary,
                unc_summary=unc_summary,
                unc_amortized_ms=unc_ms,
                pair_cache=pair_cache,
            )
            grid_cells.append(cell)
            key = (cell["cer_pct"], cell["wer_pct"], -cell["exact_pct"], cell["amortized_ms_per_item"])
            if best_key is None or key < best_key:
                best_key = key
                best_bundle = (cell, c_cers, c_wers, c_exacts, traces)

    assert best_bundle is not None
    opt_cell, opt_cers, opt_wers, opt_exacts, opt_traces = best_bundle

    cis = {
        "optimal_vs_raw_cer_pct": paired_bootstrap_ci(opt_cers, raw_cers, n_resamples=bootstrap_resamples, seed=bootstrap_seed),
        "optimal_vs_raw_wer_pct": paired_bootstrap_ci(opt_wers, raw_wers, n_resamples=bootstrap_resamples, seed=bootstrap_seed + 1),
        "optimal_vs_raw_exact_pct": paired_bootstrap_ci(opt_exacts, raw_exacts, n_resamples=bootstrap_resamples, seed=bootstrap_seed + 2),
        "optimal_vs_unconditional_cer_pct": paired_bootstrap_ci(opt_cers, unc_cers, n_resamples=bootstrap_resamples, seed=bootstrap_seed + 3),
        "optimal_vs_unconditional_wer_pct": paired_bootstrap_ci(opt_wers, unc_wers, n_resamples=bootstrap_resamples, seed=bootstrap_seed + 4),
        "optimal_vs_unconditional_exact_pct": paired_bootstrap_ci(opt_exacts, unc_exacts, n_resamples=bootstrap_resamples, seed=bootstrap_seed + 5),
        "unconditional_vs_raw_cer_pct": paired_bootstrap_ci(unc_cers, raw_cers, n_resamples=bootstrap_resamples, seed=bootstrap_seed + 6),
        "unconditional_vs_raw_wer_pct": paired_bootstrap_ci(unc_wers, raw_wers, n_resamples=bootstrap_resamples, seed=bootstrap_seed + 7),
    }

    return {
        "n": n,
        "confidence_summary": conf_summary,
        "raw": raw_block,
        "unconditional_sense_fix": unc_block,
        "optimal_guard": opt_cell,
        "paired_bootstrap_ci": cis,
        "grid": grid_cells,
        "examples": _select_illustrative_examples(opt_traces, limit=10),
    }


def evaluate_modality_calibration(
    splits: dict[str, list[CalibrationSample]],
    *,
    conf_thresholds: tuple[float, ...] = CONF_THRESHOLDS,
    max_edit_ratios: tuple[float, ...] = MAX_EDIT_RATIOS,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Evaluate each split plus a pooled modality-level operating point across all splits."""
    split_reports: dict[str, Any] = {}
    pooled_samples: list[CalibrationSample] = []
    for idx, (split_k, items) in enumerate(splits.items()):
        split_reports[split_k] = evaluate_split_calibration(
            items,
            conf_thresholds=conf_thresholds,
            max_edit_ratios=max_edit_ratios,
            bootstrap_resamples=bootstrap_resamples,
            bootstrap_seed=bootstrap_seed + idx * 100,
        )
        pooled_samples.extend(items)

    pooled_eval = evaluate_split_calibration(
        pooled_samples,
        conf_thresholds=conf_thresholds,
        max_edit_ratios=max_edit_ratios,
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=bootstrap_seed + 900,
    )
    pooled_opt = pooled_eval.get("optimal_guard") or {}
    pooled_raw = pooled_eval.get("raw") or {}
    pooled_unc = pooled_eval.get("unconditional_sense_fix") or {}
    return {
        "splits": split_reports,
        "pooled_optimal": {
            "n": pooled_eval.get("n", 0),
            "conf_threshold": pooled_opt.get("conf_threshold"),
            "max_edit_ratio": pooled_opt.get("max_edit_ratio"),
            "raw_cer_pct": pooled_raw.get("cer_pct"),
            "unconditional_cer_pct": pooled_unc.get("cer_pct"),
            "guarded_cer_pct": pooled_opt.get("cer_pct"),
            "raw_wer_pct": pooled_raw.get("wer_pct"),
            "unconditional_wer_pct": pooled_unc.get("wer_pct"),
            "guarded_wer_pct": pooled_opt.get("wer_pct"),
            "raw_exact_pct": pooled_raw.get("exact_pct"),
            "unconditional_exact_pct": pooled_unc.get("exact_pct"),
            "guarded_exact_pct": pooled_opt.get("exact_pct"),
            "bypass_rate_pct": pooled_opt.get("bypass_rate_pct"),
            "rejection_rate_pct": pooled_opt.get("rejection_rate_pct"),
            "amortized_ms_per_item": pooled_opt.get("amortized_ms_per_item"),
            "speedup_vs_unconditional_x": pooled_opt.get("speedup_vs_unconditional_x"),
            "paired_bootstrap_ci": pooled_eval.get("paired_bootstrap_ci"),
        },
    }


def run_calibration_experiment(
    *,
    models_dir: Path | None = None,
    work_dir: Path = DEFAULT_WORK_DIR,
    out_path: Path = DEFAULT_OUT_PATH,
    ear_n: int = 150,
    read_n: int = 200,
    threads: int = 2,
    ear_beam_size: int = 8,
    sense_beam_size: int = 1,
    temperature: float = 1.0,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute EXP-CHAIN-001 end-to-end and write strict JSON output."""
    t0 = time.perf_counter()
    resolved_models = _resolve_models_dir(models_dir)

    if dry_run:
        ear_splits, read_splits = build_dry_run_samples(ear_n=ear_n, read_n=read_n, temperature=temperature)
    else:
        _ensure_pkgs(need_hf=True, need_raqm=True)
        work_dir.mkdir(parents=True, exist_ok=True)
        ear_splits = collect_ear_samples(
            resolved_models,
            n_per_split=ear_n,
            threads=threads,
            ear_beam_size=ear_beam_size,
            sense_beam_size=sense_beam_size,
            temperature=temperature,
        )
        read_splits = collect_read_samples(
            resolved_models,
            work_dir,
            n_per_split=read_n,
            threads=threads,
            sense_beam_size=sense_beam_size,
            temperature=temperature,
        )

    ear_report = evaluate_modality_calibration(
        ear_splits,
        conf_thresholds=CONF_THRESHOLDS,
        max_edit_ratios=MAX_EDIT_RATIOS,
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=bootstrap_seed,
    )
    read_report = evaluate_modality_calibration(
        read_splits,
        conf_thresholds=CONF_THRESHOLDS,
        max_edit_ratios=MAX_EDIT_RATIOS,
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=bootstrap_seed + 1000,
    )

    expected_cells = len(CONF_THRESHOLDS) * len(MAX_EDIT_RATIOS)
    all_splits = [
        *ear_report["splits"].values(),
        *read_report["splits"].values(),
    ]
    non_empty_splits = [sp for sp in all_splits if sp.get("n", 0) > 0]
    grid_ok = bool(non_empty_splits) and all(len(sp.get("grid", [])) == expected_cells for sp in non_empty_splits)
    beats_unc = bool(non_empty_splits) and all(
        float(sp["optimal_guard"]["cer_pct"]) <= float(sp["unconditional_sense_fix"]["cer_pct"]) + 1e-9
        for sp in non_empty_splits
    )
    non_degrading = bool(non_empty_splits) and all(
        float(sp["optimal_guard"]["cer_pct"]) <= float(sp["raw"]["cer_pct"]) + 1e-9
        for sp in non_empty_splits
    )

    payload: dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "schema_version": SCHEMA_VERSION,
        "dry_run": bool(dry_run),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "models_dir": str(resolved_models),
        "grid_spec": {
            "conf_thresholds": list(CONF_THRESHOLDS),
            "max_edit_ratios": list(MAX_EDIT_RATIOS),
            "length_ratio_bounds": [0.75, 1.30],
            "temperature": float(temperature),
            "bootstrap_resamples": int(bootstrap_resamples),
            "bootstrap_seed": int(bootstrap_seed),
        },
        "modalities": {
            "ear_to_sense": ear_report,
            "read_to_sense": read_report,
        },
        "gates": {
            "strict_json_finite": True,
            "grid_complete_35_cells_per_split": grid_ok,
            "optimal_beats_or_matches_unconditional_all_splits": beats_unc,
            "optimal_non_degrading_vs_raw_all_splits": non_degrading,
        },
    }

    clean = write_strict_json(out_path, payload)
    for mod_name, mod_rep in clean["modalities"].items():
        for sp_name, sp_rep in mod_rep["splits"].items():
            if not sp_rep.get("n"):
                continue
            r_cer = sp_rep["raw"]["cer_pct"]
            u_cer = sp_rep["unconditional_sense_fix"]["cer_pct"]
            o_blk = sp_rep["optimal_guard"]
            print(
                f"[exp-chain] {mod_name}/{sp_name} (n={sp_rep['n']}): "
                f"CER Raw={r_cer:.2f}% | Uncond={u_cer:.2f}% | Opt={o_blk['cer_pct']:.2f}% "
                f"(tau={o_blk['conf_threshold']:.2f}, rho={o_blk['max_edit_ratio']:.2f}, "
                f"bypass={o_blk['bypass_rate_pct']:.1f}%, reject={o_blk['rejection_rate_pct']:.1f}%, "
                f"ms={o_blk['amortized_ms_per_item']:.1f})",
                flush=True,
            )
    print(f"[exp-chain] Wrote strict JSON -> {out_path} in {clean['elapsed_s']}s | gates={clean['gates']}", flush=True)
    return clean


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models-dir", type=Path, default=None, help="Directory with shipped Ear/Read/Sense INT8 ONNX models")
    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR, help="Working directory for fonts/datasets")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH, help="Strict JSON output path")
    p.add_argument("--ear-n", type=int, default=150, help="Utterances per Ear split (SUBAK.KO, FLEURS-bn)")
    p.add_argument("--read-n", type=int, default=200, help="Lines per Read split (printed_multifont, bengali_ocr_synthetic_test)")
    p.add_argument("--threads", type=int, default=2, help="ONNX Runtime intra-op CPU threads")
    p.add_argument("--ear-beam-size", type=int, default=8, help="CTC prefix beam size for Ear decoding")
    p.add_argument("--sense-beam-size", type=int, default=1, help="Beam size for Sense <fix> decoding")
    p.add_argument("--temperature", type=float, default=1.0, help="Softmax temperature for CTC confidence calibration")
    p.add_argument("--bootstrap-resamples", type=int, default=DEFAULT_BOOTSTRAP_RESAMPLES, help="Paired bootstrap resamples")
    p.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED, help="Deterministic paired bootstrap seed")
    p.add_argument("--dry-run", action="store_true", help="Run zero-GPU/zero-network/zero-ONNX synthetic calibration sweep")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    ear_n = args.ear_n
    read_n = args.read_n
    if args.dry_run and ear_n == 150 and read_n == 200:
        ear_n = 40
        read_n = 40
    run_calibration_experiment(
        models_dir=args.models_dir,
        work_dir=args.work_dir,
        out_path=args.out,
        ear_n=ear_n,
        read_n=read_n,
        threads=args.threads,
        ear_beam_size=args.ear_beam_size,
        sense_beam_size=args.sense_beam_size,
        temperature=args.temperature,
        bootstrap_resamples=args.bootstrap_resamples,
        bootstrap_seed=args.bootstrap_seed,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
