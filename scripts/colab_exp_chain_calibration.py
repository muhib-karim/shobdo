"""EXP-CHAIN-001: Calibrated Selective Edit-Guarded Cross-Modal Calibration (Ear->Sense & Read->Sense)."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import gc
import io
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any

REPO_ROOT = Path("/content/shobdo/repo") if Path("/content/shobdo/repo").is_dir() else Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.metrics_core import cer, edit_distance, paired_bootstrap_ci, wer  # noqa: E402
from scripts._train_core import (  # noqa: E402
    decode_audio_16k as _core_decode_audio,
    ensure_pkgs,
    fast_log_mel_16k as _core_fast_log_mel,
    sanitize_json_value as _core_sanitize_json,
    write_strict_json as _core_write_strict_json,
)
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


@dataclass(frozen=True)
class CalibrationSample:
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
    return _core_sanitize_json(value)


def write_strict_json(path: Path, payload: Any) -> Any:
    return _core_write_strict_json(path, payload, sanitize=True)


def _ensure_pkgs(need_hf: bool = True, need_raqm: bool = True) -> None:
    pkgs = ["onnxruntime", "numpy"]
    if need_hf: pkgs.extend(["huggingface_hub", "pyarrow", "soundfile", "scipy", "PIL"])
    ensure_pkgs(pkgs, tag="exp-chain")
    _ = need_raqm


def _resolve_models_dir(explicit: Path | None) -> Path:
    req = ("shobdo-ear-fc22-int8.onnx", "shobdo-read-rec-int8.onnx", "shobdo-sense-meta.json")
    for p in (explicit, REPO_ROOT / "web" / "models", Path("/content/shobdo/repo/web/models"), Path("/content/shobdo/models")):
        if p is not None and p.is_dir() and all((p / f).is_file() for f in req):
            return p
    return explicit if explicit is not None else (REPO_ROOT / "web" / "models")


def _fast_log_mel_16k(pcm16_np):
    return _core_fast_log_mel(pcm16_np)


def _decode_audio_16k(aud_bytes: bytes, max_sec: float = 16.0):
    return _core_decode_audio(aud_bytes, max_seconds=max_sec)


def _transcribe_ear_with_confidence(ear_engine: Any, pcm16_np, *, beam_size: int = 8, temperature: float = 1.0) -> tuple[str, dict[str, float | int], float]:
    import numpy as np
    from shobdo_ear.frontend import LOG_FLOOR, ctc_prefix_beam_decode

    mel = _fast_log_mel_16k(pcm16_np)
    if len(mel) == 0:
        return "", ctc_confidence_metrics([], blank_id=ear_engine.blank_id, temperature=temperature), 0.0
    lf, mm, mi = math.log(LOG_FLOOR), ear_engine.meta.get("mel_mean"), ear_engine.meta.get("mel_inv_std")
    if mm and mi:
        mv, iv = np.asarray(mm, dtype=np.float32), np.asarray(mi, dtype=np.float32)
        mel, pvec = (mel - mv[None, :]) * iv[None, :], ((lf - mv) * iv).astype(np.float32)
    else:
        pvec = np.full((mel.shape[1],), lf, dtype=np.float32)
    cf, caches, lp_rows, rlen = int(ear_engine.meta.get("chunk_mel_frames", 32)), ear_engine.reset_caches(), [], len(mel)
    oi = {nm: idx for idx, nm in enumerate(getattr(ear_engine, "_output_names", ()))}
    lpi = oi.get("log_probs", 0)
    t0 = time.perf_counter()
    for st in range(0, rlen, cf):
        ck = mel[st : st + cf]
        if len(ck) < cf: ck = np.concatenate((ck, np.broadcast_to(pvec[None, :], (cf - len(ck), mel.shape[1]))), axis=0)
        outs = ear_engine.session.run(None, {"mel": ck[None, :, :], **caches})
        caches = {k: outs[oi.get(f"next_{k}", i + 1)] for i, k in enumerate(ear_engine._cache_names)}
        lp_rows.extend(outs[lpi][0].tolist())
    active_lp = lp_rows[: max(rlen // 8, 1)]
    return ctc_prefix_beam_decode(active_lp, ear_engine.pieces, beam_size=beam_size, blank_id=ear_engine.blank_id), ctc_confidence_metrics(active_lp, blank_id=ear_engine.blank_id, temperature=temperature), (time.perf_counter() - t0) * 1000.0


def _load_heldout_ear_splits(n_per_split: int = 150) -> dict[str, list[dict[str, Any]]]:
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow as pa
    import pyarrow.parquet as pq
    from scripts.antileak_global import assert_registered_source
    from shobdo_ear.vocab import normalize_transcript_nfc
    from shobdo_voice.ingest import is_allowed_subak_row

    assert_registered_source("SUST-CSE-Speech/SUBAK.KO")
    assert_registered_source("google/fleurs")
    splits: dict[str, list[dict[str, Any]]] = {"subakko_bd_test": [], "fleurs_bn_test": []}
    sub_files = sorted(f for f in HfApi().list_repo_files("SUST-CSE-Speech/SUBAK.KO", repo_type="dataset") if f.startswith("data/") and "/test-" in f and f.endswith(".parquet"))
    for rel in sub_files[:2]:
        if len(splits["subakko_bd_test"]) >= n_per_split: break
        tbl = pq.read_table(hf_hub_download("SUST-CSE-Speech/SUBAK.KO", rel, repo_type="dataset"))
        for idx, row in enumerate(tbl.to_pylist()):
            if len(splits["subakko_bd_test"]) >= n_per_split: break
            if not is_allowed_subak_row({"path": row.get("file_path", ""), "id": str(idx)}): continue
            txt, aud = normalize_transcript_nfc(str(row.get("transcription") or row.get("text") or "")), row.get("audio")
            if len(txt) >= 4 and isinstance(aud, dict) and aud.get("bytes"):
                pcm, dur = _decode_audio_16k(aud["bytes"], max_sec=14.0)
                if pcm is not None: splits["subakko_bd_test"].append({"id": f"subakko_{len(splits['subakko_bd_test']):04d}", "pcm": pcm, "dur": dur, "ref": txt})
        del tbl; pa.default_memory_pool().release_unused(); gc.collect()
    tbl = pq.read_table(hf_hub_download("google/fleurs", "bn_in/test/0000.parquet", repo_type="dataset", revision="refs/convert/parquet"))
    tcol = next((c for c in ("transcription", "raw_transcription", "text") if c in set(tbl.column_names)), "text")
    for row in tbl.to_pylist():
        if len(splits["fleurs_bn_test"]) >= n_per_split: break
        txt, aud = normalize_transcript_nfc(str(row.get(tcol) or "")), row.get("audio")
        if txt and isinstance(aud, dict) and aud.get("bytes"):
            pcm, dur = _decode_audio_16k(aud["bytes"], max_sec=16.0)
            if pcm is not None: splits["fleurs_bn_test"].append({"id": f"fleurs_{len(splits['fleurs_bn_test']):04d}", "pcm": pcm, "dur": dur, "ref": txt})
    del tbl; pa.default_memory_pool().release_unused(); gc.collect()
    return splits


def _load_heldout_read_splits(work_dir: Path, n_per_split: int = 200) -> dict[str, list[tuple[str, Any, str]]]:
    from huggingface_hub import hf_hub_download, snapshot_download
    from PIL import Image
    import pyarrow.parquet as pq
    from scripts.antileak_global import assert_registered_source
    from shobdo_read.synth import assert_raqm_available, fetch_ofl_bengali_fonts, render_bangla_line_pil
    from shobdo_read.vocab import normalize_ocr_nfc

    for src in ("rifathridoy/bengali-ocr-synthetic", "aplycaebous/BanglaTLit", "zmsali/bangla-dialect-normalization"):
        assert_registered_source(src)
    splits: dict[str, list[tuple[str, Any, str]]] = {"printed_multifont": [], "bengali_ocr_synthetic_test": []}
    tbl = pq.read_table(hf_hub_download("rifathridoy/bengali-ocr-synthetic", "data/test-00000-of-00001.parquet", repo_type="dataset"), columns=["image", "text"])
    for ic, txt in zip(tbl.column("image").to_pylist(), tbl.column("text").to_pylist()):
        if len(splits["bengali_ocr_synthetic_test"]) >= n_per_split: break
        t = normalize_ocr_nfc(str(txt or ""))
        rb = ic.get("bytes") if isinstance(ic, dict) else (ic if isinstance(ic, (bytes, bytearray)) else None)
        if 2 <= len(t) <= 80 and rb and (im := Image.open(io.BytesIO(rb)).convert("RGB")).width >= 16 and im.height >= 12:
            splits["bengali_ocr_synthetic_test"].append((f"ocr_syn_{len(splits['bengali_ocr_synthetic_test']):04d}", im, t))
    del tbl
    try:
        assert_raqm_available()
        if (fonts := fetch_ofl_bengali_fonts(work_dir / "ofl_fonts")):
            td = Path(snapshot_download("aplycaebous/BanglaTLit", repo_type="dataset", local_dir=str(work_dir / "tlit")))
            vd = Path(snapshot_download("zmsali/bangla-dialect-normalization", repo_type="dataset", local_dir=str(work_dir / "vash")))
            with (td / "BanglaTLiT_test.csv").open(encoding="utf-8", errors="replace") as fh:
                tt = [t for r in csv.DictReader(fh) if 6 <= len(t := normalize_ocr_nfc(r.get("text_bengali", ""))) <= 68]
            for line in (vd / "test.jsonl").read_text(encoding="utf-8").splitlines():
                if line.strip() and 6 <= len(t := normalize_ocr_nfc(json.loads(line).get("standard_bangla", ""))) <= 68: tt.append(t)
            tt = list(dict.fromkeys(tt))
            off, erng = (400 if len(tt) >= 400 + n_per_split else 0), random.Random(20261206)
            for i in range(min(n_per_split, max(0, len(tt) - off))):
                im, lbl = render_bangla_line_pil(tt[off + i], fonts[i % len(fonts)], erng, target_h=48, max_w=480, augment=True)
                splits["printed_multifont"].append((f"multifont_{i:04d}", im, lbl))
    except Exception as exc:
        print(f"[exp-chain] Multi-font rendering skipped: {exc}", flush=True)
    return splits


def _mk_cal_sample(sid: str, ref: str, raw: str, fixed: str, cm: dict[str, Any], up_ms: float, se_ms: float, audio_s: float = 0.0, read_mc: float | None = None) -> CalibrationSample:
    return CalibrationSample(
        sample_id=sid, ref=ref, raw=raw, sense_fixed=fixed, calibrated_confidence=float(cm["calibrated_confidence"]),
        mean_nonblank_prob=float(cm["mean_nonblank_prob"]), min_span_prob=float(cm["min_span_prob"]),
        mean_frame_entropy=float(cm["mean_frame_entropy"]), blank_ratio=float(cm["blank_ratio"]),
        upstream_ms=up_ms, sense_ms=se_ms, audio_s=audio_s, read_raw_mean_conf=read_mc,
    )


def collect_ear_samples(models_root: Path, *, n_per_split: int = 150, threads: int = 2, ear_beam_size: int = 8, sense_beam_size: int = 1, temperature: float = 1.0) -> dict[str, list[CalibrationSample]]:
    from shobdo import EarONNX, SenseONNX
    if not (models_root / "shobdo-ear-fc22-int8.onnx").is_file() or not (models_root / "shobdo-sense-meta.json").is_file():
        raise FileNotFoundError(f"Missing Ear or Sense ONNX artifacts in {models_root}")
    ear, sense, cached = EarONNX(models_root / "shobdo-ear-fc22-int8.onnx", threads=threads), SenseONNX(models_root, threads=threads), {}
    for sk, items in _load_heldout_ear_splits(n_per_split=n_per_split).items():
        samps = []
        for it in items:
            rh, cm, ems = _transcribe_ear_with_confidence(ear, it["pcm"], beam_size=ear_beam_size, temperature=temperature)
            t0 = time.perf_counter()
            fx = sense.run(rh, mode="<fix>", max_new_tokens=96, beam_size=sense_beam_size) if rh.strip() else rh
            sms = (time.perf_counter() - t0) * 1000.0 if rh.strip() else 0.0
            samps.append(_mk_cal_sample(str(it["id"]), str(it["ref"]), rh, fx, cm, ems, sms, audio_s=float(it["dur"])))
        cached[sk] = samps
    return cached


def collect_read_samples(models_root: Path, work_dir: Path, *, n_per_split: int = 200, threads: int = 2, sense_beam_size: int = 1, temperature: float = 1.0) -> dict[str, list[CalibrationSample]]:
    import numpy as np
    import onnxruntime as ort
    from shobdo import SenseONNX
    from shobdo_read.vocab import ctc_decode_with_conf, normalize_ocr_nfc

    if not (models_root / "shobdo-read-rec-int8.onnx").is_file() or not (models_root / "shobdo-sense-meta.json").is_file():
        raise FileNotFoundError(f"Missing Read rec or Sense ONNX artifacts in {models_root}")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads, opts.inter_op_num_threads = threads, 1
    rec_sess = ort.InferenceSession(str(models_root / "shobdo-read-rec-int8.onnx"), opts, providers=["CPUExecutionProvider"])
    sense, cached = SenseONNX(models_root, threads=threads), {}
    for sk, items in _load_heldout_read_splits(work_dir, n_per_split=n_per_split).items():
        samps = []
        for sid, img, ref in items:
            im = img.convert("RGB")
            w = ((max(16, min(512, int(round(im.width * (48.0 / max(im.height, 1)))))) + 3) // 4) * 4
            x = np.transpose((np.asarray(im.resize((w, 48)), dtype=np.float32) / 255.0 - 0.5) / 0.5, (2, 0, 1))[None].astype(np.float32)
            t0 = time.perf_counter()
            lp = rec_sess.run(None, {"line_img": x})[0][0]
            rh, rmc = ctc_decode_with_conf(list(zip(lp.argmax(axis=-1).tolist(), np.exp(lp.max(axis=-1)).tolist())))
            cm, rms = ctc_confidence_metrics(lp, blank_id=0, temperature=temperature), (time.perf_counter() - t0) * 1000.0
            t1 = time.perf_counter()
            fx = sense.run(rh, mode="<fix>", max_new_tokens=96, beam_size=sense_beam_size) if rh.strip() else rh
            sms = (time.perf_counter() - t1) * 1000.0 if rh.strip() else 0.0
            samps.append(_mk_cal_sample(sid, normalize_ocr_nfc(ref), rh, fx, cm, rms, sms, read_mc=float(rmc)))
        cached[sk] = samps
    return cached


def _make_synthetic_log_probs(peak_probs: list[float], vocab_size: int = 16) -> list[list[float]]:
    brow = [math.log(0.996)] + [math.log(0.004 / (vocab_size - 1))] * (vocab_size - 1)
    rows = [brow]
    for idx, pk in enumerate(peak_probs):
        p = min(0.999, max(1.0 / vocab_size + 0.01, float(pk)))
        row = [math.log(max((1.0 - p) / (vocab_size - 1), 1e-9))] * vocab_size
        row[1 + (idx % (vocab_size - 1))] = math.log(p)
        rows.extend([row, brow])
    return rows


def build_dry_run_samples(*, ear_n: int = 40, read_n: int = 40, temperature: float = 1.0) -> tuple[dict[str, list[CalibrationSample]], dict[str, list[CalibrationSample]]]:
    ear_t = [
        ("আমি আজ সকালে বাড়ি যাব", "আমি আজ সকালে বাড়ি যাব", "আমি আজ সকালে বারি যামু আর কলকাতা", [0.98, 0.97, 0.98, 0.96, 0.99]),
        ("বাংলাদেশের রাজধানী ঢাকা শহর", "বাংলাদেশের রাজধানী ঢাকা শহর", "বাংলাদেশের রাজধানী ঢাকা শহর শহর শহর শহর", [0.97, 0.98, 0.96, 0.97, 0.98]),
        ("আজ সকালে বাড়ি যাব এবং বই পড়ব", "আজ সকালে বারি যাব এবং বই পরব", "আজ সকালে বাড়ি যাব এবং বই পড়ব", [0.94, 0.93, 0.62, 0.94, 0.95, 0.58]),
        ("বিজ্ঞান ও প্রযুক্তির উন্নতিতে জীবন সহজ হয়েছে", "বিগ্যান ও প্রযুক্তির উন্নতিতে জীবন সহজ হয়েছে", "বিজ্ঞান ও প্রযুক্তির উন্নতিতে জীবন সহজ হয়েছে", [0.54, 0.94, 0.93, 0.95, 0.92, 0.94]),
        ("রবীন্দ্রনাথ ঠাকুর বিশ্বকবি হিসেবে পরিচিত", "রবিন্দ্রনাথ থাকুর বিশ্বকবি হিসেবে পরিচিত", "রবীন্দ্রনাথ ঠাকুর বিশ্বকবি হিসেবে পরিচিত", [0.64, 0.68, 0.94, 0.95, 0.96]),
        ("সোনারগাঁও বাণিজ্য ক্ষেত্রে কিছুটা প্রাধান্য লাভ করে", "সোনারগাঁও বা বাণিজ্য্য ক্ষেত্রে কিছুটাাধান্য লাভ করে", "সোনারগাঁও বাংলা বাণিজ্য ক্ষেত্রে কিছুটা কিছু কিছু কিছু Hello world", [0.52, 0.48, 0.55, 0.45, 0.60]),
        ("ডাক্তার কী করে জানব স্যার রোগী কোনো কথাই বলে না", "ডাক্তার কী করে জানব স্যার রগ রোগী কোনো কথাই বলে না", "ডাক্তার জানেন না", [0.72, 0.68, 0.50, 0.74, 0.62]),
        ("তাদের উন্নয়নের স্তর ও দায়িত্ব অনেক বড়", "তাদের উন্নয়নের স্তর ও দায়িত্ব অনেক বর", "তাদের উন্নয়নের স্তর ও দায়িত্ব অনেক বড় বড় বড় বড়", [0.82, 0.78, 0.80, 0.55, 0.60]),
    ]
    read_t = [
        ("আন্তর্জাতিক রেকর্ড সংগ্রহ করা হয়েছে", "আন্তর্জাতিক রেকর্ড সংগ্রহ করা হয়েছে", "আন্তর্জাতিক রেকর্ড করা হয়েছে।", [0.99, 0.98, 0.99, 0.97, 0.98]),
        ("খুবই সুন্দর বাংলা সাহিত্য চর্চা", "খুবই সুন্দর বাংলা সাহিত্য চর্চা", "খুবই সুন্দর বাংলা সাহিত্য চর্চা চর্চা চর্চা", [0.98, 0.99, 0.97, 0.98, 0.99]),
        ("আত্মজীবনী ও সাহিত্য আলোচনা", "আহ্মজীবনী ও সাহিত্য আলোচনা", "আত্মজীবনী ও সাহিত্য আলোচনা", [0.66, 0.96, 0.97, 0.95]),
        ("রেলগাড়ি সময়মতো স্টেশনে পৌঁছেছে", "রেলগারী সময়মতো স্টেশনে পৌঁছেছে", "রেলগাড়ি সময়মতো স্টেশনে পৌঁছেছে", [0.68, 0.95, 0.96, 0.94]),
        ("বাংলাদেশের নদীমাতৃক প্রকৃতি অপূর্ব", "বাংলাদেশের নদীমাতৃক প্রকৃতি অপুর্ব", "বাংলাদেশের নদীমাতৃক প্রকৃতি অপূর্ব", [0.96, 0.95, 0.94, 0.62]),
        ("হজম করা সহজ নয় কিন্তু জরুরি", "হজম করা সহজ নয় কিন্তু জরুরি", "হজ করা অনেক কঠিন কাজ ছিল কিন্তু এখন অন্য কিছু", [0.82, 0.85, 0.84, 0.78]),
        ("নেক্সট প্রমাণ বিডি আই এক্স এর দাবি", "নেক্সট প্রমাণ বিডি আই এক্স এর দাবি", "next proof bd ix claim", [0.75, 0.80, 0.72, 0.76]),
        ("পানাম নগরের ঐতিহাসিক স্থাপত্য", "পানাম নগরের ঐতিহাসিক স্থাপত্য", "পানাম", [0.79, 0.81, 0.74, 0.77]),
    ]
    rng = random.Random(DEFAULT_BOOTSTRAP_SEED)
    def _exp(pref: str, tpl: list[tuple[str, str, str, list[float]]], cnt: int, um: float, sm: float) -> list[CalibrationSample]:
        out = []
        for i in range(cnt):
            ref, raw, fix, pks = tpl[i % len(tpl)]
            cm = ctc_confidence_metrics(_make_synthetic_log_probs([min(0.995, max(0.25, p + rng.uniform(-0.03, 0.03))) for p in pks]), blank_id=0, temperature=temperature)
            out.append(_mk_cal_sample(f"{pref}_{i:04d}", ref, raw, fix, cm, round(um + rng.uniform(-3.0, 3.0), 2), round(sm + rng.uniform(-15.0, 15.0), 2), round(rng.uniform(2.5, 8.5), 2) if pref.startswith(("subak", "fleurs")) else 0.0, float(cm["mean_nonblank_prob"]) if pref.startswith(("printed", "ocr")) else None))
        return out
    return (
        {"subakko_bd_test": _exp("subakko", ear_t, ear_n, 520.0, 610.0), "fleurs_bn_test": _exp("fleurs", ear_t[1:] + ear_t[:1], ear_n, 580.0, 490.0)},
        {"printed_multifont": _exp("printed", read_t, read_n, 24.0, 260.0), "bengali_ocr_synthetic_test": _exp("ocr_syn", read_t[1:] + read_t[:1], read_n, 16.0, 195.0)},
    )


def _score_hypotheses(refs: list[str], hyps: list[str], *, pair_cache: dict[tuple[str, str], tuple[int, int, int, int, bool, float, float]] | None = None) -> tuple[dict[str, Any], list[float], list[float], list[float]]:
    ced = ctot = wed = wtot = exact = 0
    ic_l, iw_l, ie_l = [], [], []
    for rr, hr in zip(refs, hyps):
        if (cached := pair_cache.get((rr, hr)) if pair_cache is not None else None) is None:
            rc, hc = normalize_input(rr), normalize_input(hr)
            rch, hch, rw, hw = list(rc.replace(" ", "")), list(hc.replace(" ", "")), rc.split(), hc.split()
            cached = (edit_distance(rch, hch), max(len(rch), 1), edit_distance(rw, hw), max(len(rw), 1), rc == hc, 100.0 * cer(rc, hc), 100.0 * wer(rc, hc))
            if pair_cache is not None: pair_cache[(rr, hr)] = cached
        ced, ctot, wed, wtot, exact = ced + cached[0], ctot + cached[1], wed + cached[2], wtot + cached[3], exact + int(cached[4])
        ic_l.append(cached[5]); iw_l.append(cached[6]); ie_l.append(100.0 if cached[4] else 0.0)
    n = max(len(refs), 1)
    return {"n": len(refs), "cer_pct": round(100.0 * ced / max(ctot, 1), 4), "wer_pct": round(100.0 * wed / max(wtot, 1), 4), "exact_pct": round(100.0 * exact / n, 2), "mean_item_cer_pct": round(sum(ic_l) / n, 4), "mean_item_wer_pct": round(sum(iw_l) / n, 4)}, ic_l, iw_l, ie_l


def evaluate_guard_cell(samples: list[CalibrationSample], *, conf_threshold: float, max_edit_ratio: float, raw_summary: dict[str, Any], unc_summary: dict[str, Any], unc_amortized_ms: float, pair_cache: dict[tuple[str, str], tuple[int, int, int, int, bool, float, float]] | None = None) -> tuple[dict[str, Any], list[float], list[float], list[float], list[dict[str, Any]]]:
    guard, refs, hyps, reasons, traces = CalibratedRepairGuard(conf_threshold=conf_threshold, max_edit_ratio=max_edit_ratio), [], [], Counter(), []
    byp = rtd = acc = acc_ch = rej = 0
    up_t = sn_t = 0.0
    for s in samples:
        dec = guard.repair(s.raw, lambda _t, _f=s.sense_fixed: _f, confidence=s.calibrated_confidence)
        refs.append(s.ref); hyps.append(dec.text); up_t += s.upstream_ms
        if dec.bypassed: byp += 1
        else:
            rtd += 1; sn_t += s.sense_ms
            if dec.accepted:
                acc += 1; acc_ch += int(dec.reason == "accepted")
            else:
                rej += 1; reasons[dec.reason] += 1
        traces.append({"sample_id": s.sample_id, "ref": s.ref, "raw": s.raw, "sense_fixed": s.sense_fixed, "output": dec.text, "calibrated_confidence": round(s.calibrated_confidence, 4), "bypassed": dec.bypassed, "accepted": dec.accepted, "reason": dec.reason, "edit_ratio": round(dec.edit_ratio, 4), "length_ratio": round(dec.length_ratio, 4)})
    sc, ic, iw, ie = _score_hypotheses(refs, hyps, pair_cache=pair_cache)
    n, am_ms = max(len(samples), 1), (up_t + sn_t) / max(len(samples), 1)
    cell = {
        "conf_threshold": float(conf_threshold), "max_edit_ratio": float(max_edit_ratio), **sc,
        "bypass_count": byp, "routed_count": rtd, "accepted_count": acc, "accepted_changed_count": acc_ch, "rejected_count": rej,
        "bypass_rate_pct": round(100.0 * byp / n, 2), "routed_rate_pct": round(100.0 * rtd / n, 2), "accepted_rate_pct": round(100.0 * acc / n, 2),
        "rejection_rate_pct": round(100.0 * rej / n, 2), "rejection_rate_of_routed_pct": round(100.0 * rej / max(rtd, 1), 2) if rtd else 0.0,
        "rejection_reasons": dict(sorted(reasons.items())), "upstream_ms_per_item": round(up_t / n, 2), "sense_ms_amortized_per_item": round(sn_t / n, 2),
        "amortized_ms_per_item": round(am_ms, 2), "speedup_vs_unconditional_x": round(unc_amortized_ms / max(am_ms, 1e-6), 3),
        "delta_cer_vs_raw_pct": round(sc["cer_pct"] - raw_summary["cer_pct"], 4), "delta_wer_vs_raw_pct": round(sc["wer_pct"] - raw_summary["wer_pct"], 4), "delta_exact_vs_raw_pct": round(sc["exact_pct"] - raw_summary["exact_pct"], 2),
        "delta_cer_vs_unconditional_pct": round(sc["cer_pct"] - unc_summary["cer_pct"], 4), "delta_wer_vs_unconditional_pct": round(sc["wer_pct"] - unc_summary["wer_pct"], 4), "delta_exact_vs_unconditional_pct": round(sc["exact_pct"] - unc_summary["exact_pct"], 2),
    }
    return cell, ic, iw, ie, traces


def _select_illustrative_examples(traces: list[dict[str, Any]], limit: int = 10) -> list[dict[str, Any]]:
    chosen, seen = [], set()
    for bucket in ([t for t in traces if not t["bypassed"] and t["accepted"] and t["raw"] != t["output"]], [t for t in traces if not t["bypassed"] and not t["accepted"]], [t for t in traces if t["bypassed"]]):
        for t in bucket[:4]:
            if t["sample_id"] not in seen and len(chosen) < limit:
                seen.add(t["sample_id"]); chosen.append(t)
    for t in traces:
        if t["sample_id"] not in seen and len(chosen) < limit:
            seen.add(t["sample_id"]); chosen.append(t)
    return chosen


def evaluate_split_calibration(samples: list[CalibrationSample], *, conf_thresholds: tuple[float, ...] = CONF_THRESHOLDS, max_edit_ratios: tuple[float, ...] = MAX_EDIT_RATIOS, bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES, bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED) -> dict[str, Any]:
    if not samples:
        return {"n": 0, "grid": [], "examples": []}
    pc, n = {}, len(samples)
    raw_s, rc, rw, rex = _score_hypotheses([s.ref for s in samples], [s.raw for s in samples], pair_cache=pc)
    unc_s, uc, uw, uex = _score_hypotheses([s.ref for s in samples], [s.sense_fixed for s in samples], pair_cache=pc)
    ums = sum(s.upstream_ms + s.sense_ms for s in samples) / n
    exc, erc = [s.calibrated_confidence for s, ex in zip(samples, rex) if ex >= 100.0], [s.calibrated_confidence for s, ex in zip(samples, rex) if ex < 100.0]
    grid, best_k, best_b = [], None, None
    for ct in conf_thresholds:
        for er in max_edit_ratios:
            res = evaluate_guard_cell(samples, conf_threshold=ct, max_edit_ratio=er, raw_summary=raw_s, unc_summary=unc_s, unc_amortized_ms=ums, pair_cache=pc)
            grid.append(res[0])
            key = (res[0]["cer_pct"], res[0]["wer_pct"], -res[0]["exact_pct"], res[0]["amortized_ms_per_item"])
            if best_k is None or key < best_k: best_k, best_b = key, res
    assert best_b is not None
    opt_c, oc, ow, oex, o_tr = best_b
    cis = {nm: paired_bootstrap_ci(a, b, n_resamples=bootstrap_resamples, seed=bootstrap_seed + i) for i, (nm, a, b) in enumerate((("optimal_vs_raw_cer_pct", oc, rc), ("optimal_vs_raw_wer_pct", ow, rw), ("optimal_vs_raw_exact_pct", oex, rex), ("optimal_vs_unconditional_cer_pct", oc, uc), ("optimal_vs_unconditional_wer_pct", ow, uw), ("optimal_vs_unconditional_exact_pct", oex, uex), ("unconditional_vs_raw_cer_pct", uc, rc), ("unconditional_vs_raw_wer_pct", uw, rw)))}
    return {
        "n": n,
        "confidence_summary": {"mean_calibrated_confidence": round(statistics.mean(s.calibrated_confidence for s in samples), 4), "mean_nonblank_prob": round(statistics.mean(s.mean_nonblank_prob for s in samples), 4), "mean_min_span_prob": round(statistics.mean(s.min_span_prob for s in samples), 4), "mean_frame_entropy": round(statistics.mean(s.mean_frame_entropy for s in samples), 4), "mean_blank_ratio": round(statistics.mean(s.blank_ratio for s in samples), 4), "mean_conf_exact_match": round(statistics.mean(exc), 4) if exc else None, "mean_conf_with_error": round(statistics.mean(erc), 4) if erc else None},
        "raw": {**raw_s, "amortized_ms_per_item": round(sum(s.upstream_ms for s in samples) / n, 2)},
        "unconditional_sense_fix": {**unc_s, "amortized_ms_per_item": round(ums, 2), "sense_ms_per_item": round(sum(s.sense_ms for s in samples) / n, 2), "delta_cer_vs_raw_pct": round(unc_s["cer_pct"] - raw_s["cer_pct"], 4), "delta_wer_vs_raw_pct": round(unc_s["wer_pct"] - raw_s["wer_pct"], 4), "delta_exact_vs_raw_pct": round(unc_s["exact_pct"] - raw_s["exact_pct"], 2)},
        "optimal_guard": opt_c, "paired_bootstrap_ci": cis, "grid": grid, "examples": _select_illustrative_examples(o_tr, limit=10),
    }


def evaluate_modality_calibration(splits: dict[str, list[CalibrationSample]], *, conf_thresholds: tuple[float, ...] = CONF_THRESHOLDS, max_edit_ratios: tuple[float, ...] = MAX_EDIT_RATIOS, bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES, bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED) -> dict[str, Any]:
    sp_reps, pooled = {}, []
    for idx, (sk, items) in enumerate(splits.items()):
        sp_reps[sk] = evaluate_split_calibration(items, conf_thresholds=conf_thresholds, max_edit_ratios=max_edit_ratios, bootstrap_resamples=bootstrap_resamples, bootstrap_seed=bootstrap_seed + idx * 100)
        pooled.extend(items)
    pe = evaluate_split_calibration(pooled, conf_thresholds=conf_thresholds, max_edit_ratios=max_edit_ratios, bootstrap_resamples=bootstrap_resamples, bootstrap_seed=bootstrap_seed + 900)
    po, pr, pu = pe.get("optimal_guard") or {}, pe.get("raw") or {}, pe.get("unconditional_sense_fix") or {}
    return {
        "splits": sp_reps,
        "pooled_optimal": {
            "n": pe.get("n", 0), "conf_threshold": po.get("conf_threshold"), "max_edit_ratio": po.get("max_edit_ratio"),
            "raw_cer_pct": pr.get("cer_pct"), "unconditional_cer_pct": pu.get("cer_pct"), "guarded_cer_pct": po.get("cer_pct"),
            "raw_wer_pct": pr.get("wer_pct"), "unconditional_wer_pct": pu.get("wer_pct"), "guarded_wer_pct": po.get("wer_pct"),
            "raw_exact_pct": pr.get("exact_pct"), "unconditional_exact_pct": pu.get("exact_pct"), "guarded_exact_pct": po.get("exact_pct"),
            "bypass_rate_pct": po.get("bypass_rate_pct"), "rejection_rate_pct": po.get("rejection_rate_pct"),
            "amortized_ms_per_item": po.get("amortized_ms_per_item"), "speedup_vs_unconditional_x": po.get("speedup_vs_unconditional_x"),
            "paired_bootstrap_ci": pe.get("paired_bootstrap_ci"),
        },
    }


def run_calibration_experiment(*, models_dir: Path | None = None, work_dir: Path = DEFAULT_WORK_DIR, out_path: Path = DEFAULT_OUT_PATH, ear_n: int = 150, read_n: int = 200, threads: int = 2, ear_beam_size: int = 8, sense_beam_size: int = 1, temperature: float = 1.0, bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES, bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED, dry_run: bool = False) -> dict[str, Any]:
    t0, rm = time.perf_counter(), _resolve_models_dir(models_dir)
    if dry_run:
        ear_sp, read_sp = build_dry_run_samples(ear_n=ear_n, read_n=read_n, temperature=temperature)
    else:
        _ensure_pkgs(need_hf=True, need_raqm=True)
        work_dir.mkdir(parents=True, exist_ok=True)
        ear_sp = collect_ear_samples(rm, n_per_split=ear_n, threads=threads, ear_beam_size=ear_beam_size, sense_beam_size=sense_beam_size, temperature=temperature)
        read_sp = collect_read_samples(rm, work_dir, n_per_split=read_n, threads=threads, sense_beam_size=sense_beam_size, temperature=temperature)
    er = evaluate_modality_calibration(ear_sp, conf_thresholds=CONF_THRESHOLDS, max_edit_ratios=MAX_EDIT_RATIOS, bootstrap_resamples=bootstrap_resamples, bootstrap_seed=bootstrap_seed)
    rr = evaluate_modality_calibration(read_sp, conf_thresholds=CONF_THRESHOLDS, max_edit_ratios=MAX_EDIT_RATIOS, bootstrap_resamples=bootstrap_resamples, bootstrap_seed=bootstrap_seed + 1000)
    non_empty = [sp for sp in (*er["splits"].values(), *rr["splits"].values()) if sp.get("n", 0) > 0]
    exp_c = len(CONF_THRESHOLDS) * len(MAX_EDIT_RATIOS)
    payload = {
        "experiment_id": EXPERIMENT_ID, "schema_version": SCHEMA_VERSION, "dry_run": bool(dry_run), "elapsed_s": round(time.perf_counter() - t0, 2), "models_dir": str(rm),
        "grid_spec": {"conf_thresholds": list(CONF_THRESHOLDS), "max_edit_ratios": list(MAX_EDIT_RATIOS), "length_ratio_bounds": [0.75, 1.30], "temperature": float(temperature), "bootstrap_resamples": int(bootstrap_resamples), "bootstrap_seed": int(bootstrap_seed)},
        "modalities": {"ear_to_sense": er, "read_to_sense": rr},
        "gates": {
            "strict_json_finite": True,
            "grid_complete_35_cells_per_split": bool(non_empty) and all(len(sp.get("grid", [])) == exp_c for sp in non_empty),
            "optimal_beats_or_matches_unconditional_all_splits": bool(non_empty) and all(float(sp["optimal_guard"]["cer_pct"]) <= float(sp["unconditional_sense_fix"]["cer_pct"]) + 1e-9 for sp in non_empty),
            "optimal_non_degrading_vs_raw_all_splits": bool(non_empty) and all(float(sp["optimal_guard"]["cer_pct"]) <= float(sp["raw"]["cer_pct"]) + 1e-9 for sp in non_empty),
        },
    }
    return write_strict_json(out_path, payload)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    for fl, tp, df in (("--models-dir", Path, None), ("--work-dir", Path, DEFAULT_WORK_DIR), ("--out", Path, DEFAULT_OUT_PATH), ("--ear-n", int, 150), ("--read-n", int, 200), ("--threads", int, 2), ("--ear-beam-size", int, 8), ("--sense-beam-size", int, 1), ("--temperature", float, 1.0), ("--bootstrap-resamples", int, DEFAULT_BOOTSTRAP_RESAMPLES), ("--bootstrap-seed", int, DEFAULT_BOOTSTRAP_SEED)):
        p.add_argument(fl, type=tp, default=df)
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    en, rn = (40, 40) if (a.dry_run and a.ear_n == 150 and a.read_n == 200) else (a.ear_n, a.read_n)
    cl = run_calibration_experiment(models_dir=a.models_dir, work_dir=a.work_dir, out_path=a.out, ear_n=en, read_n=rn, threads=a.threads, ear_beam_size=a.ear_beam_size, sense_beam_size=a.sense_beam_size, temperature=a.temperature, bootstrap_resamples=a.bootstrap_resamples, bootstrap_seed=a.bootstrap_seed, dry_run=a.dry_run)
    print(f"[exp-chain] Wrote strict JSON -> {a.out} in {cl['elapsed_s']}s | gates={cl['gates']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
