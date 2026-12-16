#!/usr/bin/env python3
"""EXP-STRESS-001: Multi-SNR Acoustic + Visual Stress & 4-Modality Roofline Benchmark."""

from __future__ import annotations

import argparse
import csv
import gc
import io
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.metrics_core import cer as _cer_unit, edit_distance as _edit_distance, paired_bootstrap_ci, wer as _wer_unit
from scripts._train_core import (
    add_noise_at_snr_db,
    assert_finite_json,
    decode_audio_16k as _core_decode_16k,
    fast_log_mel_16k as _fast_log_mel_16k,
    get_process_rss_mb,
    iter_hf_parquet_rows,
    measure_snr_db,
    percentile as _percentile,
    sanitize_json_value,
    stream_ear_log_probs as _stream_ear_log_probs,
    verify_clean_provenance,
    write_strict_json as _core_write_strict_json,
)
from shobdo_ear.vocab import normalize_transcript_nfc
from shobdo_read.vocab import normalize_ocr_nfc

EXPERIMENT_ID, SCHEMA_VERSION, DEFAULT_SEED = "EXP-STRESS-001", 1, 20261215
DEFAULT_OUTPUT_FILENAME = "multimodal_robustness_v1.json"
SNR_LEVELS: tuple[tuple[str, float | None], ...] = (("clean", None), ("20db", 20.0), ("10db", 10.0), ("5db", 5.0), ("0db", 0.0))
NOISE_TYPES: tuple[str, ...] = ("white", "babble")
OCR_STRESS_CONDITIONS: tuple[str, ...] = ("clean", "gaussian_blur_sigma1_2", "rotation_pm5deg", "low_contrast_0_45x", "jpeg_q25")
SNR_TOLERANCE_DB = 0.25
REQUIRED_PROVENANCE_IDS: tuple[str, ...] = (
    "SUST-CSE-Speech/SUBAK.KO", "aplycaebous/BanglaTLit", "zmsali/bangla-dialect-normalization",
    "rifathridoy/bengali-ocr-synthetic", "google-fonts/bengali-ofl-12",
)
DRY_RUN_BANGLA_REFS: tuple[str, ...] = (
    "বাংলাদেশের রাজধানী ঢাকা শহরে আজ সকালে হালকা বৃষ্টি হয়েছে",
    "আমি আজ দুপুরে বিশ্ববিদ্যালয়ে গিয়ে আমার বন্ধুর সাথে দেখা করব",
    "ডিজিটাল শিক্ষা ব্যবস্থায় বাংলা ভাষা প্রযুক্তির গুরুত্ব অপরিসীম",
    "সকালবেলা নদীর তীরে হাঁটতে খুব ভালো লাগে এবং মন শান্ত হয়",
    "অফিসের জরুরি মিটিং শেষে বিকেলে বাড়ি ফিরে বিশ্রাম নেব",
    "আন্তর্জাতিক মাতৃভাষা দিবসে শহিদ মিনারে ফুল দিয়ে শ্রদ্ধা জানানো হয়",
)
VOICE_ROOFLINE_PROBES: tuple[str, ...] = (
    "বাংলাদেশ দক্ষিণ এশিয়ার একটি সুন্দর ও সমৃদ্ধ দেশ।",
    "আমি আজ সকালে অফিসে গিয়ে গুরুত্বপূর্ণ মিটিংয়ে অংশ নেব।",
    "প্রযুক্তির উন্নয়নে বাংলা ভাষা এখন আরও সহজলভ্য হয়ে উঠেছে।",
)
SENSE_ROOFLINE_PROBES: tuple[tuple[str, str], ...] = (
    ("<bn>", "ami aj sokale dhaka jabo ebong office e meeting korbo"),
    ("<fix>", "আমি আজ সকালে বারি যাব এবং আকাস অনেক পরিস্কার।"),
    ("<dialect>", "মুই এউক্কা ভাল মানু হইতে চাই"),
    ("<roman>", "আমি বাংলায় গান গাই।"),
    ("<g2p>", "বিজ্ঞান ও শিক্ষা"),
    ("<punct>", "আমি কাল ঢাকা যাব তুমি কি যাবে"),
)


def _all_finite(obj: Any) -> bool:
    try:
        assert_finite_json(obj)
        return True
    except ValueError:
        return False


def write_strict_json(path: Path, payload: dict[str, Any]) -> None:
    if not _all_finite(payload):
        raise ValueError("Refusing to serialize non-finite (NaN/Inf) value in telemetry JSON")
    _core_write_strict_json(path, payload, sanitize=False)


def verify_stress_provenance(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    return verify_clean_provenance(repo_root, required_sources=REQUIRED_PROVENANCE_IDS)


def parse_csv_ints(spec: str) -> list[int]:
    if not (vals := [int(x.strip()) for x in spec.split(",") if x.strip()]) or any(v <= 0 for v in vals):
        raise ValueError(f"Invalid positive int list: {spec!r}")
    return vals


def parse_tasks_arg(spec: str) -> list[str]:
    valid = ("speech", "ocr", "roofline")
    if (tok := spec.strip().lower()) == "all":
        return list(valid)
    parts = [p.strip().lower() for p in tok.split(",") if p.strip()]
    if not parts or any(p not in valid for p in parts):
        raise ValueError(f"Invalid --tasks {spec!r}; valid: all or subset of {valid}")
    return list(dict.fromkeys(parts))


def add_noise_at_exact_snr_db(wav: Any, snr_db: float | int | str | None, *, noise_type: str = "white", seed: int = DEFAULT_SEED, sample_rate: int = 16000) -> Any:
    if noise_type not in NOISE_TYPES:
        raise ValueError(f"Unsupported noise_type {noise_type!r}; expected one of {NOISE_TYPES}")
    is_clean = snr_db is None or (isinstance(snr_db, str) and snr_db.strip().lower() == "clean")
    target = 0.0 if is_clean else float(snr_db)  # type: ignore[arg-type]
    if not is_clean and not math.isfinite(target):
        raise ValueError(f"snr_db must be finite or 'clean', got {snr_db!r}")
    return add_noise_at_snr_db(wav, "clean" if is_clean else noise_type, snr_db=target, seed=seed, sample_rate=sample_rate)


def apply_ocr_visual_stress_pil(img: Any, condition: str, *, item_idx: int = 0) -> Any:
    from PIL import Image, ImageEnhance, ImageFilter
    rgb = img.convert("RGB")
    if condition == "clean":
        return rgb.copy()
    if condition == "gaussian_blur_sigma1_2":
        return rgb.filter(ImageFilter.GaussianBlur(radius=1.2))
    if condition == "rotation_pm5deg":
        corners = [rgb.getpixel((0, 0)), rgb.getpixel((rgb.width - 1, 0)), rgb.getpixel((0, rgb.height - 1))]
        bg = tuple(int(round(sum(c[ch] for c in corners) / 3)) for ch in range(3))
        return rgb.rotate(5.0 if item_idx % 2 == 0 else -5.0, resample=Image.BICUBIC, expand=True, fillcolor=bg)
    if condition == "low_contrast_0_45x":
        return ImageEnhance.Contrast(rgb).enhance(0.45)
    if condition == "jpeg_q25":
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=25, subsampling=2)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    raise ValueError(f"Unknown OCR stress condition: {condition!r}")


def _pure_bitmap_perturb(grid: list[list[float]], condition: str, item_idx: int = 0) -> list[list[float]]:
    h, w = len(grid), len(grid[0]) if grid else 0
    if condition == "clean" or h == 0 or w == 0:
        return [list(r) for r in grid]
    if condition == "gaussian_blur_sigma1_2":
        offs = (-2, -1, 0, 1, 2)
        k1 = [math.exp(-(d * d) / (2.0 * 1.44)) for d in offs]
        ks = sum(k1)
        k1 = [v / ks for v in k1]
        tmp = [[sum(k1[i] * grid[r][min(max(c + d, 0), w - 1)] for i, d in enumerate(offs)) for c in range(w)] for r in range(h)]
        return [[sum(k1[i] * tmp[min(max(r + d, 0), h - 1)][c] for i, d in enumerate(offs)) for c in range(w)] for r in range(h)]
    if condition == "rotation_pm5deg":
        ar = math.radians(5.0 if item_idx % 2 == 0 else -5.0)
        ca, sa, cy, cx = math.cos(ar), math.sin(ar), (h - 1) / 2.0, (w - 1) / 2.0
        return [[grid[sy][sx] if (0 <= (sy := int(round(-sa * (c - cx) + ca * (r - cy) + cy))) < h and 0 <= (sx := int(round(ca * (c - cx) + sa * (r - cy) + cx))) < w) else 240.0 for c in range(w)] for r in range(h)]
    if condition == "low_contrast_0_45x":
        mv = sum(sum(r) for r in grid) / float(h * w)
        return [[min(255.0, max(0.0, mv + 0.45 * (px - mv))) for px in row] for row in grid]
    if condition == "jpeg_q25":
        out = [[0.0] * w for _ in range(h)]
        for r0 in range(0, h, 8):
            for c0 in range(0, w, 8):
                r1, c1 = min(h, r0 + 8), min(w, c0 + 8)
                bm = sum(grid[r][c] for r in range(r0, r1) for c in range(c0, c1)) / float((r1 - r0) * (c1 - c0))
                for r in range(r0, r1):
                    for c in range(c0, c1):
                        out[r][c] = min(255.0, max(0.0, round((0.65 * grid[r][c] + 0.35 * bm) / 18.0) * 18.0))
        return out
    raise ValueError(f"Unknown OCR stress condition: {condition!r}")


def score_predictions(refs: list[str], hyps: list[str], *, normalizer=normalize_transcript_nfc) -> dict[str, Any]:
    if len(refs) != len(hyps) or not refs:
        raise ValueError("refs and hyps must be non-empty and equal length")
    tce = tcl = twe = twl = exact = 0
    icers, iwers = [], []
    for rr, hr in zip(refs, hyps):
        r, h = normalizer(rr), normalizer(hr)
        rc, hc, rw, hw = list(r.replace(" ", "")), list(h.replace(" ", "")), r.split(), h.split()
        ced, wed, cl, wl = _edit_distance(rc, hc), _edit_distance(rw, hw), max(len(rc), 1), max(len(rw), 1)
        tce, tcl, twe, twl, exact = tce + ced, tcl + cl, twe + wed, twl + wl, exact + int(r == h)
        icers.append(100.0 * ced / float(cl))
        iwers.append(100.0 * wed / float(wl))
    return {"n": len(refs), "cer_pct": round(100.0 * tce / float(max(tcl, 1)), 2), "wer_pct": round(100.0 * twe / float(max(twl, 1)), 2), "exact_pct": round(100.0 * exact / float(len(refs)), 2), "item_cers_pct": icers, "item_wers_pct": iwers}


def _decode_audio_16k(aud_bytes: bytes, max_sec: float = 14.0):
    import numpy as np
    if (wav := _core_decode_16k(aud_bytes, max_seconds=max_sec)) is None:
        return None, 0.0
    dur = len(wav) / 16000.0
    if dur < 0.7 or (peak := float(np.abs(wav).max()) if wav.size else 0.0) < 1e-4:
        return None, 0.0
    return (0.95 * wav / peak).astype(np.float32), dur


def _load_subakko_heldout(work_dir: Path, n_samples: int) -> list[dict[str, Any]]:
    from huggingface_hub import HfApi
    from shobdo_voice.ingest import is_allowed_subak_row
    rfiles = sorted(f for f in HfApi().list_repo_files("SUST-CSE-Speech/SUBAK.KO", repo_type="dataset") if "test" in f.lower() and f.endswith(".parquet"))
    sfiles = [f for f in rfiles if f.startswith("data/") and "/test-" in f] or rfiles
    items: list[dict[str, Any]] = []
    for idx, row in enumerate(iter_hf_parquet_rows("SUST-CSE-Speech/SUBAK.KO", sfiles[:3], ["file_path", "transcription", "sentence", "text", "transcript", "audio"], batch_size=32)):
        if len(items) >= n_samples:
            break
        if not is_allowed_subak_row({"path": row.get("file_path", ""), "id": str(idx)}):
            continue
        txt = normalize_transcript_nfc(str(next((row[c] for c in ("transcription", "sentence", "text", "transcript") if row.get(c)), "")))
        aud = row.get("audio")
        if len(txt) >= 4 and isinstance(aud, dict) and aud.get("bytes"):
            pcm, dur = _decode_audio_16k(aud["bytes"], max_sec=14.0)
            if pcm is not None:
                items.append({"pcm": pcm, "dur": dur, "ref": txt})
    if not items:
        raise RuntimeError("Failed to load any held-out SUBAK.KO test utterances")
    return items


def _load_ocr_heldout_lines(work_dir: Path, n_lines: int, seed: int) -> tuple[list[tuple[Any, str]], str]:
    from huggingface_hub import HfApi, snapshot_download
    from PIL import Image
    try:
        from shobdo_read.synth import assert_raqm_available, fetch_ofl_bengali_fonts, render_bangla_line_pil
        assert_raqm_available()
        if (fonts := fetch_ofl_bengali_fonts(work_dir / "ofl_fonts")):
            td = Path(snapshot_download("aplycaebous/BanglaTLit", repo_type="dataset", local_dir=str(work_dir / "tlit")))
            vd = Path(snapshot_download("zmsali/bangla-dialect-normalization", repo_type="dataset", local_dir=str(work_dir / "vash")))
            texts: list[str] = []
            if (tc := td / "BanglaTLiT_test.csv").is_file():
                with tc.open(encoding="utf-8", errors="replace") as fh:
                    texts.extend(t for row in csv.DictReader(fh) if 6 <= len(t := normalize_ocr_nfc(row.get("text_bengali", ""))) <= 64)
            if (vj := vd / "test.jsonl").is_file():
                texts.extend(t for ln in vj.read_text(encoding="utf-8").splitlines() if ln.strip() and 6 <= len(t := normalize_ocr_nfc(json.loads(ln).get("standard_bangla", ""))) <= 64)
            texts = list(dict.fromkeys(texts))
            off, rng = (500 if len(texts) >= 500 + n_lines else 0), random.Random(int(seed))
            lines = [render_bangla_line_pil(texts[off + i], fonts[i % len(fonts)], rng, target_h=48, max_w=480, augment=False) for i in range(min(n_lines, max(0, len(texts) - off)))]
            if lines:
                return lines, "printed_ui_ofl_harfbuzz_heldout"
    except Exception as exc:
        print(f"[EXP-STRESS-001][OCR] HarfBuzz OFL loader skipped: {exc}", flush=True)
    sfiles = sorted(f for f in HfApi().list_repo_files("rifathridoy/bengali-ocr-synthetic", repo_type="dataset") if "test" in f.lower() and f.endswith(".parquet"))
    lines = []
    for row in iter_hf_parquet_rows("rifathridoy/bengali-ocr-synthetic", sfiles[:2], ["text", "label", "transcription", "sentence", "image", "img"], max_rows=n_lines):
        lbl = normalize_ocr_nfc(str(next((row[c] for c in ("text", "label", "transcription", "sentence") if row.get(c)), "")))
        im_o = row.get("image") or row.get("img")
        rb = im_o.get("bytes") if isinstance(im_o, dict) else (im_o if isinstance(im_o, (bytes, bytearray)) else None)
        if lbl and rb:
            lines.append((Image.open(io.BytesIO(rb)).convert("RGB"), lbl))
    if not lines:
        raise RuntimeError("Failed to load held-out Bangla OCR test lines")
    return lines, "bengali_ocr_synthetic_test"


def run_speech_snr_stress(
    models_dir: Path, work_dir: Path, *, n_utterances: int = 80, seed: int = DEFAULT_SEED, bootstrap_resamples: int = 1000, lm_weight: float = 0.20, word_bonus: float = 0.15, char_backoff_weight: float = 0.0
) -> dict[str, Any]:
    from shobdo.ear import EarONNX
    from shobdo.kn_lm import ModifiedKneserNeyLM, rescore_ctc_nbest_with_kn_lm
    from shobdo_ear.decode import ctc_confidence_metrics, ctc_greedy_decode
    from shobdo_ear.lm_rescore import ctc_prefix_beam_with_lm
    ear_p, kn3_p = models_dir / "shobdo-ear-fc22-int8.onnx", models_dir / "shobdo-ear-kn3-lm.json.gz"
    if not ear_p.is_file() or not kn3_p.is_file():
        raise FileNotFoundError(f"Missing Ear/KN3 artifacts in {models_dir}")
    items = _load_subakko_heldout(work_dir, n_samples=n_utterances)
    refs, tot_s = [it["ref"] for it in items], round(sum(float(it["dur"]) for it in items), 2)
    ear, kn3_lm = EarONNX(ear_p, threads=1, nbest_lm=False), ModifiedKneserNeyLM.load(kn3_p)
    pieces, blank_id = ear.pieces, ear.blank_id
    def _eval(ntype: str, snr_db: float | None, soff: int) -> dict[str, Any]:
        hg, hb, hk, confs, asnr, aerr, ems, bms, kms = [], [], [], [], [], [], 0.0, 0.0, 0.0
        for idx, it in enumerate(items):
            cp = it["pcm"]
            np_pcm = cp if snr_db is None else add_noise_at_exact_snr_db(cp, snr_db, noise_type=ntype, seed=int(seed) + soff + idx * 17)
            if snr_db is not None:
                es = measure_snr_db(cp, np_pcm)
                asnr.append(es)
                aerr.append(abs(es - float(snr_db)))
            lps, enc_ms, _ = _stream_ear_log_probs(ear, np_pcm)
            ems += enc_ms
            if not lps:
                hg.append(""); hb.append(""); hk.append(""); confs.append(0.0); continue
            confs.append(float(ctc_confidence_metrics(lps, blank_id=blank_id, temperature=1.0)["calibrated_confidence"]))
            hg.append(ctc_greedy_decode([max(range(len(r)), key=lambda i: r[i]) for r in lps], pieces, blank_id=blank_id))
            tb0 = time.perf_counter()
            nb = ctc_prefix_beam_with_lm(lps, pieces, blank_id=blank_id, beam_size=8, lm=None, lm_weight=0.0, word_bonus=0.0, return_nbest=True)
            bms += (time.perf_counter() - tb0) * 1000.0
            b8t = str(nb[0]["text"]) if nb else ""
            hb.append(b8t)
            tk0 = time.perf_counter()
            prs = [(str(h["text"]), float(h["acoustic_score"])) for h in nb]
            hk.append(str(rescore_ctc_nbest_with_kn_lm(prs, kn3_lm, lm_weight=lm_weight, word_bonus=word_bonus, char_backoff_weight=char_backoff_weight)[0]["text"]) if prs else b8t)
            kms += (time.perf_counter() - tk0) * 1000.0
        sg, sb, sk = (score_predictions(refs, h, normalizer=normalize_transcript_nfc) for h in (hg, hb, hk))
        n = max(len(items), 1)
        return {
            "status": "ok", "n": len(items), "snr_db": snr_db, "achieved_mean_snr_db": round(statistics.mean(asnr), 4) if asnr else None,
            "max_abs_snr_err_db": round(max(aerr), 6) if aerr else 0.0, "mean_calibrated_confidence": round(statistics.mean(confs), 4) if confs else 0.0,
            "enc_ms_per_utt": round(ems / n, 2), "beam8_ms_per_utt": round(bms / n, 2), "kn3_rescore_ms_per_utt": round(kms / n, 3),
            **{k: {m: sc[m] for m in ("cer_pct", "wer_pct", "exact_pct")} for k, sc in (("greedy", sg), ("beam8", sb), ("beam8_kn3_lm", sk))},
            "kn3_rescue_vs_beam8_cer_pp": round(sb["cer_pct"] - sk["cer_pct"], 4), "kn3_rescue_vs_beam8_wer_pp": round(sb["wer_pct"] - sk["wer_pct"], 4),
            "kn3_rescue_vs_greedy_cer_pp": round(sg["cer_pct"] - sk["cer_pct"], 4), "kn3_rescue_vs_greedy_wer_pp": round(sg["wer_pct"] - sk["wer_pct"], 4),
            "paired_bootstrap_kn3_minus_beam8_cer": paired_bootstrap_ci(sk["item_cers_pct"], sb["item_cers_pct"], n_resamples=bootstrap_resamples, seed=seed + soff + 1),
            "paired_bootstrap_kn3_minus_beam8_wer": paired_bootstrap_ci(sk["item_wers_pct"], sb["item_wers_pct"], n_resamples=bootstrap_resamples, seed=seed + soff + 2),
            "paired_bootstrap_kn3_minus_greedy_cer": paired_bootstrap_ci(sk["item_cers_pct"], sg["item_cers_pct"], n_resamples=bootstrap_resamples, seed=seed + soff + 3),
            "paired_bootstrap_kn3_minus_greedy_wer": paired_bootstrap_ci(sk["item_wers_pct"], sg["item_wers_pct"], n_resamples=bootstrap_resamples, seed=seed + soff + 4),
            "examples": [{"ref": refs[i], "greedy": hg[i], "beam8": hb[i], "beam8_kn3_lm": hk[i], "conf": round(confs[i], 4)} for i in range(min(3, len(refs)))],
        }
    clean_r = _eval("white", None, 0)
    nt_out: dict[str, Any] = {}
    for ni, nt in enumerate(NOISE_TYPES):
        lmap = {"clean": clean_r}
        for li, (lk, sd_b) in enumerate(SNR_LEVELS):
            if lk == "clean":
                continue
            r = _eval(nt, sd_b, (ni + 1) * 10000 + li * 1000)
            r["degradation_vs_clean_cer_pp"] = {k: round(r[k]["cer_pct"] - clean_r[k]["cer_pct"], 4) for k in ("greedy", "beam8", "beam8_kn3_lm")}
            lmap[lk] = r
        nrows = [lmap[k] for k, _ in SNR_LEVELS if k != "clean"]
        nt_out[nt] = {"noise_type": nt, "mean_noisy_kn3_rescue_vs_beam8_cer_pp": round(statistics.mean(r["kn3_rescue_vs_beam8_cer_pp"] for r in nrows), 4), "mean_noisy_kn3_rescue_vs_beam8_wer_pp": round(statistics.mean(r["kn3_rescue_vs_beam8_wer_pp"] for r in nrows), 4), "max_abs_snr_err_db": round(max(r["max_abs_snr_err_db"] for r in nrows), 6), "levels": lmap}
    return {"status": "ok", "split": "subakko_bd_test", "n": len(items), "total_audio_s": tot_s, "ear_model": ear_p.name, "ear_disk_mb": round(ear_p.stat().st_size / 1e6, 2), "kn3_lm_artifact": kn3_p.name, "kn3_lm_disk_mb": round(kn3_p.stat().st_size / 1e6, 2), "kn3_lm_params": {"lm_weight": lm_weight, "word_bonus": word_bonus, "char_backoff_weight": char_backoff_weight}, "snr_levels": [k for k, _ in SNR_LEVELS], "noise_types": nt_out}


def run_ocr_visual_stress(models_dir: Path, work_dir: Path, *, n_lines: int = 100, seed: int = DEFAULT_SEED, bootstrap_resamples: int = 1000) -> dict[str, Any]:
    import numpy as np
    import onnxruntime as ort
    from shobdo_read.postprocess import resize_and_normalize_line_rgb
    from shobdo_read.vocab import ctc_decode_with_conf
    if not (rec_p := models_dir / "shobdo-read-rec-int8.onnx").is_file():
        raise FileNotFoundError(f"Missing shipped Read Rec ONNX model: {rec_p}")
    lines, src_split = _load_ocr_heldout_lines(work_dir, n_lines=n_lines, seed=seed)
    refs, opts = [lbl for _, lbl in lines], ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(rec_p), opts, providers=["CPUExecutionProvider"])
    cond_out, clean_ic, clean_cer = {}, None, None
    for ci, cond in enumerate(OCR_STRESS_CONDITIONS):
        hyps, confs, lats = [], [], []
        for idx, (im, _) in enumerate(lines):
            st = apply_ocr_visual_stress_pil(im, cond, item_idx=idx)
            chw, oh, ow = resize_and_normalize_line_rgb([v for pix in st.getdata() for v in pix], st.width, st.height, target_h=48, max_w=480)
            t0 = time.perf_counter()
            lp = sess.run(None, {"line_img": np.asarray(chw, dtype=np.float32).reshape(1, 3, oh, ow)})[0][0]
            lats.append((time.perf_counter() - t0) * 1000.0)
            txt, conf = ctc_decode_with_conf(list(zip(np.argmax(lp, axis=-1).tolist(), np.exp(np.max(lp, axis=-1)).tolist())))
            hyps.append(txt); confs.append(float(conf))
        sc = score_predictions(refs, hyps, normalizer=normalize_ocr_nfc)
        if cond == "clean":
            clean_ic, clean_cer, pci, dpp, rvc = list(sc["item_cers_pct"]), float(sc["cer_pct"]), None, 0.0, 1.0
        else:
            assert clean_ic is not None and clean_cer is not None
            pci = paired_bootstrap_ci(sc["item_cers_pct"], clean_ic, n_resamples=bootstrap_resamples, seed=seed + 500 + ci)
            dpp, rvc = round(float(sc["cer_pct"]) - clean_cer, 4), round(float(sc["cer_pct"]) / max(clean_cer, 1e-6), 4)
        cond_out[cond] = {"status": "ok", "condition": cond, "n": len(lines), "cer_pct": sc["cer_pct"], "wer_pct": sc["wer_pct"], "exact_pct": sc["exact_pct"], "mean_confidence": round(statistics.mean(confs), 4) if confs else 0.0, "ms_per_line_1t": round(statistics.mean(lats), 3) if lats else 0.0, "p50_ms_1t": round(_percentile(lats, 50.0), 3), "delta_cer_vs_clean_pp": dpp, "cer_ratio_vs_clean": rvc, "paired_bootstrap_stressed_minus_clean_cer": pci, "examples": [{"ref": refs[i], "hyp": hyps[i], "conf": round(confs[i], 4)} for i in range(min(3, len(refs)))]}
    return {"status": "ok", "source_split": src_split, "n": len(lines), "read_rec_model": rec_p.name, "read_rec_disk_mb": round(rec_p.stat().st_size / 1e6, 2), "conditions_evaluated": list(OCR_STRESS_CONDITIONS), "conditions": cond_out}


def _summarize_thread_roofline(lats_by_t: dict[int, list[float]], rss_by_t: dict[int, tuple[float, float]], extra_by_t: dict[int, dict[str, Any]] | None = None) -> dict[str, Any]:
    ots = sorted(lats_by_t)
    bm = statistics.mean(lats_by_t[ots[0]]) if ots and lats_by_t[ots[0]] else 1.0
    pt, best_t, best_p50, pmax = {}, ots[0], float("inf"), 0.0
    for t in ots:
        xs, cr, pr = lats_by_t[t], *rss_by_t[t]
        mm, p50, p95, p99 = statistics.mean(xs), _percentile(xs, 50.0), _percentile(xs, 95.0), _percentile(xs, 99.0)
        sp, pmax = bm / max(mm, 1e-6), max(pmax, pr)
        if p50 < best_p50:
            best_p50, best_t = p50, t
        row: dict[str, Any] = {"threads": t, "n_samples": len(xs), "p50_ms": round(p50, 3), "p95_ms": round(p95, 3), "p99_ms": round(p99, 3), "mean_ms": round(mm, 3), "std_ms": round(statistics.stdev(xs) if len(xs) > 1 else 0.0, 3), "throughput_qps": round(1000.0 / max(mm, 1e-6), 3), "speedup_vs_1t": round(sp, 4), "parallel_efficiency_pct": round((sp / float(t)) * 100.0, 2), "rss_mb": cr, "peak_rss_mb": pr}
        if extra_by_t and t in extra_by_t:
            row.update(extra_by_t[t])
        pt[str(t)] = row
    return {"recommended_threads": best_t, "recommended_p50_ms": round(best_p50, 3), "peak_rss_mb": round(pmax, 2), "per_thread": pt}


def _prepare_sense_act_shards(models_dir: Path, work_dir: Path) -> dict[int, Path]:
    from shobdo import discover_sense_act_encoders
    found = discover_sense_act_encoders(models_dir)
    if (2 in found and 3 in found) or not (enc_p := models_dir / "shobdo-sense-encoder-int8.onnx").is_file():
        return found
    try:
        from scripts.colab_exp_causal_interp import build_early_exit_encoder_onnx, discover_sense_encoder_loops
        disc, sdir = discover_sense_encoder_loops(enc_p), work_dir / "sense_act_shards"
        sdir.mkdir(parents=True, exist_ok=True)
        for lp in (2, 3):
            if lp not in found:
                dst = sdir / f"shobdo-sense-encoder-loop{lp}-int8.onnx"
                if not dst.is_file():
                    build_early_exit_encoder_onnx(enc_p, dst, disc, exit_loop=lp)
                if dst.is_file():
                    found[lp] = dst
    except Exception as exc:
        print(f"[EXP-STRESS-001][Roofline] Sense ACT dynamic slicing skipped: {exc}", flush=True)
    return found


def run_4modality_roofline(models_dir: Path, work_dir: Path, *, threads: list[int], repeats: int = 15, warmup: int = 2, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    import numpy as np
    from shobdo import EarONNX, ReadONNX, SenseONNX, VoiceONNX
    engines: dict[str, Any] = {}
    for eid, fn in (("voice_v2_lite", "shobdo-voice-v2-lite-int8.onnx"), ("voice_v2_pro", "shobdo-voice-v2-pro-int8.onnx")):
        if not (vp := models_dir / fn).is_file():
            engines[eid] = {"status": "missing_model", "file": fn}
            continue
        lt, rt, et = {}, {}, {}
        for t in threads:
            eng = VoiceONNX(vp, threads=t)
            for w in range(warmup):
                eng.speak(VOICE_ROOFLINE_PROBES[w % len(VOICE_ROOFLINE_PROBES)], voice="in_female")
            lats, aus, ws = [], 0.0, 0.0
            for r in range(repeats):
                t0 = time.perf_counter()
                pcm, sr = eng.speak(VOICE_ROOFLINE_PROBES[r % len(VOICE_ROOFLINE_PROBES)], voice="in_female")
                dt = time.perf_counter() - t0
                lats.append(dt * 1000.0); ws += dt; aus += len(pcm) / float(sr)
            lt[t], rt[t], et[t] = lats, get_process_rss_mb(), {"rtf": round(ws / max(aus, 1e-9), 4), "realtime_factor_x": round(aus / max(ws, 1e-9), 2)}
        engines[eid] = {"status": "ok", "modality": "voice", "file": fn, "disk_mb": round(vp.stat().st_size / 1e6, 2), **_summarize_thread_roofline(lt, rt, et)}
    se, sd = models_dir / "shobdo-sense-encoder-int8.onnx", models_dir / "shobdo-sense-decoder-int8.onnx"
    if se.is_file() and sd.is_file():
        shards = _prepare_sense_act_shards(models_dir, work_dir)
        for eid, elp, uact, sp in (("sense_v2_loop4", 4, False, None), ("sense_v2_act_loop3", 3, True, shards.get(3)), ("sense_v2_act_loop2", 2, True, shards.get(2))):
            if uact and sp is None:
                engines[eid] = {"status": "act_shard_unavailable", "modality": "sense", "exit_loop": elp}
                continue
            lt, rt, et = {}, {}, {}
            for t in threads:
                eng = SenseONNX(models_dir, threads=t, act_early_exit=uact, loop2_encoder_path=shards.get(2), loop3_encoder_path=shards.get(3))
                for w in range(warmup):
                    m, txt = SENSE_ROOFLINE_PROBES[w % len(SENSE_ROOFLINE_PROBES)]
                    eng.run(txt, mode=m, max_new_tokens=32, act_early_exit=uact, exit_loop=elp)
                lats, el, dl = [], [], []
                for r in range(repeats):
                    m, txt = SENSE_ROOFLINE_PROBES[r % len(SENSE_ROOFLINE_PROBES)]
                    t0 = time.perf_counter()
                    det = eng.run_with_details(txt, mode=m, max_new_tokens=32, act_early_exit=uact, exit_loop=elp)
                    lats.append((time.perf_counter() - t0) * 1000.0); el.append(float(det.get("encode_ms", 0.0))); dl.append(float(det.get("decode_ms", 0.0)))
                lt[t], rt[t], et[t] = lats, get_process_rss_mb(), {"mean_encode_ms": round(statistics.mean(el), 3), "mean_decode_ms": round(statistics.mean(dl), 3)}
            engines[eid] = {"status": "ok", "modality": "sense", "exit_loop": elp, "relative_encoder_flops": round(elp / 4.0, 2), "file": f"{(sp or se).name}+{sd.name}", "disk_mb": round(((sp or se).stat().st_size + sd.stat().st_size) / 1e6, 2), **_summarize_thread_roofline(lt, rt, et)}
    else:
        engines["sense_v2_loop4"] = {"status": "missing_model", "modality": "sense"}
    if (ep := models_dir / "shobdo-ear-fc22-int8.onnx").is_file():
        rnp, lt, rt, et = np.random.default_rng(seed), {}, {}, {}
        for t in threads:
            eng = EarONNX(ep, threads=t)
            cmel, caches = (rnp.standard_normal((1, int(eng.meta.get("chunk_mel_frames", 32)), 80)) * 0.5).astype(np.float32), eng.reset_caches()
            oidx = {nm: i for i, nm in enumerate(getattr(eng, "_output_names", ()))}
            for _ in range(warmup):
                o = eng.session.run(None, {"mel": cmel, **caches})
                caches = {k: o[oidx.get(f"next_{k}", i + 1)] for i, k in enumerate(eng._cache_names)}
            lats = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                o = eng.session.run(None, {"mel": cmel, **caches})
                lats.append((time.perf_counter() - t0) * 1000.0)
                caches = {k: o[oidx.get(f"next_{k}", i + 1)] for i, k in enumerate(eng._cache_names)}
            mm = statistics.mean(lats)
            lt[t], rt[t], et[t] = lats, get_process_rss_mb(), {"streaming_rtf": round(mm / 320.0, 5), "realtime_factor_x": round(320.0 / max(mm, 1e-6), 2)}
        engines["ear_v14_chunk_320ms"] = {"status": "ok", "modality": "ear", "file": ep.name, "disk_mb": round(ep.stat().st_size / 1e6, 2), **_summarize_thread_roofline(lt, rt, et)}
    else:
        engines["ear_v14_chunk_320ms"] = {"status": "missing_model", "modality": "ear"}
    dp, rp = models_dir / "shobdo-read-det-int8.onnx", models_dir / "shobdo-read-rec-int8.onnx"
    if dp.is_file() and rp.is_file():
        din, rin = np.zeros((1, 3, 512, 512), dtype=np.float32), np.zeros((1, 3, 48, 320), dtype=np.float32)
        din[:, :, 120:160, 40:460], rin[:, :, 12:36, 16:304] = 0.85, 0.75
        lt, rt, et = {}, {}, {}
        for t in threads:
            eng = ReadONNX(models_dir, threads=t)
            for _ in range(warmup):
                eng.det.run(None, {"image": din}); eng.rec.run(None, {"line_img": rin})
            lats, dl, rl = [], [], []
            for _ in range(repeats):
                t0 = time.perf_counter(); eng.det.run(None, {"image": din}); ddt = (time.perf_counter() - t0) * 1000.0
                t1 = time.perf_counter()
                for _ in range(10):
                    eng.rec.run(None, {"line_img": rin})
                drt = (time.perf_counter() - t1) * 1000.0
                dl.append(ddt); rl.append(drt); lats.append(ddt + drt)
            lt[t], rt[t], et[t] = lats, get_process_rss_mb(), {"mean_det_512_ms": round(statistics.mean(dl), 3), "mean_rec_10lines_ms": round(statistics.mean(rl), 3)}
        engines["read_v22_det_rec"] = {"status": "ok", "modality": "read", "file": f"{dp.name}+{rp.name}", "disk_mb": round((dp.stat().st_size + rp.stat().st_size) / 1e6, 2), **_summarize_thread_roofline(lt, rt, et)}
    else:
        engines["read_v22_det_rec"] = {"status": "missing_model", "modality": "read"}
    act_sp: dict[str, Any] = {}
    if (l4 := engines.get("sense_v2_loop4") or {}).get("status") == "ok":
        for lk, tag in (("sense_v2_act_loop3", "loop3_vs_loop4"), ("sense_v2_act_loop2", "loop2_vs_loop4")):
            if (lx := engines.get(lk) or {}).get("status") == "ok":
                act_sp[tag] = {str(t): {"encoder_speedup_x": round(r4["mean_encode_ms"] / max(rx["mean_encode_ms"], 1e-6), 4), "total_speedup_x": round(r4["p50_ms"] / max(rx["p50_ms"], 1e-6), 4)} for t in threads if "mean_encode_ms" in (r4 := (l4.get("per_thread") or {}).get(str(t)) or {}) and "mean_encode_ms" in (rx := (lx.get("per_thread") or {}).get(str(t)) or {})}
    return {"status": "ok", "threads_requested": threads, "warmup": warmup, "repeats": repeats, "engines": engines, "act_speedups": act_sp}


def _dry_corrupt_text(text: str, rate: float, rng: random.Random) -> str:
    if rate <= 0.0 or not text:
        return text
    bn, out = "অআইউকখগঘচছজটডতদধনপফবভমযরলশসহািীুেো", []
    for ch in text:
        if ch == " " or rng.random() >= rate:
            out.append(ch)
        elif (op := rng.random()) < 0.55:
            out.append(rng.choice(bn))
        elif op >= 0.85:
            out.extend((ch, rng.choice(bn)))
    return "".join(out).strip() or text[:1]


def run_dry_run_validation(*, seed: int = DEFAULT_SEED, threads: list[int] | None = None) -> dict[str, Any]:
    t0, eff_t, rng, sr, n_wav, refs = time.perf_counter(), (threads or [1, 2, 4]), random.Random(int(seed)), 16000, 3200, list(DRY_RUN_BANGLA_REFS)
    clean_wavs = [[0.45 * math.sin(2.0 * math.pi * (180 + 35 * i) * k / sr) + 0.30 * math.sin(2.0 * math.pi * (540 + 60 * i) * k / sr) + 0.15 * math.sin(2.0 * math.pi * (1420 + 90 * i) * k / sr) for k in range(n_wav)] for i in range(len(refs))]
    np_ok, np_err = False, 0.0
    try:
        import numpy as np
        cnp = np.asarray(clean_wavs[0], dtype=np.float32)
        for nt in NOISE_TYPES:
            for _lk, sv in SNR_LEVELS:
                if sv is not None:
                    np_err = max(np_err, abs(measure_snr_db(cnp, add_noise_at_exact_snr_db(cnp, sv, noise_type=nt, seed=seed + 77)) - float(sv)))
        np_ok = True
    except ImportError:
        pass
    rtab, nt_out, omax = {"clean": 0.04, "20db": 0.07, "10db": 0.16, "5db": 0.30, "0db": 0.52}, {}, np_err
    for ni, nt in enumerate(NOISE_TYPES):
        lmap = {}
        for li, (lk, sd_b) in enumerate(SNR_LEVELS):
            ach, errs = [], []
            for wi, cw in enumerate(clean_wavs):
                nw = add_noise_at_exact_snr_db(cw, sd_b, noise_type=nt, seed=int(seed) + ni * 1000 + li * 100 + wi, sample_rate=sr)
                if sd_b is not None:
                    emp = measure_snr_db(cw, nw)
                    ach.append(emp); errs.append(abs(emp - float(sd_b)))
            me = max(errs) if errs else 0.0
            omax = max(omax, me)
            br = rtab[lk] + (0.015 if nt == "babble" and sd_b is not None else 0.0)
            sg, sb, sk = (score_predictions(refs, [_dry_corrupt_text(r, br * mult, rng) for r in refs], normalizer=normalize_transcript_nfc) for mult in (1.15, 1.0, 0.85))
            lmap[lk] = {
                "status": "dry_run_ok", "n": len(refs), "snr_db": sd_b, "achieved_mean_snr_db": round(statistics.mean(ach), 4) if ach else None, "max_abs_snr_err_db": round(me, 6),
                **{k: {m: sc[m] for m in ("cer_pct", "wer_pct", "exact_pct")} for k, sc in (("greedy", sg), ("beam8", sb), ("beam8_kn3_lm", sk))},
                "kn3_rescue_vs_beam8_cer_pp": round(sb["cer_pct"] - sk["cer_pct"], 4), "kn3_rescue_vs_beam8_wer_pp": round(sb["wer_pct"] - sk["wer_pct"], 4),
                "paired_bootstrap_kn3_minus_beam8_cer": paired_bootstrap_ci(sk["item_cers_pct"], sb["item_cers_pct"], n_resamples=100, seed=seed + li),
                "paired_bootstrap_kn3_minus_beam8_wer": paired_bootstrap_ci(sk["item_wers_pct"], sb["item_wers_pct"], n_resamples=100, seed=seed + li + 10),
            }
        nt_out[nt] = {"noise_type": nt, "max_abs_snr_err_db": round(max(lmap[k]["max_abs_snr_err_db"] for k, _ in SNR_LEVELS), 6), "levels": lmap}
    pil_used, ocr_out, ocr_chk = False, {}, {}
    try:
        from PIL import Image, ImageDraw
        bimg = Image.new("RGB", (192, 48), color=(248, 248, 248))
        dr = ImageDraw.Draw(bimg)
        for x0 in range(12, 180, 14):
            dr.rectangle((x0, 14, x0 + 7, 34), fill=(18, 18, 18)); dr.line((x0 - 2, 13, x0 + 10, 13), fill=(12, 12, 12), width=2)
        bpx, pil_used = list(bimg.getdata()), True
    except ImportError:
        bimg, bpx = None, []
    pgrid = [[20.0 if (12 <= r <= 34 and ((c % 12) < 5 or r == 13)) else 245.0 for c in range(160)] for r in range(48)]
    orates, c_cer = {"clean": 0.02, "gaussian_blur_sigma1_2": 0.08, "rotation_pm5deg": 0.11, "low_contrast_0_45x": 0.07, "jpeg_q25": 0.09}, None
    for ci, cond in enumerate(OCR_STRESS_CONDITIONS):
        if pil_used and bimg is not None:
            pt = apply_ocr_visual_stress_pil(bimg, cond, item_idx=ci)
            ppx = list(pt.resize(bimg.size).getdata())
            mad = sum(abs(a[0] - b[0]) + abs(a[1] - b[1]) + abs(a[2] - b[2]) for a, b in zip(bpx, ppx)) / float(3 * len(bpx))
            pstd = statistics.pstdev([0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2] for p in ppx])
            ocr_chk[cond] = {"backend": "pil", "output_size": list(pt.size), "mean_abs_pixel_diff": round(mad, 4), "luma_std": round(pstd, 4)}
        else:
            pg = _pure_bitmap_perturb(pgrid, cond, item_idx=ci)
            fb, fp = [v for r in pgrid for v in r], [v for r in pg for v in r]
            ocr_chk[cond] = {"backend": "pure_python", "output_size": [len(pg[0]), len(pg)], "mean_abs_pixel_diff": round(sum(abs(a - b) for a, b in zip(fb, fp)) / float(len(fb)), 4), "luma_std": round(statistics.pstdev(fp), 4)}
        sc = score_predictions(refs, [_dry_corrupt_text(r, orates[cond], rng) for r in refs], normalizer=normalize_ocr_nfc)
        if cond == "clean":
            c_cer = float(sc["cer_pct"])
        ocr_out[cond] = {"status": "dry_run_ok", "condition": cond, "n": len(refs), "cer_pct": sc["cer_pct"], "wer_pct": sc["wer_pct"], "exact_pct": sc["exact_pct"], "mean_confidence": round(max(0.5, 0.96 - orates[cond]), 4), "delta_cer_vs_clean_pp": round(float(sc["cer_pct"]) - float(c_cer or 0.0), 4), "cer_ratio_vs_clean": round(float(sc["cer_pct"]) / max(float(c_cer or 1.0), 1e-6), 4), "perturbation_probe": ocr_chk[cond]}
    pok = bool(ocr_chk["clean"]["mean_abs_pixel_diff"] == 0.0 and all(ocr_chk[c]["mean_abs_pixel_diff"] > 0.5 for c in OCR_STRESS_CONDITIONS if c != "clean") and float(ocr_chk["low_contrast_0_45x"]["luma_std"]) < float(ocr_chk["clean"]["luma_std"]) * 0.65)
    cr, pr = get_process_rss_mb()
    reng = {eid: {"status": "dry_run_ok", "modality": mod, **_summarize_thread_roofline({t: [round(bm * (1.0 + 0.12 * (t - 1)) + 0.1 * r, 3) for r in range(5)] for t in eff_t}, {t: (cr, pr) for t in eff_t})} for eid, mod, bm in (("voice_v2_lite", "voice", 92.0), ("voice_v2_pro", "voice", 138.0), ("sense_v2_loop4", "sense", 108.0), ("sense_v2_act_loop3", "sense", 84.0), ("sense_v2_act_loop2", "sense", 62.0), ("ear_v14_chunk_320ms", "ear", 9.5), ("read_v22_det_rec", "read", 132.0))}
    act_sp = {tag: {str(t): {"total_speedup_x": round(reng["sense_v2_loop4"]["per_thread"][str(t)]["p50_ms"] / reng[lk]["per_thread"][str(t)]["p50_ms"], 4)} for t in eff_t} for lk, tag in (("sense_v2_act_loop3", "loop3_vs_loop4"), ("sense_v2_act_loop2", "loop2_vs_loop4"))}
    gates = {"snr_mixing_within_0_25db": bool(omax <= SNR_TOLERANCE_DB), "ocr_perturbations_active_and_valid": pok, "roofline_4modality_schema_valid": len(reng) == 7, "strict_json_finite": True}
    payload = {
        "experiment_id": EXPERIMENT_ID, "schema_version": SCHEMA_VERSION, "dry_run": True, "data_provenance": "dry_run_smoke_validation", "seed": int(seed), "elapsed_s": round(time.perf_counter() - t0, 3),
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "cpu_count": os.cpu_count() or 1, "pil_available": pil_used, "numpy_snr_checked": np_ok},
        "provenance": verify_stress_provenance(REPO_ROOT),
        "speech_snr_stress": {"status": "dry_run_ok", "split": "dry_run_smoke_6utts", "n": len(refs), "snr_levels": [k for k, _ in SNR_LEVELS], "max_abs_snr_err_db": round(omax, 6), "noise_types": nt_out},
        "ocr_visual_stress": {"status": "dry_run_ok", "source_split": "dry_run_smoke_bitmap", "n": len(refs), "conditions_evaluated": list(OCR_STRESS_CONDITIONS), "conditions": ocr_out},
        "roofline_4modality": {"status": "dry_run_ok", "threads_requested": eff_t, "warmup": 0, "repeats": 5, "engines": reng, "act_speedups": act_sp},
        "gates": gates,
    }
    gates["strict_json_finite"] = _all_finite(payload)
    if not all(gates.values()):
        raise RuntimeError(f"EXP-STRESS-001 dry-run gate failed: {gates}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true")
    for fl, tp, df in (("--tasks", str, "all"), ("--models-dir", Path, REPO_ROOT / "web" / "models"), ("--work-dir", Path, None), ("--out-dir", Path, None), ("--speech-n", int, 80), ("--ocr-n", int, 100), ("--threads", str, "1,2,4"), ("--roofline-repeats", int, 15), ("--bootstrap-resamples", int, 1000), ("--seed", int, DEFAULT_SEED)):
        p.add_argument(fl, type=tp, default=df)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    threads, tasks = parse_csv_ints(args.threads), parse_tasks_arg(args.tasks)
    if args.dry_run:
        out_dir = args.out_dir if args.out_dir is not None else Path(tempfile.gettempdir()) / "shobdo_stress_dry_run"
        payload = run_dry_run_validation(seed=args.seed, threads=threads)
        write_strict_json(out_dir / DEFAULT_OUTPUT_FILENAME, payload)
        print(f"[EXP-STRESS-001] DRY-RUN OK in {payload['elapsed_s']:.3f}s -> {out_dir / DEFAULT_OUTPUT_FILENAME}", flush=True)
        return 0
    t0, prov, mdir = time.perf_counter(), verify_stress_provenance(REPO_ROOT), args.models_dir.expanduser().resolve()
    out_dir = args.out_dir if args.out_dir is not None else (REPO_ROOT / "results" / "telemetry")
    (work_dir := args.work_dir if args.work_dir is not None else Path(tempfile.gettempdir()) / "shobdo_exp_stress_work").mkdir(parents=True, exist_ok=True)
    sp_out = run_speech_snr_stress(mdir, work_dir, n_utterances=int(args.speech_n), seed=int(args.seed), bootstrap_resamples=int(args.bootstrap_resamples)) if "speech" in tasks else {"status": "skipped"}
    oc_out = run_ocr_visual_stress(mdir, work_dir, n_lines=int(args.ocr_n), seed=int(args.seed), bootstrap_resamples=int(args.bootstrap_resamples)) if "ocr" in tasks else {"status": "skipped"}
    rf_out = run_4modality_roofline(mdir, work_dir, threads=threads, repeats=int(args.roofline_repeats), seed=int(args.seed)) if "roofline" in tasks else {"status": "skipped"}
    m_snr = max((float(nt.get("max_abs_snr_err_db", 0.0)) for nt in (sp_out.get("noise_types") or {}).values()), default=0.0) if sp_out.get("status") == "ok" else 0.0
    payload = {
        "experiment_id": EXPERIMENT_ID, "schema_version": SCHEMA_VERSION, "dry_run": False, "data_provenance": "live_measured_multimodal_stress",
        "seed": int(args.seed), "tasks_requested": tasks, "models_dir": str(mdir), "elapsed_s": round(time.perf_counter() - t0, 2),
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "cpu_count": os.cpu_count() or 1}, "provenance": prov,
        "speech_snr_stress": sp_out, "ocr_visual_stress": oc_out, "roofline_4modality": rf_out,
        "gates": {"speech_ok": (sp_out.get("status") == "ok") if "speech" in tasks else True, "snr_within_0_25db": bool(m_snr <= SNR_TOLERANCE_DB), "ocr_ok": (oc_out.get("status") == "ok") if "ocr" in tasks else True, "roofline_ok": (rf_out.get("status") == "ok") if "roofline" in tasks else True, "strict_json_finite": True},
    }
    payload["gates"]["strict_json_finite"] = _all_finite(payload)
    write_strict_json(out_dir / DEFAULT_OUTPUT_FILENAME, sanitize_json_value(payload))
    print(f"[EXP-STRESS-001] LIVE COMPLETE in {payload['elapsed_s']:.2f}s -> {out_dir / DEFAULT_OUTPUT_FILENAME}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
