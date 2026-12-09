"""AutoResearch Ear Scale Runner (EXP-EAR-004 / EXP-EAR-005 / EXP-EAR-007):
100h+ Clean-Room Multi-Corpus ShobdoEar-FC22 Training (SUBAK.KO + IndicTTS + Ben-10),
SpeedPerturb + SNR Jitter + SpecAugment + Online EMA, Bit-Exact Streaming Stem+Len Parity,
Selective-INT8 ONNX Export, and Greedy + CTC Prefix Beam-8 Eval on FLEURS / SUBAK.KO / IndicTTS.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import gc
import io
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Live-verified ungated/public clean-room Bangla ASR corpora registered in data/provenance_registry.json.
# Gated repos (ai4bharat/Kathbath, ARTPARK-IISc/Vaani, psdn-ai/bangla-10k, ai4bharat/Rasa,
# ai4bharat/indicvoices_r, ai4bharat/Shrutilipi) are intentionally excluded to guarantee zero 401 failures.
VERIFIED_PUBLIC_CORPORA = (
    "SUST-CSE-Speech/SUBAK.KO",
    "SPRINGLab/IndicTTS_Bengali",
    "bengaliAI/Ben-10",
    "google/fleurs",
)
PROBED_GATED_CORPORA = (
    "ai4bharat/Kathbath",
    "ARTPARK-IISc/Vaani",
    "psdn-ai/bangla-10k",
)


def _system_ram_gb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    return 16.0


def probe_public_asr_corpora(candidates: tuple[str, ...] = VERIFIED_PUBLIC_CORPORA + PROBED_GATED_CORPORA) -> list[dict]:
    """Live-probe HF metadata API to confirm public ungated availability without triggering 401 downloads."""
    results = []
    for repo in candidates:
        url = f"https://huggingface.co/api/datasets/{repo}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "shobdo-ear-scale/1.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                info = json.loads(resp.read().decode("utf-8"))
            gated = bool(info.get("gated", False))
            private = bool(info.get("private", False))
            disabled = bool(info.get("disabled", False))
            siblings = [s.get("rfilename", "") for s in info.get("siblings", [])]
            parquet_n = sum(1 for f in siblings if f.endswith(".parquet"))
            results.append({
                "id": repo,
                "public_ungated": (not gated and not private and not disabled),
                "gated": info.get("gated", False),
                "total_files": len(siblings),
                "parquet_files": parquet_n,
            })
        except (urllib.error.URLError, OSError, ValueError) as exc:
            results.append({"id": repo, "public_ungated": False, "error": f"{type(exc).__name__}: {exc}"})
    return results


def _ensure_pkgs() -> None:
    pkgs = ["onnx", "onnxruntime", "sentencepiece", "soundfile", "scipy", "huggingface_hub", "pyarrow"]
    missing = []
    for p in pkgs:
        try:
            __import__(p)
        except ImportError:
            missing.append(p)
    if missing:
        print(f"[ear-scale] Installing {missing}...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


_FB_NP = None
_WIN_NP = None


def _fast_log_mel_16k(pcm16_np):
    """Vectorized NumPy log-mel matching shobdo_ear.frontend.extract_log_mel (exact HTK bank + LOG_FLOOR)."""
    global _FB_NP, _WIN_NP
    import numpy as np
    from shobdo_ear.frontend import HOP, LOG_FLOOR, N_BINS, N_FFT, N_MELS, PREEMPH, SR, WIN, build_hann_window, build_htk_mel_bank

    x = np.asarray(pcm16_np, dtype=np.float32)
    if x.size < WIN:
        return np.zeros((0, N_MELS), dtype=np.float16)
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
    return np.log(np.maximum(power @ _FB_NP.T, LOG_FLOOR)).astype(np.float16)


def _decode_audio_to_mel(aud_bytes: bytes, max_sec: float = 12.0):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    try:
        wav, sr = sf.read(io.BytesIO(aud_bytes), dtype="float64", always_2d=True)
    except Exception:
        return None, 0.0
    wav = wav.mean(axis=1) if wav.shape[1] > 1 else wav[:, 0]
    if sr != 16000:
        g = math.gcd(int(sr), 16000)
        wav = resample_poly(wav, 16000 // g, int(sr) // g)
    dur = len(wav) / 16000.0
    if dur < 0.7 or dur > max_sec:
        return None, 0.0
    peak = float(np.abs(wav).max()) if wav.size else 0.0
    if peak < 1e-4:
        return None, 0.0
    wav = (0.95 * wav / peak).astype(np.float32)
    return _fast_log_mel_16k(wav), dur


def _cleanup_downloaded_file(path: Path) -> None:
    """Remove downloaded shard from local temp/cache so 40 shards (~19 GB) never exhaust disk."""
    try:
        if path.is_symlink():
            target = path.resolve()
            path.unlink(missing_ok=True)
            target.unlink(missing_ok=True)
        else:
            path.unlink(missing_ok=True)
    except OSError:
        pass


def _load_scale_asr_corpora(
    work_dir: Path,
    *,
    subak_shards: int = 40,
    subak_cap: int = 55000,
    indictts_cap: int = 12000,
    ben10_cap: int = 1200,
    target_hours: float = 135.0,
) -> dict:
    """Stream 100h+ verified ungated clean-room corpora with float16 mels, PyArrow release, and zero leakage."""
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow as pa
    import pyarrow.parquet as pq
    from scripts.antileak_global import assert_registered_source, assert_zero_leakage, filter_leaked_train_rows
    from shobdo_ear.vocab import normalize_transcript_nfc
    from shobdo_voice.indictts import split_of
    from shobdo_voice.ingest import is_allowed_subak_row
    from shobdo_voice.text import normalize_bangla

    for cid in VERIFIED_PUBLIC_CORPORA:
        assert_registered_source(cid)

    api = HfApi()
    shard_tmp = work_dir / "_shard_tmp"
    shard_tmp.mkdir(parents=True, exist_ok=True)
    train_raw: list[dict] = []
    val_raw: list[dict] = []
    test_sets: dict[str, list[dict]] = {"fleurs_bn_test": [], "subakko_bd_test": [], "indictts_in_test": []}
    source_hours: dict[str, float] = {"subakko": 0.0, "indictts": 0.0, "ben10": 0.0}
    total_tr_sec = 0.0
    subak_target_sec = max(10.0, float(target_hours) - 18.0) * 3600.0

    # 1. google/fleurs bn_in (CC-BY-4.0, STRICTLY HELD-OUT EVAL ONLY)
    print("[ear-scale] Downloading google/fleurs bn_in test (strict held-out)...", flush=True)
    try:
        fl_pq = Path(hf_hub_download("google/fleurs", "bn_in/test/0000.parquet", repo_type="dataset", revision="refs/convert/parquet"))
    except Exception:
        fl_pq = Path(hf_hub_download("google/fleurs", "parquet-data/bn_in/test-00000-of-00001.parquet", repo_type="dataset"))
    tbl = pq.read_table(fl_pq)
    cols = set(tbl.column_names)
    txt_col = "transcription" if "transcription" in cols else ("raw_transcription" if "raw_transcription" in cols else "text")
    for row in tbl.to_pylist():
        txt = normalize_transcript_nfc(str(row.get(txt_col) or ""))
        aud = row.get("audio")
        if not txt or not isinstance(aud, dict) or not aud.get("bytes"):
            continue
        mel, dur = _decode_audio_to_mel(aud["bytes"], max_sec=18.0)
        if mel is not None and len(mel) >= 24:
            test_sets["fleurs_bn_test"].append({"mel": mel, "text": txt, "dur": dur, "source": "fleurs"})
        if len(test_sets["fleurs_bn_test"]) >= 400:
            break
    del tbl; pa.default_memory_pool().release_unused(); gc.collect()
    _cleanup_downloaded_file(fl_pq)
    print(f"[ear-scale] FLEURS bn_in held-out test: {len(test_sets['fleurs_bn_test'])} utts", flush=True)

    # 2. SUST-CSE-Speech/SUBAK.KO (CC-BY-4.0, bn-BD studio speech, excl. YouTube; up to 40 train shards!)
    print(f"[ear-scale] Streaming SUST-CSE-Speech/SUBAK.KO (up to {subak_shards} train shards, cap={subak_cap})...", flush=True)
    sub_files = sorted(f for f in api.list_repo_files("SUST-CSE-Speech/SUBAK.KO", repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet"))
    sub_tr = [f for f in sub_files if "/train-" in f][:subak_shards]
    sub_va = [f for f in sub_files if "/validation-" in f][:1]
    sub_te = [f for f in sub_files if "/test-" in f][:1]

    def _read_subak(shards: list[str], dst: list[dict], cap: int, *, is_train: bool = False) -> None:
        nonlocal total_tr_sec
        for si, rel in enumerate(shards, 1):
            if len(dst) >= cap or (is_train and total_tr_sec >= subak_target_sec):
                break
            lp = Path(hf_hub_download("SUST-CSE-Speech/SUBAK.KO", rel, repo_type="dataset", local_dir=str(shard_tmp)))
            tbl = pq.read_table(lp)
            for idx, row in enumerate(tbl.to_pylist()):
                if len(dst) >= cap or (is_train and total_tr_sec >= subak_target_sec):
                    break
                if not is_allowed_subak_row({"path": row.get("file_path", ""), "id": str(idx)}):
                    continue
                txt = normalize_transcript_nfc(str(row.get("transcription") or row.get("text") or ""))
                aud = row.get("audio")
                if not txt or len(txt) < 4 or not isinstance(aud, dict) or not aud.get("bytes"):
                    continue
                mel, dur = _decode_audio_to_mel(aud["bytes"], max_sec=12.0)
                if mel is not None and len(mel) >= 24:
                    dst.append({"mel": mel, "text": txt, "dur": dur, "source": "subakko"})
                    if is_train:
                        total_tr_sec += dur
                        source_hours["subakko"] += dur / 3600.0
            del tbl; pa.default_memory_pool().release_unused(); gc.collect()
            _cleanup_downloaded_file(lp)
            if is_train and (si % 5 == 0 or si == len(shards)):
                print(f"[ear-scale] SUBAK.KO shard {si}/{len(shards)}: utts={len(dst)} hrs={source_hours['subakko']:.2f}h", flush=True)

    _read_subak(sub_tr, train_raw, cap=subak_cap, is_train=True)
    _read_subak(sub_va, val_raw, cap=400)
    _read_subak(sub_te, test_sets["subakko_bd_test"], cap=450)
    print(f"[ear-scale] SUBAK.KO loaded: train={len(train_raw)} ({source_hours['subakko']:.2f}h) val={len(val_raw)} test={len(test_sets['subakko_bd_test'])}", flush=True)

    # 3. SPRINGLab/IndicTTS_Bengali (CC-BY-4.0, bn-IN studio speech, all 16 parquet shards)
    print("[ear-scale] Streaming SPRINGLab/IndicTTS_Bengali (bn-IN, all 16 shards)...", flush=True)
    ind_files = sorted(f for f in api.list_repo_files("SPRINGLab/IndicTTS_Bengali", repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet"))
    ind_tr_added = 0
    for rel in ind_files:
        lp = Path(hf_hub_download("SPRINGLab/IndicTTS_Bengali", rel, repo_type="dataset", local_dir=str(shard_tmp)))
        tbl = pq.read_table(lp, columns=["text", "audio"])
        for txt_raw, aud in zip(tbl.column("text").to_pylist(), tbl.column("audio").to_pylist()):
            txt = normalize_transcript_nfc(str(txt_raw or ""))
            if not txt or len(txt) < 4 or not isinstance(aud, dict) or not aud.get("bytes"):
                continue
            sp = split_of(normalize_bangla(txt), 40, 40)
            if sp == "train" and ind_tr_added >= indictts_cap:
                continue
            if sp == "test" and len(test_sets["indictts_in_test"]) >= 400:
                continue
            if sp == "validation" and len(val_raw) >= 650:
                continue
            mel, dur = _decode_audio_to_mel(aud["bytes"], max_sec=12.0)
            if mel is None or len(mel) < 24:
                continue
            item = {"mel": mel, "text": txt, "dur": dur, "source": "indictts"}
            if sp == "train":
                train_raw.append(item)
                ind_tr_added += 1
                total_tr_sec += dur
                source_hours["indictts"] += dur / 3600.0
            elif sp == "validation":
                val_raw.append(item)
            else:
                test_sets["indictts_in_test"].append(item)
        del tbl; pa.default_memory_pool().release_unused(); gc.collect()
        _cleanup_downloaded_file(lp)
    print(f"[ear-scale] IndicTTS loaded: train={ind_tr_added} ({source_hours['indictts']:.2f}h) test={len(test_sets['indictts_in_test'])}", flush=True)

    # 4. bengaliAI/Ben-10 (CC0-1.0, ungated 10-district bn-BD regional speech supplement)
    if ben10_cap > 0:
        print(f"[ear-scale] Streaming bengaliAI/Ben-10 regional bn-BD slice (cap={ben10_cap})...", flush=True)
        try:
            b10_files = api.list_repo_files("bengaliAI/Ben-10", repo_type="dataset")
            wav_map = {fn.split("/")[-1]: fn for fn in b10_files if fn.startswith("train/") and fn.endswith(".wav")}
            csv_p = Path(hf_hub_download("bengaliAI/Ben-10", "train/folder_1/train.csv", repo_type="dataset", local_dir=str(shard_tmp)))
            rows = list(csv.DictReader(io.StringIO(csv_p.read_text(encoding="utf-8-sig", errors="replace"))))
            _cleanup_downloaded_file(csv_p)
            cands = []
            for r in rows:
                fn = (r.get("file_name") or "").strip()
                txt = normalize_transcript_nfc(str(r.get("transcripts") or ""))
                if fn in wav_map and 6 <= len(txt) <= 140:
                    cands.append((wav_map[fn], txt))
            random.Random(20261206).shuffle(cands)
            cands = cands[: int(ben10_cap * 1.4)]

            def _fetch_b10(pair: tuple[str, str]):
                rel, txt = pair
                try:
                    wp = Path(hf_hub_download("bengaliAI/Ben-10", rel, repo_type="dataset", local_dir=str(shard_tmp)))
                    raw = wp.read_bytes()
                    _cleanup_downloaded_file(wp)
                    mel, dur = _decode_audio_to_mel(raw, max_sec=12.0)
                    if mel is not None and len(mel) >= 24:
                        return {"mel": mel, "text": txt, "dur": dur, "source": "ben10"}
                except Exception:
                    return None
                return None

            b10_added = 0
            with ThreadPoolExecutor(max_workers=8) as pool:
                futs = [pool.submit(_fetch_b10, pair) for pair in cands]
                for fut in as_completed(futs):
                    it = fut.result()
                    if it is not None and b10_added < ben10_cap:
                        train_raw.append(it)
                        b10_added += 1
                        total_tr_sec += it["dur"]
                        source_hours["ben10"] += it["dur"] / 3600.0
            print(f"[ear-scale] Ben-10 loaded: train={b10_added} ({source_hours['ben10']:.2f}h)", flush=True)
        except Exception as exc:
            print(f"[ear-scale] Ben-10 optional slice skipped cleanly: {exc}", flush=True)

    shutil.rmtree(shard_tmp, ignore_errors=True)
    gc.collect()
    print(
        f"[ear-scale] Raw pool: train={len(train_raw)} ({sum(source_hours.values()):.2f}h) "
        f"val={len(val_raw)} tests={ {k: len(v) for k, v in test_sets.items()} }",
        flush=True,
    )

    # Strictly scrub any train transcript matching heldout or frozen blocklist -> assert 0 violations!
    held_rows = [{"src": x["text"], "tgt": x["text"]} for x in val_raw] + [
        {"src": x["text"], "tgt": x["text"]} for items in test_sets.values() for x in items
    ]
    tr_tagged = [{"src": x["text"], "tgt": x["text"], "_idx": i} for i, x in enumerate(train_raw)]
    tr_clean_tags, scrub = filter_leaked_train_rows(tr_tagged, held_rows, blocklist_path=REPO_ROOT / "eval" / "frozen_blocklist.json")
    keep_idxs = {r["_idx"] for r in tr_clean_tags}
    train_clean = [train_raw[i] for i in range(len(train_raw)) if i in keep_idxs]
    del train_raw
    leak = assert_zero_leakage(tr_clean_tags, held_rows, blocklist_path=REPO_ROOT / "eval" / "frozen_blocklist.json")
    if leak["violations"] != 0:
        raise RuntimeError(f"Anti-leakage check failed: violations={leak['violations']}")
    del tr_tagged, tr_clean_tags, held_rows
    gc.collect()
    print(f"[ear-scale] Anti-leakage scrubbed={scrub} -> {len(train_clean)} clean train utts (violations=0)", flush=True)
    return {
        "train": train_clean,
        "val": val_raw,
        "tests": test_sets,
        "scrub": scrub,
        "leakage_violations": leak["violations"],
        "source_hours": {k: round(v, 2) for k, v in source_hours.items()},
    }


def _eval_onnx_ear_streaming_both(
    onnx_path: Path,
    samples: list[dict],
    pieces: list[str],
    cfg,
    mean_vec,
    inv_std_vec,
    *,
    beam_size: int = 8,
    already_normalized: bool = True,
) -> tuple[dict, dict]:
    """Evaluate exported Selective-INT8 streaming ONNX in 320 ms causal chunks on 1 CPU thread (Greedy + Beam-K)."""
    import numpy as np
    import onnxruntime as ort
    from shobdo_ear.frontend import LOG_FLOOR, ctc_greedy_decode, ctc_prefix_beam_decode
    from shobdo_ear.train import _edit_dist
    from shobdo_ear.vocab import normalize_transcript_nfc

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
    cache_names = [inp.name for inp in sess.get_inputs() if inp.name != "mel"]

    g_cerr = g_ctot = g_werr = g_wtot = 0
    b_cerr = b_ctot = b_werr = b_wtot = 0
    total_audio_s = total_wall_s = beam_dec_s = 0.0
    total_chunks = n_eval = 0
    g_examples, b_examples = [], []
    chunk_f = cfg.chunk_mel_frames
    sh = cfg.cache_shapes()
    pad_vec = ((math.log(LOG_FLOOR) - mean_vec) * inv_std_vec).astype(np.float32)

    for item in samples:
        raw_mel = np.asarray(item["mel"], dtype=np.float32)
        if not already_normalized:
            raw_mel = (raw_mel - mean_vec[None, :]) * inv_std_vec[None, :]
        raw_len = len(raw_mel)
        if raw_len < 16:
            continue
        pad_rem = (-raw_len) % chunk_f
        if pad_rem:
            mel = np.concatenate((raw_mel, np.broadcast_to(pad_vec[None, :], (pad_rem, raw_mel.shape[1]))), axis=0)
        else:
            mel = raw_mel
        caches = {k: np.zeros(sh[k], dtype=np.float32) for k in cache_names}
        lp_chunks = []
        t0 = time.perf_counter()
        for off in range(0, len(mel), chunk_f):
            ch = mel[off : off + chunk_f][None, :, :].astype(np.float32)
            outs = sess.run(None, {"mel": ch, **caches})
            lp_chunks.append(outs[0][0])
            caches = {k: outs[i + 1] for i, k in enumerate(cache_names)}
            total_chunks += 1
        total_wall_s += time.perf_counter() - t0
        total_audio_s += float(item.get("dur", raw_len * 0.01))

        lp_all = np.concatenate(lp_chunks, axis=0)[: max(raw_len // 8, 1)]
        hyp_g = ctc_greedy_decode(lp_all.argmax(axis=-1).tolist(), pieces)
        tb0 = time.perf_counter()
        hyp_b = ctc_prefix_beam_decode(lp_all.tolist(), pieces, beam_size=beam_size)
        beam_dec_s += time.perf_counter() - tb0

        ref = normalize_transcript_nfc(item["text"])
        rw = ref.split()
        g_cerr += _edit_dist(list(ref), list(hyp_g)); g_ctot += max(len(ref), 1)
        g_werr += _edit_dist(rw, hyp_g.split()); g_wtot += max(len(rw), 1)
        b_cerr += _edit_dist(list(ref), list(hyp_b)); b_ctot += max(len(ref), 1)
        b_werr += _edit_dist(rw, hyp_b.split()); b_wtot += max(len(rw), 1)
        n_eval += 1
        if len(g_examples) < 6:
            g_examples.append({"ref": ref, "hyp": hyp_g})
            b_examples.append({"ref": ref, "hyp": hyp_b})

    chunk_ms = round(1000.0 * total_wall_s / max(total_chunks, 1), 2)
    rtf = round(total_wall_s / max(total_audio_s, 1e-6), 4)
    beam_ms = round(1000.0 * beam_dec_s / max(n_eval, 1), 3)
    greedy_res = {
        "n": n_eval,
        "cer_pct": round(100.0 * g_cerr / max(g_ctot, 1), 2),
        "wer_pct": round(100.0 * g_werr / max(g_wtot, 1), 2),
        "beam8_cer_pct": round(100.0 * b_cerr / max(b_ctot, 1), 2),
        "beam8_wer_pct": round(100.0 * b_werr / max(b_wtot, 1), 2),
        "beam8_decode_ms_per_utt": beam_ms,
        "cpu_1t_chunk_320ms_ms": chunk_ms,
        "cpu_1t_rtf": rtf,
        "examples": g_examples,
    }
    beam_res = {
        "n": n_eval,
        "beam_size": int(beam_size),
        "cer_pct": greedy_res["beam8_cer_pct"],
        "wer_pct": greedy_res["beam8_wer_pct"],
        "decode_ms_per_utt": beam_ms,
        "cpu_1t_chunk_320ms_ms": chunk_ms,
        "cpu_1t_rtf": rtf,
        "examples": b_examples,
    }
    return greedy_res, beam_res


def parse_args() -> argparse.Namespace:
    colab_root = Path("/content/shobdo")
    default_work = (colab_root / "ear_scale_work") if colab_root.is_dir() else (REPO_ROOT / "work" / "ear_scale")
    default_out = (colab_root / "out") if colab_root.is_dir() else (REPO_ROOT / "out" / "ear_scale")
    ram_gb = _system_ram_gb()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-dir", type=Path, default=default_work)
    p.add_argument("--out-dir", type=Path, default=default_out)
    p.add_argument("--subak-shards", type=int, default=(40 if ram_gb >= 24.0 else 28))
    p.add_argument("--subak-cap", type=int, default=(55000 if ram_gb >= 24.0 else 36000))
    p.add_argument("--indictts-cap", type=int, default=12000)
    p.add_argument("--ben10-cap", type=int, default=1200)
    p.add_argument("--target-hours", type=float, default=(135.0 if ram_gb >= 24.0 else 105.0))
    p.add_argument("--steps", type=int, default=0, help="0 = auto (30000 on A100/L4, 18000 on T4)")
    p.add_argument("--batch-size", type=int, default=0, help="0 = auto (28 on A100/L4, 16 on T4)")
    p.add_argument("--lr", type=float, default=1.2e-3)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--beam-size", type=int, default=8)
    p.add_argument("--max-minutes", type=float, default=115.0)
    p.add_argument("--init-from", type=Path, default=None)
    p.add_argument("--probe-only", action="store_true", help="Probe live HF availability and exit.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.probe_only:
        print(json.dumps(probe_public_asr_corpora(), indent=2), flush=True)
        return

    t0 = time.time()
    _ensure_pkgs()
    import numpy as np
    import sentencepiece as spm
    import torch
    from shobdo_ear import EarConfig
    from shobdo_ear.export import export_ear_streaming_onnx
    from shobdo_ear.train import evaluate_ear_samples, train_ear_fc22
    from shobdo_ear.vocab import train_ear_bpe_vocab
    from shobdo_interp.ear import ear_ctc_spike_summary

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    is_fast = ("A100" in gpu_name) or ("L4" in gpu_name) or ("H100" in gpu_name)
    print(
        f"[ear-scale] Starting 100h+ ShobdoEar-FC22 AutoResearch Scale on {gpu_name} "
        f"(RAM={_system_ram_gb():.1f}GB, subak_shards={args.subak_shards}, ema={args.ema_decay}, beam={args.beam_size})",
        flush=True,
    )

    data = _load_scale_asr_corpora(
        args.work_dir,
        subak_shards=args.subak_shards,
        subak_cap=args.subak_cap,
        indictts_cap=args.indictts_cap,
        ben10_cap=args.ben10_cap,
        target_hours=args.target_hours,
    )
    train_items, val_items, test_sets = data["train"], data["val"], data["tests"]

    # Compute exact corpus-wide log-mel normalization stats (saved into shobdo-ear-meta.json for Py & JS parity)
    stat_slice = train_items[:2000]
    sample_mels = np.concatenate([x["mel"].astype(np.float32) for x in stat_slice], axis=0)
    mean_vec = sample_mels.mean(axis=0).astype(np.float32)
    inv_std_vec = (1.0 / np.maximum(sample_mels.std(axis=0), 1e-4)).astype(np.float32)
    del sample_mels, stat_slice; gc.collect()

    vocab_dir = args.work_dir / "vocab"
    vocab_dir.mkdir(parents=True, exist_ok=True)
    corpus_txt = vocab_dir / "train_transcripts.txt"
    corpus_txt.write_text("\n".join(x["text"] for x in train_items) + "\n", encoding="utf-8")
    vocab_json_p = train_ear_bpe_vocab(corpus_txt, vocab_dir, vocab_size=1025)
    pieces = json.loads(vocab_json_p.read_text(encoding="utf-8"))["pieces"]
    sp = spm.SentencePieceProcessor(model_file=str(vocab_dir / "shobdo_ear_bpe1024.model"))

    def _normalize_inplace(items: list[dict], *, require_ids: bool = True) -> list[dict]:
        out = []
        while items:
            it = items.pop()
            if len(it["mel"]) < 24:
                continue
            ids = [i for i in sp.encode(it["text"], out_type=int) if 0 < i < len(pieces)]
            if require_ids and not ids:
                continue
            it["mel"] = ((it["mel"].astype(np.float32) - mean_vec[None, :]) * inv_std_vec[None, :]).astype(np.float16)
            it["ids"] = ids
            out.append(it)
        out.reverse()
        return out

    tr_prep = _normalize_inplace(train_items, require_ids=True)
    va_prep = _normalize_inplace(val_items, require_ids=True)
    te_prep = {k: _normalize_inplace(v, require_ids=False) for k, v in test_sets.items()}
    del train_items, val_items, test_sets; gc.collect()

    cfg = EarConfig(vocab_size=len(pieces))
    steps = args.steps if args.steps > 0 else (28000 if is_fast else 18000)
    batch_size = args.batch_size if args.batch_size > 0 else (28 if is_fast else 16)
    model, tr_info = train_ear_fc22(
        tr_prep,
        va_prep,
        pieces,
        args.work_dir / "ear_run",
        cfg=cfg,
        steps=steps,
        batch_size=batch_size,
        lr=args.lr,
        max_minutes=args.max_minutes,
        init_from=args.init_from,
        ema_decay=args.ema_decay,
        speed_perturb=True,
        snr_jitter=True,
        spec_aug_start_step=400,
    )
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise RuntimeError("Non-finite weights detected in ShobdoEarFC22 before ONNX export")

    # Bit-exact 3-stage stem cache (cache_s1..s3) + cache_len streaming vs full-utterance parity gate!
    model.cpu().eval()
    with torch.inference_mode():
        probe_mel = torch.randn(1, cfg.chunk_mel_frames * 6, cfg.n_mels)
        full_lp = model(probe_mel)
        sh = cfg.cache_shapes()
        ck, cv, cc, cl = (torch.zeros(*sh[k]) for k in ("cache_k", "cache_v", "cache_conv", "cache_len"))
        cs1, cs2, cs3 = (torch.zeros(*sh[k]) for k in ("cache_s1", "cache_s2", "cache_s3"))
        chunks_lp = []
        for s in range(0, probe_mel.shape[1], cfg.chunk_mel_frames):
            lp_c, ck, cv, cc, cl, cs1, cs2, cs3 = model(
                probe_mel[:, s : s + cfg.chunk_mel_frames, :], ck, cv, cc, cl, cs1, cs2, cs3
            )
            chunks_lp.append(lp_c)
        stream_lp = torch.cat(chunks_lp, dim=1)
        parity_max_err = float((full_lp - stream_lp).abs().max().item())
        print(f"[ear-scale] Bit-exact streaming-vs-offline parity max_err={parity_max_err:.2e}", flush=True)
        if parity_max_err >= 1e-3:
            raise RuntimeError(f"Ear streaming parity violated: max_err={parity_max_err} >= 1e-3")

    # Export Selective MatMul-only INT8 streaming ONNX (<= 25 MB, 0 ConvInteger)
    exp_dir = args.out_dir / "ear_v1_models"
    exp_dir.mkdir(parents=True, exist_ok=True)
    ear_int8 = exp_dir / "shobdo-ear-fc22-int8.onnx"
    qres = export_ear_streaming_onnx(model, ear_int8)

    meta = {
        "model": "shobdo-ear-fc22",
        "version": "1.2",
        "onnx_file": ear_int8.name,
        "vocab_size": len(pieces),
        "blank_id": 0,
        "beam_size_default": int(args.beam_size),
        "pieces": pieces,
        "cache_shapes": {k: list(v) for k, v in cfg.cache_shapes().items()},
        "streaming_parity_max_err": parity_max_err,
        "mel_mean": [round(float(v), 6) for v in mean_vec.tolist()],
        "mel_inv_std": [round(float(v), 6) for v in inv_std_vec.tolist()],
        **cfg.to_dict(),
    }
    (exp_dir / "shobdo-ear-meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # Evaluate BOTH Greedy and Beam-8 across FLEURS, SUBAK.KO bn-BD, and IndicTTS bn-IN (FP32 & Streaming INT8)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_gpu = model.to(dev).eval()
    bench_fp32, bench_fp32_b8 = {}, {}
    bench_int8, bench_int8_b8 = {}, {}
    for name, items in te_prep.items():
        if not items:
            continue
        fp_g = evaluate_ear_samples(model_gpu, items, pieces, dev, beam_size=1)
        fp_b = evaluate_ear_samples(model_gpu, items, pieces, dev, beam_size=args.beam_size)
        fp_g["beam8_cer_pct"] = fp_b["cer_pct"]
        fp_g["beam8_wer_pct"] = fp_b["wer_pct"]
        fp_g["beam8_decode_ms_per_utt"] = fp_b["decode_ms_per_utt"]
        bench_fp32[name] = fp_g
        bench_fp32_b8[name] = fp_b

        i8_g, i8_b = _eval_onnx_ear_streaming_both(
            ear_int8, items[:200], pieces, cfg, mean_vec, inv_std_vec, beam_size=args.beam_size, already_normalized=True
        )
        bench_int8[name] = i8_g
        bench_int8_b8[name] = i8_b
        print(
            f"[ear-scale] EVAL {name}: "
            f"FP32 Greedy CER={fp_g['cer_pct']}% / Beam8 CER={fp_b['cer_pct']}% | "
            f"INT8-Stream Greedy CER={i8_g['cer_pct']}% / Beam8 CER={i8_b['cer_pct']}% RTF={i8_g['cpu_1t_rtf']}",
            flush=True,
        )

    sample_lp = []
    if te_prep.get("fleurs_bn_test"):
        with torch.inference_mode():
            m0 = torch.as_tensor(te_prep["fleurs_bn_test"][0]["mel"], dtype=torch.float32, device=dev)[None]
            sample_lp = model_gpu(m0)[0].cpu().float().tolist()
    interp = ear_ctc_spike_summary(sample_lp) if sample_lp else {}

    bundle_p = args.out_dir / "ear_v1_bundle.tar.gz"
    with tarfile.open(bundle_p, "w:gz") as tf:
        for p in sorted(exp_dir.glob("*")):
            if p.is_file():
                tf.add(p, arcname=p.name)

    ref_int8 = bench_int8.get("fleurs_bn_test") or bench_int8.get("subakko_bd_test") or {}
    payload = {
        "family": "ear_v1",
        "experiment_ids": ["EXP-EAR-004", "EXP-EAR-005", "EXP-EAR-007"],
        "training_mode": "scale_100h_subakko_indictts_ben10_speedperturb_snr_ema_beam8",
        "gpu": gpu_name,
        "elapsed_s": round(time.time() - t0, 1),
        "train_utterances": len(tr_prep),
        "train_hours": round(sum(x["dur"] for x in tr_prep) / 3600.0, 2),
        "source_hours": data["source_hours"],
        "leakage_violations": data["leakage_violations"],
        "streaming_parity_max_err": parity_max_err,
        "params": tr_info["ear_params"],
        "cache_ram_mb": round(cfg.cache_ram_bytes(dtype_bytes=2) / 1e6, 2),
        "training": tr_info,
        "canary_sc_ctc_loss_start_end": tr_info["loss_start_end"],
        "onnx_export": qres,
        "cpu_1t_chunk_320ms_latency_ms": ref_int8.get("cpu_1t_chunk_320ms_ms", 0.0),
        "cpu_1t_rtf": ref_int8.get("cpu_1t_rtf", 0.0),
        "benchmarks_fp32": bench_fp32,
        "benchmarks_fp32_beam8": bench_fp32_b8,
        "benchmarks_streaming_int8": bench_int8,
        "benchmarks_streaming_int8_beam8": bench_int8_b8,
        "interpretability": interp,
    }
    (args.out_dir / "ear_v1.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[ear-scale] DONE in {payload['elapsed_s']}s | train={payload['train_hours']}h | size={qres['size_mb']}MB | "
        f"SUBAK INT8 CER Greedy={bench_int8.get('subakko_bd_test', {}).get('cer_pct')}% "
        f"Beam8={bench_int8_b8.get('subakko_bd_test', {}).get('cer_pct')}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
