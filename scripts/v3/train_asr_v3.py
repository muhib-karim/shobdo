#!/usr/bin/env python3
"""Shobdo-ASR-v3: Flagship Bangla/Banglish/Dialect Whisper-large-v3-turbo training on Colab GPUs."""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import csv
import gc
import io
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import unicodedata
import urllib.parse
import urllib.request
from typing import Any


def _hf_write_token() -> str | None:
    for fp in (os.environ.get("SHOBDO_HF_TOKEN_FILE", ""), str(Path.home() / ".cache" / "huggingface" / "token")):
        if fp and Path(fp).is_file():
            tok = Path(fp).read_text(encoding="utf-8").strip()
            if tok:
                return tok
    return os.environ.get("HF_TOKEN") or None


def _hf_auth_headers() -> dict[str, str]:
    headers = {"User-Agent": "shobdo-v3/1.0"}
    tok = _hf_write_token()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    return headers


def _is_retryable_hf_exc(exc: BaseException) -> bool:
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        status = getattr(cur, "code", None)
        if status in (429, 500, 502, 503, 504):
            return True
        name = type(cur).__name__.lower()
        msg = str(cur).lower()
        if (
            "429" in msg
            or "too many requests" in msg
            or "timed out" in msg
            or "connection" in msg
            or "localentrynotfounderror" in name
            or "locate the file on the hub" in msg
        ):
            return True
        cur = getattr(cur, "__cause__", None) or getattr(cur, "__context__", None)
    return False


def _hf_download_retry(repo_id: str, filename: str, *, max_attempts: int = 5, **kwargs: Any) -> Path:
    from huggingface_hub import hf_hub_download

    dl_kwargs = dict(kwargs)
    tok = dl_kwargs.pop("token", None) or _hf_write_token()
    if tok:
        dl_kwargs["token"] = tok
    attempts = max(1, int(max_attempts))
    for attempt in range(1, attempts + 1):
        try:
            return Path(hf_hub_download(repo_id, filename, **dl_kwargs))
        except Exception as exc:
            if attempt >= attempts or not _is_retryable_hf_exc(exc):
                raise
            delay = min(45.0, float(4 * (2 ** (attempt - 1))))
            print(
                f"[asr-v3] HF download retry {attempt}/{attempts} for {repo_id}/{filename} "
                f"in {delay:.0f}s: {type(exc).__name__}",
                flush=True,
            )
            time.sleep(delay)
    raise RuntimeError(f"Unreachable HF retry state for {repo_id}/{filename}")


def _ensure_deps(full_finetune: bool = False) -> None:
    pkgs = ["transformers>=4.49,<5", "peft", "accelerate", "soundfile", "librosa", "jiwer", "pyarrow", "huggingface_hub", "scipy"]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
    if full_finetune:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"], check=False)


_PUNCT_RE = re.compile(r"[।॥,.?!;:'\"`´‘’“”„‟«»()\[\]{}\-" + "\u2014" + r"–/\\]+")


def normalize_eval_text(text: str) -> str:
    t = unicodedata.normalize("NFC", str(text or ""))
    t = _PUNCT_RE.sub(" ", t)
    return " ".join(t.split()).strip()


def _decode_wav_bytes(raw_bytes: bytes, *, target_sr: int = 16000, max_sec: float = 20.0):
    import librosa
    import numpy as np
    import soundfile as sf

    arr = None
    sr = target_sr
    try:
        arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
    except Exception:
        try:
            arr, sr = librosa.load(io.BytesIO(raw_bytes), sr=target_sr, mono=True)
        except Exception:
            return None, 0.0
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if sr != target_sr and len(arr) > 0:
        arr = librosa.resample(arr, orig_sr=sr, target_sr=target_sr)
    if len(arr) == 0:
        return None, 0.0
    max_len = int(max_sec * target_sr)
    if len(arr) > max_len:
        arr = arr[:max_len]
    dur = len(arr) / float(target_sr)
    if dur < 0.8 or float(np.sqrt(np.mean(arr ** 2))) < 1e-4:
        return None, 0.0
    peak = float(np.max(np.abs(arr)))
    if peak > 0:
        arr = (arr / peak * 0.92).astype(np.float32)
    return arr, dur


_TELEPHONY_SOS = None
_TELEPHONY_SOS_LOCK = threading.Lock()


def _get_telephony_sos():
    global _TELEPHONY_SOS
    if _TELEPHONY_SOS is None:
        with _TELEPHONY_SOS_LOCK:
            if _TELEPHONY_SOS is None:
                from scipy.signal import butter

                _TELEPHONY_SOS = butter(4, [300.0, 3400.0], btype="bandpass", fs=16000.0, output="sos")
    return _TELEPHONY_SOS


def _apply_telephony_noise(wav, rng: random.Random, snr_db: float = 5.0):
    import numpy as np
    from scipy.signal import sosfilt

    x = np.asarray(wav, dtype=np.float32)
    # 300-3400 Hz telephony bandpass
    x = sosfilt(_get_telephony_sos(), x).astype(np.float32)
    # Deterministic noise injection at snr_db
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    noise = np_rng.standard_normal(len(x)).astype(np.float32)
    sig_p = float(np.mean(x ** 2)) + 1e-9
    noi_p = float(np.mean(noise ** 2)) + 1e-9
    scale = (sig_p / (10.0 ** (snr_db / 10.0)) / noi_p) ** 0.5
    out = x + scale * noise
    peak = float(np.max(np.abs(out)))
    if peak > 0.95:
        out = out / peak * 0.95
    return out.astype(np.float32)


def _apply_mild_mic_aug(wav, rng: random.Random):
    import numpy as np

    x = np.asarray(wav, dtype=np.float32) * float(rng.uniform(0.55, 1.25))
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    noise = np_rng.standard_normal(len(x)).astype(np.float32)
    snr_db = rng.uniform(16.0, 30.0)
    sig_p = float(np.mean(x ** 2)) + 1e-9
    noi_p = float(np.mean(noise ** 2)) + 1e-9
    scale = (sig_p / (10.0 ** (snr_db / 10.0)) / noi_p) ** 0.5
    out = x + scale * noise
    peak = float(np.max(np.abs(out)))
    if peak > 0.95:
        out = out / peak * 0.95
    return out.astype(np.float32)


def _apply_speed_perturb(wav, rng: random.Random):
    """Apply linear-interpolation speed perturbation (0.9x or 1.1x) at 16 kHz."""
    import numpy as np

    x = np.asarray(wav, dtype=np.float32)
    if len(x) < 16:
        return x
    rate = float(rng.choice((0.9, 1.1)))
    new_len = min(480000, max(1, int(round(len(x) / rate))))
    old_idx = np.linspace(0.0, float(len(x) - 1), num=new_len, dtype=np.float64)
    return np.interp(old_idx, np.arange(len(x), dtype=np.float64), x).astype(np.float32)


def _save_pcm16(path: Path, wav) -> None:
    import numpy as np

    pcm = np.clip(wav * 32767.0, -32768, 32767).astype(np.int16)
    np.save(path, pcm, allow_pickle=False)


def _load_pcm16(path: Path):
    import numpy as np

    return np.load(path, allow_pickle=False).astype(np.float32) / 32767.0


def build_datasets(
    cache_dir: Path,
    *,
    max_subak_shards: int = 8,
    max_ben10: int = 1500,
    max_cv: int = 1500,
    max_indictts: int = 2000,
    max_telecom: int = 12000,
    max_banglish: int = 5500,
    eval_n: int = 100,
    include_fleurs_train: bool = False,
) -> dict[str, Any]:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi

    api = HfApi(token=_hf_write_token())
    raw_tmp = cache_dir / "_raw"
    audio_dir = cache_dir / "pcm"
    raw_tmp.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)

    build_args = {
        "max_subak_shards": int(max_subak_shards),
        "max_ben10": int(max_ben10),
        "max_cv": int(max_cv),
        "max_indictts": int(max_indictts),
        "max_telecom": int(max_telecom),
        "max_banglish": int(max_banglish),
        "eval_n": int(eval_n),
        "include_fleurs_train": bool(include_fleurs_train),
    }
    manifest_path = cache_dir / "manifest.json"
    required_evals = {"fleurs_bn_test", "subakko_bd_test", "subakko_noisy_5db", "ben10_dialect_test", "commonvoice_bn_test"}
    if manifest_path.is_file():
        cached_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if required_evals <= set((cached_manifest.get("eval") or {}).keys()) and cached_manifest.get("build_args") == build_args:
            return cached_manifest

    eval_sets: dict[str, list[dict[str, Any]]] = {
        "fleurs_bn_test": [],
        "subakko_bd_test": [],
        "subakko_noisy_5db": [],
        "ben10_dialect_test": [],
        "commonvoice_bn_test": [],
    }
    held_texts: set[str] = set()
    uid = 0

    def _add_item(dst: list[dict[str, Any]], wav, text: str, source: str, dur: float, is_eval: bool = False) -> None:
        nonlocal uid
        norm = normalize_eval_text(text)
        if not norm or len(norm) < 2:
            return
        fp = audio_dir / f"u_{uid:07d}.npy"
        uid += 1
        _save_pcm16(fp, wav)
        dst.append({"path": str(fp), "text": unicodedata.normalize("NFC", text.strip()), "norm": norm, "dur": round(dur, 2), "source": source})
        if is_eval:
            held_texts.add(norm)

    # 1. Held-out FLEURS bn_in test
    print("[asr-v3] Loading google/fleurs bn_in test...", flush=True)
    try:
        fl_pq = _hf_download_retry("google/fleurs", "bn_in/test/0000.parquet", repo_type="dataset", revision="refs/convert/parquet", local_dir=str(raw_tmp))
    except Exception:
        fl_pq = _hf_download_retry("google/fleurs", "parquet-data/bn_in/test-00000-of-00001.parquet", repo_type="dataset", local_dir=str(raw_tmp))
    tbl = pq.read_table(fl_pq)
    tcol = next((c for c in ("transcription", "raw_transcription", "text") if c in tbl.column_names), "text")
    for row in tbl.to_pylist():
        txt, aud = str(row.get(tcol) or ""), row.get("audio")
        if txt and isinstance(aud, dict) and aud.get("bytes"):
            wav, dur = _decode_wav_bytes(aud["bytes"])
            if wav is not None:
                _add_item(eval_sets["fleurs_bn_test"], wav, txt, "fleurs_bn_test", dur, is_eval=True)
        if len(eval_sets["fleurs_bn_test"]) >= eval_n:
            break
    del tbl
    fl_pq.unlink(missing_ok=True)
    print(f"[asr-v3] fleurs_bn_test: {len(eval_sets['fleurs_bn_test'])} utts", flush=True)

    # 2. SUBAK.KO test + noisy 5 dB telephony
    sub_files = sorted(f for f in api.list_repo_files("SUST-CSE-Speech/SUBAK.KO", repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet"))
    test_shards = [f for f in sub_files if "/test-" in f][:1]
    noisy_rng = random.Random(20261217)
    for rel in test_shards:
        lp = _hf_download_retry("SUST-CSE-Speech/SUBAK.KO", rel, repo_type="dataset", local_dir=str(raw_tmp))
        tbl = pq.read_table(lp)
        for row in tbl.to_pylist():
            if "yt" in str(row.get("file_path") or "").lower():
                continue
            txt, aud = str(row.get("transcription") or row.get("text") or ""), row.get("audio")
            if txt and isinstance(aud, dict) and aud.get("bytes"):
                wav, dur = _decode_wav_bytes(aud["bytes"])
                if wav is not None:
                    _add_item(eval_sets["subakko_bd_test"], wav, txt, "subakko_bd_test", dur, is_eval=True)
                    nwav = _apply_telephony_noise(wav, noisy_rng, snr_db=5.0)
                    _add_item(eval_sets["subakko_noisy_5db"], nwav, txt, "subakko_noisy_5db", dur, is_eval=True)
            if len(eval_sets["subakko_bd_test"]) >= eval_n:
                break
        del tbl
        lp.unlink(missing_ok=True)
    print(f"[asr-v3] subakko_bd_test: {len(eval_sets['subakko_bd_test'])} utts (+ noisy 5dB)", flush=True)

    # 3. Held-out CommonVoice 17.0 bn test (loaded before any train split for zero-leakage)
    cv_repo_files: list[str] = []
    cv_eval_n = min(eval_n, 100)
    try:
        cv_repo_files = sorted(api.list_repo_files("fsicoli/common_voice_17_0", repo_type="dataset"))
        if cv_eval_n > 0:
            tsv_p = _hf_download_retry("fsicoli/common_voice_17_0", "transcript/bn/test.tsv", repo_type="dataset", local_dir=str(raw_tmp))
            cv_test_map: dict[str, str] = {}
            try:
                for row in csv.DictReader(io.StringIO(tsv_p.read_text(encoding="utf-8", errors="replace")), delimiter="\t"):
                    p_bn = str(row.get("path") or "").split("/")[-1]
                    sent = str(row.get("sentence") or "").strip()
                    norm = normalize_eval_text(sent)
                    if p_bn and len(norm) >= 3 and norm not in held_texts:
                        cv_test_map[p_bn] = sent
            finally:
                tsv_p.unlink(missing_ok=True)
            cv_test_tars = [f for f in cv_repo_files if f.startswith("audio/bn/test/") and f.endswith(".tar")]
            for tar_rel in cv_test_tars:
                if len(eval_sets["commonvoice_bn_test"]) >= cv_eval_n:
                    break
                tp = _hf_download_retry("fsicoli/common_voice_17_0", tar_rel, repo_type="dataset", local_dir=str(raw_tmp))
                try:
                    with tarfile.open(tp, "r:*") as tf:
                        for mem in tf:
                            if len(eval_sets["commonvoice_bn_test"]) >= cv_eval_n:
                                break
                            if not mem.isfile():
                                continue
                            bn = mem.name.split("/")[-1]
                            sent = cv_test_map.get(bn)
                            if sent is None:
                                continue
                            norm = normalize_eval_text(sent)
                            if not norm or norm in held_texts:
                                continue
                            fobj = tf.extractfile(mem)
                            if fobj is not None:
                                wav, dur = _decode_wav_bytes(fobj.read())
                                if wav is not None:
                                    _add_item(eval_sets["commonvoice_bn_test"], wav, sent, "commonvoice_bn_test", dur, is_eval=True)
                finally:
                    tp.unlink(missing_ok=True)
        print(f"[asr-v3] commonvoice_bn_test: {len(eval_sets['commonvoice_bn_test'])} utts", flush=True)
    except Exception as e:
        print(f"[asr-v3] CommonVoice test skip warning: {e}", flush=True)

    train_items: list[dict[str, Any]] = []

    def _safe_add_train(wav, text: str, source: str, dur: float) -> bool:
        norm = normalize_eval_text(text)
        if not norm or norm in held_texts or len(norm) < 3:
            return False
        _add_item(train_items, wav, text, source, dur, is_eval=False)
        return True

    # 4. bengaliAI/Ben-10 regional BD dialects (held-out eval first, then train + valid)
    try:
        all_ben10_files = api.list_repo_files("bengaliAI/Ben-10", repo_type="dataset")
        ben10_wavs = [
            fn for fn in all_ben10_files
            if (fn.startswith("train/folder_1/") or fn.startswith("train/folder_2/")) and fn.endswith(".wav")
        ]
        ben10_valid_wavs = [fn for fn in all_ben10_files if fn.startswith("valid/") and fn.endswith(".wav")]
        wav_set = set(ben10_wavs)
        wav_map = {fn.split("/")[-1]: fn for fn in ben10_wavs}
        pairs: list[tuple[str, str]] = []
        for csv_rel in ("train/folder_1/train.csv", "train/folder_2/train.csv"):
            try:
                folder_dir = csv_rel.rsplit("/", 1)[0]
                csv_url = "https://huggingface.co/datasets/bengaliAI/Ben-10/resolve/main/" + urllib.parse.quote(csv_rel)
                csv_req = urllib.request.Request(csv_url, headers=_hf_auth_headers())
                with urllib.request.urlopen(csv_req, timeout=30) as resp:
                    csv_txt = resp.read().decode("utf-8-sig", errors="replace")
                for row in csv.DictReader(io.StringIO(csv_txt)):
                    raw_fn = str(row.get("file_name") or row.get("filename") or row.get("file") or row.get("path") or "").strip()
                    base_fn = raw_fn.split("/")[-1]
                    repo_fn = None
                    for cand in (
                        f"{folder_dir}/{raw_fn}",
                        f"{folder_dir}/{base_fn}",
                        f"{folder_dir}/{base_fn}.wav",
                        wav_map.get(base_fn),
                        wav_map.get(f"{base_fn}.wav"),
                    ):
                        if cand and cand in wav_set:
                            repo_fn = cand
                            break
                    raw_txt = str(row.get("transcripts") or row.get("sentence") or row.get("text") or row.get("transcript") or "")
                    txt = re.sub(r"<[^>]*>", " ", raw_txt)
                    txt = " ".join(txt.split()).strip()
                    norm = normalize_eval_text(txt)
                    if repo_fn and len(norm) >= 3 and norm not in held_texts:
                        pairs.append((repo_fn, txt))
            except Exception:
                continue

        ben10_eval_n = min(eval_n, 100)
        random.Random(20261217).shuffle(pairs)
        pairs = pairs[: min(len(pairs), ben10_eval_n + max_ben10 + 120)]

        def _fetch(pair: tuple[str, str]):
            url = "https://huggingface.co/datasets/bengaliAI/Ben-10/resolve/main/" + urllib.parse.quote(pair[0])
            for attempt in range(4):
                try:
                    req = urllib.request.Request(url, headers=_hf_auth_headers())
                    with urllib.request.urlopen(req, timeout=20) as resp:
                        raw = resp.read()
                    wav, dur = _decode_wav_bytes(raw)
                    return (wav, pair[1], dur) if wav is not None else None
                except Exception as exc:
                    if attempt >= 3:
                        break
                    is_429 = _is_retryable_hf_exc(exc) and ("429" in str(exc).lower() or getattr(exc, "code", None) == 429)
                    time.sleep(min(20.0, 1.5 * (2 ** attempt)) if is_429 else 0.35)
            return None

        b10_added = 0
        with ThreadPoolExecutor(max_workers=4) as pool:
            for ci in range(0, len(pairs), 200):
                if len(eval_sets["ben10_dialect_test"]) >= ben10_eval_n and b10_added >= max_ben10:
                    break
                futs = [pool.submit(_fetch, pr) for pr in pairs[ci : ci + 200]]
                try:
                    for fut in futs:
                        res = fut.result()
                        if res is None:
                            continue
                        wav, txt, dur = res
                        norm = normalize_eval_text(txt)
                        if len(eval_sets["ben10_dialect_test"]) < ben10_eval_n:
                            if len(norm) >= 3 and norm not in held_texts:
                                _add_item(eval_sets["ben10_dialect_test"], wav, txt, "ben10_dialect_test", dur, is_eval=True)
                        elif b10_added < max_ben10:
                            if _safe_add_train(wav, txt, "ben10", dur):
                                b10_added += 1
                        if len(eval_sets["ben10_dialect_test"]) >= ben10_eval_n and b10_added >= max_ben10:
                            break
                finally:
                    for fut in futs:
                        fut.cancel()

            # Add Ben-10 valid/valid.csv rows strictly to training AFTER ben10_dialect_test locks held_texts
            if b10_added < max_ben10 and ben10_valid_wavs:
                v_set = set(ben10_valid_wavs)
                v_map = {fn.split("/")[-1]: fn for fn in ben10_valid_wavs}
                v_pairs: list[tuple[str, str]] = []
                try:
                    v_url = "https://huggingface.co/datasets/bengaliAI/Ben-10/resolve/main/" + urllib.parse.quote("valid/valid.csv")
                    v_req = urllib.request.Request(v_url, headers=_hf_auth_headers())
                    with urllib.request.urlopen(v_req, timeout=30) as resp:
                        v_txt = resp.read().decode("utf-8-sig", errors="replace")
                    for row in csv.DictReader(io.StringIO(v_txt)):
                        raw_fn = str(row.get("file_name") or row.get("filename") or row.get("file") or row.get("path") or "").strip()
                        base_fn = raw_fn.split("/")[-1]
                        repo_fn = None
                        for cand in (f"valid/{raw_fn}", f"valid/{base_fn}", f"valid/{base_fn}.wav", v_map.get(base_fn), v_map.get(f"{base_fn}.wav")):
                            if cand and cand in v_set:
                                repo_fn = cand
                                break
                        raw_txt = str(row.get("transcripts") or row.get("sentence") or row.get("text") or row.get("transcript") or "")
                        txt = " ".join(re.sub(r"<[^>]*>", " ", raw_txt).split()).strip()
                        norm = normalize_eval_text(txt)
                        if repo_fn and len(norm) >= 3 and norm not in held_texts:
                            v_pairs.append((repo_fn, txt))
                except Exception:
                    v_pairs = []
                random.Random(20261217).shuffle(v_pairs)
                v_pairs = v_pairs[: max(0, max_ben10 - b10_added + 60)]
                for ci in range(0, len(v_pairs), 200):
                    if b10_added >= max_ben10:
                        break
                    futs = [pool.submit(_fetch, pr) for pr in v_pairs[ci : ci + 200]]
                    try:
                        for fut in futs:
                            res = fut.result()
                            if res is None:
                                continue
                            wav, txt, dur = res
                            if b10_added < max_ben10 and _safe_add_train(wav, txt, "ben10", dur):
                                b10_added += 1
                    finally:
                        for fut in futs:
                            fut.cancel()
        print(f"[asr-v3] ben10_dialect_test={len(eval_sets['ben10_dialect_test'])}, Ben-10 train added={b10_added} (total={len(train_items)})", flush=True)
    except Exception as e:
        print(f"[asr-v3] Ben-10 skip warning: {e}", flush=True)

    # 5. SUBAK.KO train shards
    for si, rel in enumerate([f for f in sub_files if "/train-" in f][:max_subak_shards], 1):
        lp = _hf_download_retry("SUST-CSE-Speech/SUBAK.KO", rel, repo_type="dataset", local_dir=str(raw_tmp))
        tbl = pq.read_table(lp)
        for row in tbl.to_pylist():
            if "yt" in str(row.get("file_path") or "").lower():
                continue
            txt, aud = str(row.get("transcription") or row.get("text") or ""), row.get("audio")
            if txt and isinstance(aud, dict) and aud.get("bytes"):
                wav, dur = _decode_wav_bytes(aud["bytes"])
                if wav is not None:
                    _safe_add_train(wav, txt, "subakko", dur)
        del tbl
        lp.unlink(missing_ok=True)
        pa.default_memory_pool().release_unused()
        gc.collect()
        if si % 4 == 0 or si == max_subak_shards:
            print(f"[asr-v3] SUBAK.KO shard {si}/{max_subak_shards}: train={len(train_items)}", flush=True)

    # 6. SPRINGLab/IndicTTS_Bengali
    ind_files = sorted(f for f in api.list_repo_files("SPRINGLab/IndicTTS_Bengali", repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet"))
    ind_added = 0
    for rel in ind_files:
        if ind_added >= max_indictts:
            break
        lp = _hf_download_retry("SPRINGLab/IndicTTS_Bengali", rel, repo_type="dataset", local_dir=str(raw_tmp))
        tbl = pq.read_table(lp, columns=["text", "audio"])
        for txt_raw, aud in zip(tbl.column("text").to_pylist(), tbl.column("audio").to_pylist()):
            if ind_added >= max_indictts:
                break
            if txt_raw and isinstance(aud, dict) and aud.get("bytes"):
                wav, dur = _decode_wav_bytes(aud["bytes"])
                if wav is not None and _safe_add_train(wav, str(txt_raw), "indictts", dur):
                    ind_added += 1
        del tbl
        lp.unlink(missing_ok=True)
    print(f"[asr-v3] IndicTTS added={ind_added} (total={len(train_items)})", flush=True)

    # 7. fsicoli/common_voice_17_0 bn train + dev + validated other
    try:
        cv_added = 0
        if not cv_repo_files:
            cv_repo_files = sorted(api.list_repo_files("fsicoli/common_voice_17_0", repo_type="dataset"))
        cv_splits = [("train", "train"), ("dev", "dev"), ("other", "validated")]
        for audio_split, tsv_name in cv_splits:
            if cv_added >= max_cv:
                break
            tsv_p = _hf_download_retry("fsicoli/common_voice_17_0", f"transcript/bn/{tsv_name}.tsv", repo_type="dataset", local_dir=str(raw_tmp))
            cv_map: dict[str, str] = {}
            try:
                for row in csv.DictReader(io.StringIO(tsv_p.read_text(encoding="utf-8", errors="replace")), delimiter="\t"):
                    p_bn = str(row.get("path") or "").split("/")[-1]
                    sent = str(row.get("sentence") or "").strip()
                    norm = normalize_eval_text(sent)
                    if p_bn and len(norm) >= 3 and norm not in held_texts:
                        cv_map[p_bn] = sent
            finally:
                tsv_p.unlink(missing_ok=True)
            cv_tars = [f for f in cv_repo_files if f.startswith(f"audio/bn/{audio_split}/") and f.endswith(".tar")]
            if audio_split == "other":
                cv_tars = cv_tars[:25]
            for tar_rel in cv_tars:
                if cv_added >= max_cv:
                    break
                tp = _hf_download_retry("fsicoli/common_voice_17_0", tar_rel, repo_type="dataset", local_dir=str(raw_tmp))
                try:
                    with tarfile.open(tp, "r:*") as tf:
                        for mem in tf:
                            if cv_added >= max_cv:
                                break
                            if not mem.isfile():
                                continue
                            bn = mem.name.split("/")[-1]
                            if bn in cv_map:
                                fobj = tf.extractfile(mem)
                                if fobj is not None:
                                    wav, dur = _decode_wav_bytes(fobj.read())
                                    if wav is not None and _safe_add_train(wav, cv_map[bn], "common_voice", dur):
                                        cv_added += 1
                finally:
                    tp.unlink(missing_ok=True)
        print(f"[asr-v3] CommonVoice bn train+dev+validated added={cv_added} (total={len(train_items)})", flush=True)
    except Exception as e:
        print(f"[asr-v3] CommonVoice train skip warning: {e}", flush=True)

    # 8. Optional google/fleurs bn_in train + validation (strictly after all held_texts are locked)
    if include_fleurs_train:
        fl_added = 0
        for conv_rel, main_rel in (
            ("bn_in/train/0000.parquet", "parquet-data/bn_in/train-00000-of-00001.parquet"),
            ("bn_in/validation/0000.parquet", "parquet-data/bn_in/validation-00000-of-00001.parquet"),
        ):
            fl_pq: Path | None = None
            try:
                try:
                    fl_pq = _hf_download_retry("google/fleurs", conv_rel, repo_type="dataset", revision="refs/convert/parquet", local_dir=str(raw_tmp))
                except Exception:
                    fl_pq = _hf_download_retry("google/fleurs", main_rel, repo_type="dataset", local_dir=str(raw_tmp))
                tbl = pq.read_table(fl_pq)
                tcol = next((c for c in ("transcription", "raw_transcription", "text") if c in tbl.column_names), "text")
                for row in tbl.to_pylist():
                    txt, aud = str(row.get(tcol) or ""), row.get("audio")
                    if txt and isinstance(aud, dict) and aud.get("bytes"):
                        wav, dur = _decode_wav_bytes(aud["bytes"])
                        if wav is not None and _safe_add_train(wav, txt, "fleurs_train", dur):
                            fl_added += 1
                del tbl
            except Exception as e:
                print(f"[asr-v3] FLEURS {conv_rel} skip warning: {e}", flush=True)
            finally:
                if fl_pq is not None:
                    fl_pq.unlink(missing_ok=True)
        print(f"[asr-v3] FLEURS train+val added={fl_added} (total={len(train_items)})", flush=True)

    # 9. Clean-room Bangla Telecom Customer Care Speech (v1 + v2)
    if max_telecom > 0:
        tel_added = 0
        tel_seen_audio: set[tuple[str, int]] = set()
        for tel_repo in (
            "kawshikbuet17/bengali-telecom-customer-care-speech",
            "kawshikbuet17/bengali-telecom-customer-care-speech-v2",
        ):
            if tel_added >= max_telecom:
                break
            for split_pq in ("default/train/0000.parquet", "default/validation/0000.parquet"):
                if tel_added >= max_telecom:
                    break
                tel_pq: Path | None = None
                try:
                    tel_pq = _hf_download_retry(
                        tel_repo,
                        split_pq,
                        repo_type="dataset",
                        revision="refs/convert/parquet",
                        local_dir=str(raw_tmp),
                    )
                    tbl = pq.read_table(tel_pq)
                    tcol = next((c for c in ("text", "transcription", "sentence") if c in tbl.column_names), "text")
                    for row in tbl.to_pylist():
                        if tel_added >= max_telecom:
                            break
                        txt = str(row.get(tcol) or row.get("transcription") or row.get("text") or "").strip()
                        aud = row.get("audio")
                        raw_b = aud.get("bytes") if isinstance(aud, dict) else None
                        if txt and raw_b:
                            sig = (normalize_eval_text(txt), len(raw_b))
                            if sig in tel_seen_audio:
                                continue
                            wav, dur = _decode_wav_bytes(raw_b)
                            if wav is not None and _safe_add_train(wav, txt, "telecom", dur):
                                tel_seen_audio.add(sig)
                                tel_added += 1
                    del tbl
                    pa.default_memory_pool().release_unused()
                    gc.collect()
                except Exception as e:
                    print(f"[asr-v3] Telecom {tel_repo}/{split_pq} skip warning: {e}", flush=True)
                finally:
                    if tel_pq is not None:
                        tel_pq.unlink(missing_ok=True)
        print(f"[asr-v3] Telecom Bangla added={tel_added} (total={len(train_items)})", flush=True)

    # 10. Clean-room Banglish code-mixed speech (akhikhan123/BanglaEnglishMixedAsrDataset)
    if max_banglish > 0:
        bng_added = 0
        bng_pq: Path | None = None
        try:
            bng_pq = _hf_download_retry(
                "akhikhan123/BanglaEnglishMixedAsrDataset",
                "default/train/0000.parquet",
                repo_type="dataset",
                revision="refs/convert/parquet",
                local_dir=str(raw_tmp),
            )
            tbl = pq.read_table(bng_pq)
            tcol = next((c for c in ("transcription", "text", "sentence") if c in tbl.column_names), "transcription")
            for row in tbl.to_pylist():
                if bng_added >= max_banglish:
                    break
                txt = str(row.get(tcol) or row.get("transcription") or row.get("text") or "").strip()
                aud = row.get("audio")
                raw_b = aud.get("bytes") if isinstance(aud, dict) else None
                if txt and raw_b:
                    wav, dur = _decode_wav_bytes(raw_b)
                    if wav is not None and _safe_add_train(wav, txt, "banglish", dur):
                        bng_added += 1
            del tbl
            pa.default_memory_pool().release_unused()
            gc.collect()
        except Exception as e:
            print(f"[asr-v3] Banglish skip warning: {e}", flush=True)
        finally:
            if bng_pq is not None:
                bng_pq.unlink(missing_ok=True)
        print(f"[asr-v3] Banglish added={bng_added} (total={len(train_items)})", flush=True)

    manifest = {"train": train_items, "eval": eval_sets, "build_args": build_args}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return manifest


_ASR_WER_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("subakko_bd_test", 0.35),
    ("fleurs_bn_test", 0.25),
    ("subakko_noisy_5db", 0.15),
    ("commonvoice_bn_test", 0.15),
    ("ben10_dialect_test", 0.10),
)


def _asr_weighted_wer(metrics_dict: dict[str, Any]) -> float:
    """Compute re-normalized weighted WER across available Bangla ASR evaluation splits."""
    if not isinstance(metrics_dict, dict):
        return 100.0
    total_w = 0.0
    weighted_sum = 0.0
    for split, w in _ASR_WER_WEIGHTS:
        entry = metrics_dict.get(split)
        if not isinstance(entry, dict):
            continue
        if "n" in entry and int(entry.get("n") or 0) <= 0:
            continue
        wer = entry.get("wer_pct")
        if isinstance(wer, (int, float)) and not isinstance(wer, bool):
            val = float(wer)
            if val == val and val not in (float("inf"), float("-inf")):
                weighted_sum += w * val
                total_w += w
    if total_w <= 0.0:
        return 100.0
    return round(weighted_sum / total_w, 4)


def _filter_asr_outliers(
    items: list[dict[str, Any]],
    tok_ids: list[list[int]],
) -> tuple[list[dict[str, Any]], list[list[int]]]:
    """Filter extreme token-length or speaking-rate outliers from ASR training rows."""
    kept_items: list[dict[str, Any]] = []
    kept_toks: list[list[int]] = []
    for it, toks in zip(items, tok_ids):
        if not (2 <= len(toks) <= 430):
            continue
        norm_txt = it.get("norm") or normalize_eval_text(str(it.get("text") or ""))
        dur = max(0.3, float(it.get("dur") or 1.0))
        rate = len(norm_txt) / dur
        if 1.2 <= rate <= 38.0:
            kept_items.append(it)
            kept_toks.append(toks)
    return kept_items, kept_toks


def evaluate_model(
    model,
    processor,
    eval_sets: dict[str, list[dict[str, Any]]],
    *,
    device: str,
    dtype,
    batch_size: int = 8,
    eval_beams: int = 1,
) -> dict[str, dict[str, float]]:
    import contextlib
    import jiwer
    import torch

    model.eval()
    was_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = True
    feat_dtype = dtype
    if hasattr(model, "named_parameters"):
        try:
            feat_dtype = next(p for n, p in model.named_parameters() if "conv1" in n).dtype
        except Exception:
            pass
    amp_mod = getattr(torch, "amp", None)
    autocast_fn = amp_mod.autocast if (amp_mod is not None and hasattr(amp_mod, "autocast")) else None
    beams = max(1, int(eval_beams))
    extra_gen: dict[str, Any] = {"no_repeat_ngram_size": 4} if int(eval_beams) >= 1 else {}

    results: dict[str, dict[str, float]] = {}
    for name, items in eval_sets.items():
        refs, hyps = [], []
        for i in range(0, len(items), batch_size):
            batch = items[i : i + batch_size]
            wavs = [_load_pcm16(Path(it["path"])) for it in batch]
            feats = processor.feature_extractor(wavs, sampling_rate=16000, return_tensors="pt").input_features.to(device=device, dtype=feat_dtype)
            ac_ctx = autocast_fn("cuda", dtype=dtype, enabled=(device == "cuda")) if autocast_fn is not None else contextlib.nullcontext()
            with torch.inference_mode(), ac_ctx:
                gen = model.generate(
                    input_features=feats,
                    language="bn",
                    task="transcribe",
                    max_new_tokens=440,
                    num_beams=beams,
                    **extra_gen,
                )
            texts = processor.batch_decode(gen, skip_special_tokens=True)
            for it, hyp in zip(batch, texts):
                r = it["norm"]
                h = normalize_eval_text(hyp) or "<empty>"
                refs.append(r)
                hyps.append(h)
        if not refs:
            results[name] = {"wer_pct": 100.0, "cer_pct": 100.0, "n": 0}
            continue
        wer = float(jiwer.wer(refs, hyps)) * 100.0
        cer = float(jiwer.cer(refs, hyps)) * 100.0
        results[name] = {"wer_pct": round(wer, 2), "cer_pct": round(cer, 2), "n": len(refs)}
    model.config.use_cache = was_cache
    model.train()
    return results


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hf-repo", default="muhib-karim/shobdo-v3-asr")
    p.add_argument("--base-model", default="openai/whisper-large-v3-turbo")
    p.add_argument("--max-steps", type=int, default=600)
    p.add_argument("--max-minutes", type=float, default=75.0)
    p.add_argument("--eval-every", type=int, default=150)
    p.add_argument("--max-subak-shards", type=int, default=8)
    p.add_argument("--max-indictts", type=int, default=2000)
    p.add_argument("--max-ben10", type=int, default=1500)
    p.add_argument("--max-cv", type=int, default=1500)
    p.add_argument("--max-telecom", type=int, default=12000)
    p.add_argument("--max-banglish", type=int, default=5500)
    p.add_argument("--eval-n", type=int, default=100)
    p.add_argument("--fresh", action="store_true", help="Skip downloading/resuming from HF repo")
    p.add_argument("--lora-r", type=int, default=0, help="LoRA rank (0 = auto 64/48/32 by VRAM)")
    p.add_argument("--lora-train-embeddings", action="store_true", help="Train decoder embed_tokens and proj_out alongside LoRA adapters.")
    p.add_argument("--lr", type=float, default=0.0, help="Learning rate (0.0 = auto 1.5e-4 resume / 3e-4 fresh)")
    p.add_argument("--skip-initial-eval", action="store_true", help="Skip initial eval when resumed_step > 0")
    p.add_argument("--hf-subdir", default="", help="Optional subdirectory inside HF repo (e.g. challengers/asr_r64)")
    p.add_argument("--no-hf-upload", action="store_true", help="Disable uploading checkpoints and metrics to HF")
    p.add_argument("--include-fleurs-train", action="store_true", help="Include google/fleurs bn_in train+validation in training (zero-leakage vs held_texts).")
    p.add_argument("--source-balanced", action="store_true", help="Sample batches balanced across SUBAK.KO, Ben-10 dialects, CommonVoice, IndicTTS, and FLEURS.")
    p.add_argument("--full-finetune", action="store_true", help="Full model fine-tuning (recommended for whisper-small mobile dictation) instead of LoRA.")
    p.add_argument("--noise-prob", type=float, default=0.25, help="Probability of heavy 300-3400Hz telephony noise augmentation per sample.")
    p.add_argument("--speed-perturb-prob", type=float, default=0.25, help="Probability of 0.9x/1.1x speed perturbation during training.")
    p.add_argument("--eval-beams", type=int, default=1, help="Beam width for Whisper evaluation decoding.")
    p.add_argument("--label-smoothing", type=float, default=0.0, help="Optional token cross-entropy label smoothing (0.0 disables).")
    p.add_argument("--specaug-prob", type=float, default=0.40, help="Probability of SpecAugment mel masking (>0.45 applies 2 masks).")
    p.add_argument("--source-weights", default="", help="Optional comma-separated source sampling weights (e.g. ben10=0.40,subakko=0.30).")
    p.add_argument("--warm-start-root", action="store_true", help="When --hf-subdir has no checkpoint yet, branch from HF repo root incumbent.")
    args = p.parse_args()

    _ensure_deps(full_finetune=args.full_finetune)
    import torch
    from huggingface_hub import HfApi
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import WhisperForConditionalGeneration, WhisperProcessor, get_cosine_schedule_with_warmup

    t_start = time.monotonic()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = bool(device == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8)
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device == "cuda" else torch.float32)
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if device == "cuda" else 0.0
    bs = 16 if vram_gb >= 38 else (8 if vram_gb >= 22 else 4)
    grad_accum = max(1, 32 // bs)
    if args.full_finetune and ("large" in args.base_model.lower() or "medium" in args.base_model.lower()):
        if vram_gb < 22:
            bs = 2
            grad_accum = 16
        elif vram_gb < 38:
            bs = 4
            grad_accum = 8
    lora_r = 0 if args.full_finetune else (args.lora_r if args.lora_r > 0 else (64 if vram_gb >= 38 else (48 if vram_gb >= 22 else 32)))
    print(f"[asr-v3] device={device} vram={vram_gb:.1f}GB dtype={dtype} bs={bs} grad_accum={grad_accum} mode={'full_finetune' if args.full_finetune else f'lora_r={lora_r}'}", flush=True)

    cache_dir = Path("/content/v3_asr_cache")
    out_dir = Path("/content/v3_out")
    ckpt_dir = out_dir / "checkpoint"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    manifest = build_datasets(
        cache_dir,
        max_subak_shards=args.max_subak_shards,
        max_indictts=args.max_indictts,
        max_ben10=args.max_ben10,
        max_cv=args.max_cv,
        max_telecom=args.max_telecom,
        max_banglish=args.max_banglish,
        eval_n=args.eval_n,
        include_fleurs_train=args.include_fleurs_train,
    )
    train_items = list(manifest["train"])
    eval_sets = manifest["eval"]
    if not train_items:
        raise RuntimeError("No training utterances loaded!")
    print(f"[asr-v3] Dataset ready: train={len(train_items)}, eval={ {k: len(v) for k, v in eval_sets.items()} }", flush=True)

    subdir = args.hf_subdir.strip("/")
    prefix = f"{subdir}/" if subdir else ""

    hf_tok = _hf_write_token()
    api = HfApi(token=hf_tok)
    resumed_step = 0
    resumed_from_hf = False
    branched_from_root = False
    history: list[dict[str, Any]] = []
    best_wer = 100.0
    best_comp_wer = 100.0
    has_prev_best = False
    has_prev_comp_best = False
    model = None
    processor = None

    if args.full_finetune:
        if not args.fresh:
            try:
                rfiles = set(api.list_repo_files(args.hf_repo))
                has_full_ckpt = (
                    f"{prefix}config.json" in rfiles
                    and (f"{prefix}model.safetensors" in rfiles or f"{prefix}pytorch_model.bin" in rfiles)
                    and f"{prefix}adapter_config.json" not in rfiles
                )
                has_root_ckpt = (
                    bool(subdir)
                    and args.warm_start_root
                    and "config.json" in rfiles
                    and ("model.safetensors" in rfiles or "pytorch_model.bin" in rfiles)
                    and "adapter_config.json" not in rfiles
                )
                if has_full_ckpt or has_root_ckpt:
                    from huggingface_hub import snapshot_download

                    resume_root = ckpt_dir / ("resume" if has_full_ckpt else "resume_root")
                    shutil.rmtree(resume_root, ignore_errors=True)
                    allow_patterns = (
                        [f"{prefix}*"]
                        if (has_full_ckpt and subdir)
                        else [f for f in rfiles if "/" not in f and not f.endswith(".md")]
                    )
                    snap = snapshot_download(args.hf_repo, local_dir=str(resume_root), allow_patterns=allow_patterns, token=hf_tok)
                    snap_dir = (Path(snap) / subdir) if (has_full_ckpt and subdir) else Path(snap)
                    proc_src = str(snap_dir) if (snap_dir / "preprocessor_config.json").is_file() else args.base_model
                    processor = WhisperProcessor.from_pretrained(proc_src, language="bn", task="transcribe")
                    model = WhisperForConditionalGeneration.from_pretrained(str(snap_dir), torch_dtype=torch.float32)
                    if has_full_ckpt:
                        resumed_from_hf = True
                        if (snap_dir / "eval_metrics.json").is_file():
                            prev = json.loads((snap_dir / "eval_metrics.json").read_text(encoding="utf-8"))
                            history = list(prev.get("history") or [])
                            prev_best = prev.get("best_fleurs_wer_pct")
                            if prev_best is not None:
                                best_wer = float(prev_best)
                                has_prev_best = True
                            prev_comp = prev.get("best_composite_wer_pct")
                            if prev_comp is not None:
                                best_comp_wer = float(prev_comp)
                                has_prev_comp_best = True
                            elif history:
                                hist_comps = [_asr_weighted_wer(h.get("metrics") or {}) for h in history if isinstance(h, dict) and isinstance(h.get("metrics"), dict)]
                                if hist_comps:
                                    best_comp_wer = min(hist_comps)
                                    has_prev_comp_best = True
                            resumed_step = int(prev.get("step", 0))
                        print(
                            f"[asr-v3] Resumed full-finetune model from {args.hf_repo}/{subdir or ''} "
                            f"at step={resumed_step} best_wer={best_wer} best_comp_wer={best_comp_wer} history_len={len(history)}",
                            flush=True,
                        )
                    else:
                        branched_from_root = True
                        print(
                            f"[asr-v3] Warm-started full-finetune challenger {subdir} from {args.hf_repo} root",
                            flush=True,
                        )
            except Exception as e:
                print(f"[asr-v3] Full-finetune resume skipped ({e}); starting from {args.base_model}", flush=True)
        if processor is None:
            processor = WhisperProcessor.from_pretrained(args.base_model, language="bn", task="transcribe")
        if model is None:
            model = WhisperForConditionalGeneration.from_pretrained(args.base_model, torch_dtype=torch.float32)
        model.generation_config.language = "bn"
        model.generation_config.task = "transcribe"
        model.generation_config.forced_decoder_ids = None
        for p_ in model.parameters():
            p_.requires_grad = True
    else:
        processor = WhisperProcessor.from_pretrained(args.base_model, language="bn", task="transcribe")
        base = WhisperForConditionalGeneration.from_pretrained(args.base_model, torch_dtype=dtype)
        base.generation_config.language = "bn"
        base.generation_config.task = "transcribe"
        base.generation_config.forced_decoder_ids = None

        if not args.fresh:
            try:
                rfiles = set(api.list_repo_files(args.hf_repo))
                has_sub_lora = f"{prefix}adapter_config.json" in rfiles
                has_root_lora = bool(subdir) and args.warm_start_root and ("adapter_config.json" in rfiles)
                if has_sub_lora or has_root_lora:
                    from huggingface_hub import snapshot_download

                    resume_root = ckpt_dir / ("resume" if has_sub_lora else "resume_root")
                    shutil.rmtree(resume_root, ignore_errors=True)
                    allow_patterns = (
                        [f"{prefix}*"]
                        if (has_sub_lora and subdir)
                        else [f for f in rfiles if "/" not in f and not f.endswith(".md")]
                    )
                    snap = snapshot_download(args.hf_repo, local_dir=str(resume_root), allow_patterns=allow_patterns, token=hf_tok)
                    snap_dir = (Path(snap) / subdir) if (has_sub_lora and subdir) else Path(snap)
                    model = PeftModel.from_pretrained(base, str(snap_dir), is_trainable=True)
                    peft_cfg = getattr(model, "peft_config", None) or {}
                    if "default" in peft_cfg and getattr(peft_cfg["default"], "r", None):
                        lora_r = int(peft_cfg["default"].r)
                    if has_sub_lora:
                        resumed_from_hf = True
                        if (snap_dir / "eval_metrics.json").is_file():
                            prev = json.loads((snap_dir / "eval_metrics.json").read_text(encoding="utf-8"))
                            history = list(prev.get("history") or [])
                            prev_best = prev.get("best_fleurs_wer_pct")
                            if prev_best is not None:
                                best_wer = float(prev_best)
                                has_prev_best = True
                            prev_comp = prev.get("best_composite_wer_pct")
                            if prev_comp is not None:
                                best_comp_wer = float(prev_comp)
                                has_prev_comp_best = True
                            elif history:
                                hist_comps = [_asr_weighted_wer(h.get("metrics") or {}) for h in history if isinstance(h, dict) and isinstance(h.get("metrics"), dict)]
                                if hist_comps:
                                    best_comp_wer = min(hist_comps)
                                    has_prev_comp_best = True
                            resumed_step = int(prev.get("step", 0))
                        print(
                            f"[asr-v3] Resumed LoRA adapter from {args.hf_repo}/{subdir or ''} "
                            f"at step={resumed_step} best_wer={best_wer} best_comp_wer={best_comp_wer} history_len={len(history)}",
                            flush=True,
                        )
                    else:
                        branched_from_root = True
                        print(
                            f"[asr-v3] Warm-started LoRA challenger {subdir} from {args.hf_repo} root (r={lora_r})",
                            flush=True,
                        )
            except Exception as e:
                print(f"[asr-v3] Resume skipped/unavailable ({e}); starting fresh LoRA", flush=True)

        if model is None:
            lcfg_kw: dict[str, Any] = {
                "r": lora_r,
                "lora_alpha": lora_r * 2,
                "target_modules": ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
                "lora_dropout": 0.05,
                "bias": "none",
            }
            if args.lora_train_embeddings:
                lcfg_kw["modules_to_save"] = ["embed_tokens", "proj_out"]
            lcfg = LoraConfig(**lcfg_kw)
            model = get_peft_model(base, lcfg)

    model.to(device)
    for p_ in model.parameters():
        if p_.requires_grad and p_.dtype != torch.float32:
            p_.data = p_.data.float()
    model.enable_input_require_grads()
    # Whisper encoder starts at frozen conv1/conv2; force requires_grad into transformer blocks for gradient checkpointing
    try:
        enc_conv2 = model.model.encoder.conv2 if args.full_finetune else model.base_model.model.model.encoder.conv2
        enc_conv2.register_forward_hook(lambda _m, _in, out: out.requires_grad_(True) if isinstance(out, torch.Tensor) else out)
    except Exception:
        pass
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False

    def _upload_state(
        step: int,
        metrics_history: list[dict[str, Any]],
        best_fleurs: float,
        best_comp: float,
        *,
        upload_weights: bool = True,
    ) -> None:
        payload = {
            "track": "asr",
            "base_model": args.base_model,
            "training_mode": ("full_finetune" if args.full_finetune else "lora"),
            "lora_r": lora_r,
            "hf_subdir": subdir,
            "branched_from_root": branched_from_root,
            "step": step,
            "best_fleurs_wer_pct": best_fleurs,
            "best_composite_wer_pct": best_comp,
            "latest": metrics_history[-1] if metrics_history else {},
            "history": metrics_history,
        }
        metrics_json = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
        metrics_fp = out_dir / "eval_metrics.json"
        metrics_fp.write_text(metrics_json, encoding="utf-8")
        if not upload_weights:
            if args.no_hf_upload:
                print(f"[asr-v3] Saved metrics locally (--no-hf-upload) at step={step}", flush=True)
                return
            metrics_repo_path = f"{subdir}/eval_metrics.json" if subdir else "eval_metrics.json"
            api.upload_file(
                path_or_fileobj=str(metrics_fp),
                path_in_repo=metrics_repo_path,
                repo_id=args.hf_repo,
                commit_message=f"shobdo-v3-asr step {step} metrics",
            )
            print(f"[asr-v3] Pushed metrics to {args.hf_repo}/{metrics_repo_path} at step={step}", flush=True)
            return
        save_dir = ckpt_dir / "latest"
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(save_dir)
        processor.save_pretrained(save_dir)
        (save_dir / "eval_metrics.json").write_text(metrics_json, encoding="utf-8")
        if args.no_hf_upload:
            print(f"[asr-v3] Saved checkpoint + metrics locally (--no-hf-upload) at step={step}", flush=True)
            return
        upload_kw: dict[str, Any] = {
            "folder_path": str(save_dir),
            "repo_id": args.hf_repo,
            "commit_message": f"shobdo-v3-asr step {step}",
        }
        if subdir:
            upload_kw["path_in_repo"] = subdir
        api.upload_folder(**upload_kw)
        print(f"[asr-v3] Pushed checkpoint + metrics to {args.hf_repo} ({subdir or 'root'}) at step={step}", flush=True)

    if not (args.skip_initial_eval and resumed_step > 0) or not history:
        step0 = evaluate_model(
            model,
            processor,
            eval_sets,
            device=device,
            dtype=dtype,
            batch_size=max(4, bs),
            eval_beams=args.eval_beams,
        )
        print(f"[asr-v3] STEP {resumed_step} BASELINE: {json.dumps(step0, allow_nan=False)}", flush=True)
        history.append({"step": resumed_step, "elapsed_s": round(time.monotonic() - t_start, 1), "metrics": step0})
        cur0_wer = step0["fleurs_bn_test"]["wer_pct"]
        cur0_comp = _asr_weighted_wer(step0)
        best_wer = min(best_wer, cur0_wer) if has_prev_best else cur0_wer
        best_comp_wer = min(best_comp_wer, cur0_comp) if has_prev_comp_best else cur0_comp
        if resumed_step == 0:
            _upload_state(resumed_step, history, best_wer, best_comp_wer, upload_weights=False)
    else:
        print(f"[asr-v3] Skipping initial eval (resumed_step={resumed_step}, history_len={len(history)}, best_wer={best_wer}, best_comp_wer={best_comp_wer})", flush=True)

    # Whisper prompt prefix tokens: <|startoftranscript|><|bn|><|transcribe|><|notimestamps|>
    prompt_ids = processor.get_decoder_prompt_ids(language="bn", task="transcribe")
    sot_id = int(model.config.decoder_start_token_id)
    prefix_tokens = [sot_id] + [tid for _, tid in prompt_ids]
    eos_id = int(processor.tokenizer.eos_token_id)
    pad_id = int(processor.tokenizer.pad_token_id if processor.tokenizer.pad_token_id is not None else eos_id)

    train_tok_ids = [processor.tokenizer(it["text"], add_special_tokens=False).input_ids[:440] for it in train_items]
    filt_items, filt_toks = _filter_asr_outliers(train_items, train_tok_ids)
    dropped_outliers = len(train_items) - len(filt_items)
    if filt_items:
        if dropped_outliers > 0:
            print(f"[asr-v3] Filtered {dropped_outliers} outlier rows (kept {len(filt_items)}/{len(train_items)})", flush=True)
        train_items, train_tok_ids = filt_items, filt_toks

    default_lr = (2.5e-5 if resumed_step > 0 else 5.0e-5) if args.full_finetune else (1.5e-4 if resumed_step > 0 else 3e-4)
    lr = args.lr if args.lr > 0.0 else default_lr
    remaining_steps = max(1, args.max_steps - resumed_step)
    warmup_steps = min(60, max(10, remaining_steps // 10))
    trainable = [p_ for p_ in model.parameters() if p_.requires_grad]
    if args.full_finetune:
        try:
            import bitsandbytes as bnb
            optimizer = bnb.optim.AdamW8bit(trainable, lr=lr, weight_decay=0.01)
        except Exception:
            optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    else:
        optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=remaining_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and dtype == torch.float16))
    print(f"[asr-v3] Training schedule: lr={lr:.2e} remaining_steps={remaining_steps} warmup_steps={warmup_steps}", flush=True)

    source_buckets: dict[str, list[int]] = {}
    for idx_s, it_s in enumerate(train_items):
        source_buckets.setdefault(str(it_s.get("source") or "subakko"), []).append(idx_s)
    target_src_weights = {
        "subakko": 0.34,
        "ben10": 0.20,
        "common_voice": 0.12,
        "telecom": 0.14,
        "banglish": 0.08,
        "indictts": 0.06,
        "fleurs_train": 0.06,
    }
    for part in str(args.source_weights or "").split(","):
        if "=" in part:
            k_w, v_w = part.split("=", 1)
            if k_w.strip():
                try:
                    target_src_weights[k_w.strip()] = max(0.01, float(v_w.strip()))
                except ValueError:
                    pass
    active_sources = [s for s, b_idxs in source_buckets.items() if b_idxs]
    active_src_weights = [target_src_weights.get(s, 0.05) for s in active_sources]
    noise_prob = max(0.0, min(1.0, float(args.noise_prob)))
    speed_perturb_prob = max(0.0, min(1.0, float(args.speed_perturb_prob)))
    specaug_prob = max(0.0, min(1.0, float(args.specaug_prob)))
    label_smoothing = min(0.3, max(0.0, float(args.label_smoothing)))

    def _prepare_step_batches(step_seed: int) -> list[tuple[Any, Any, Any]]:
        step_rng = random.Random(step_seed)
        micro_batches: list[tuple[Any, Any, Any]] = []
        for _ in range(grad_accum):
            if args.source_balanced and active_sources:
                chosen_srcs = step_rng.choices(active_sources, weights=active_src_weights, k=bs)
                idxs = [source_buckets[s][step_rng.randrange(len(source_buckets[s]))] for s in chosen_srcs]
            else:
                idxs = [step_rng.randrange(len(train_items)) for _ in range(bs)]
            wavs = []
            tok_seqs = []
            for idx in idxs:
                it = train_items[idx]
                w = _load_pcm16(Path(it["path"]))
                if speed_perturb_prob > 0.0 and step_rng.random() < speed_perturb_prob:
                    w = _apply_speed_perturb(w, step_rng)
                r_aug = step_rng.random()
                if r_aug < noise_prob:
                    w = _apply_telephony_noise(w, step_rng, snr_db=step_rng.uniform(3.0, 18.0))
                elif r_aug < min(1.0, noise_prob + 0.15):
                    w = _apply_mild_mic_aug(w, step_rng)
                wavs.append(w)
                seq = prefix_tokens + train_tok_ids[idx] + [eos_id]
                tok_seqs.append(seq)
            feats = processor.feature_extractor(wavs, sampling_rate=16000, return_tensors="pt").input_features
            # SpecAugment-style light freq/time masking on mels during training
            if step_rng.random() < specaug_prob:
                n_mels = int(feats.shape[1])
                n_frames = int(feats.shape[2])
                n_masks = 2 if specaug_prob > 0.45 else 1
                for _m in range(n_masks):
                    f0 = step_rng.randint(0, max(0, n_mels - 20))
                    feats[:, f0 : min(n_mels, f0 + step_rng.randint(4, 16)), :] = 0
                    t0 = step_rng.randint(0, max(0, n_frames - 400))
                    feats[:, :, t0 : min(n_frames, t0 + step_rng.randint(20, 80))] = 0
            max_l = max(len(s) for s in tok_seqs)
            dec_in = torch.full((bs, max_l - 1), pad_id, dtype=torch.long)
            labels = torch.full((bs, max_l - 1), -100, dtype=torch.long)
            plen = len(prefix_tokens) - 1
            for bi, s in enumerate(tok_seqs):
                dec_in[bi, : len(s) - 1] = torch.tensor(s[:-1], dtype=torch.long)
                labels[bi, plen : len(s) - 1] = torch.tensor(s[plen + 1 :], dtype=torch.long)
            micro_batches.append((feats, dec_in, labels))
        return micro_batches

    model.train()
    step = resumed_step
    running_loss = 0.0
    loss_steps = 0
    weights_uploaded = resumed_from_hf
    optimizer.zero_grad(set_to_none=True)

    prefetch_ahead = 2
    with ThreadPoolExecutor(max_workers=2) as prefetch_pool:
        prefetch_q: deque[Any] = deque()
        next_prefetch_step = step
        if ((time.monotonic() - t_start) / 60.0) < args.max_minutes:
            while len(prefetch_q) < prefetch_ahead and next_prefetch_step < args.max_steps:
                next_prefetch_step += 1
                prefetch_q.append(prefetch_pool.submit(_prepare_step_batches, 20261217 + next_prefetch_step))

        try:
            while step < args.max_steps and ((time.monotonic() - t_start) / 60.0) < args.max_minutes:
                step += 1
                cur_fut = prefetch_q.popleft()
                if len(prefetch_q) < prefetch_ahead and next_prefetch_step < args.max_steps:
                    next_prefetch_step += 1
                    prefetch_q.append(prefetch_pool.submit(_prepare_step_batches, 20261217 + next_prefetch_step))

                step_micros = cur_fut.result()
                micro_ok = 0
                train_feat_dtype = torch.float32 if args.full_finetune else dtype
                for micro, (feats_cpu, dec_in_cpu, labels_cpu) in enumerate(step_micros):
                    feats = feats_cpu.to(device=device, dtype=train_feat_dtype)
                    dec_in = dec_in_cpu.to(device=device)
                    labels = labels_cpu.to(device=device)

                    with torch.amp.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
                        out = model(input_features=feats, decoder_input_ids=dec_in, labels=labels)
                        if label_smoothing > 0.0:
                            logits = out.logits.float()
                            ce = torch.nn.functional.cross_entropy(
                                logits.view(-1, logits.size(-1)),
                                labels.view(-1),
                                ignore_index=-100,
                                label_smoothing=label_smoothing,
                            )
                            loss = ce / grad_accum
                        else:
                            loss = out.loss / grad_accum
                    if not torch.isfinite(loss):
                        print(f"[asr-v3] Non-finite loss at step={step} micro={micro}; skipping microbatch", flush=True)
                        continue
                    micro_ok += 1
                    if scaler.is_enabled():
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()
                    running_loss += float(loss.item())

                if micro_ok == 0:
                    optimizer.zero_grad(set_to_none=True)
                    continue

                loss_steps += 1
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    optimizer.step()
                sched.step()
                optimizer.zero_grad(set_to_none=True)

                if step % 25 == 0:
                    avg_l = running_loss / float(max(1, loss_steps))
                    running_loss = 0.0
                    loss_steps = 0
                    print(f"[asr-v3] step={step}/{args.max_steps} loss={avg_l:.4f} lr={sched.get_last_lr()[0]:.2e} elapsed={time.monotonic()-t_start:.0f}s", flush=True)

                if step % args.eval_every == 0 or step >= args.max_steps or ((time.monotonic() - t_start) / 60.0) >= args.max_minutes:
                    ev = evaluate_model(
                        model,
                        processor,
                        eval_sets,
                        device=device,
                        dtype=dtype,
                        batch_size=max(4, bs),
                        eval_beams=args.eval_beams,
                    )
                    print(f"[asr-v3] EVAL step={step}: {json.dumps(ev, allow_nan=False)}", flush=True)
                    history.append({"step": step, "elapsed_s": round(time.monotonic() - t_start, 1), "metrics": ev})
                    cur_wer = ev["fleurs_bn_test"]["wer_pct"]
                    cur_comp_wer = _asr_weighted_wer(ev)
                    improved = (cur_comp_wer <= best_comp_wer) or (cur_wer <= best_wer)
                    best_wer = min(best_wer, cur_wer)
                    best_comp_wer = min(best_comp_wer, cur_comp_wer)
                    if improved:
                        best_dir = ckpt_dir / "best"
                        best_dir.mkdir(parents=True, exist_ok=True)
                        model.save_pretrained(best_dir)
                        processor.save_pretrained(best_dir)
                    should_upload_weights = improved or (not weights_uploaded)
                    _upload_state(step, history, best_wer, best_comp_wer, upload_weights=should_upload_weights)
                    if should_upload_weights and not args.no_hf_upload:
                        weights_uploaded = True
        finally:
            while prefetch_q:
                prefetch_q.popleft().cancel()

    print("[asr-v3] DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
