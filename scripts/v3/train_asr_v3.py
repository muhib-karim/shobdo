#!/usr/bin/env python3
"""Shobdo-ASR-v3: Flagship Bangla/Banglish/Dialect Whisper-large-v3-turbo training on Colab GPUs."""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import contextlib
import csv
import gc
import importlib.metadata
import importlib.util
import inspect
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
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN") or None


def _hf_auth_headers() -> dict[str, str]:
    headers = {"User-Agent": "shobdo-v3/1.0"}
    tok = _hf_write_token()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    return headers


def _hf_uri_to_resolve_url(uri: str) -> str | None:
    """Convert an hf://datasets/<owner>/<repo>[@<rev>]/<relpath> URI to an HTTPS resolve URL."""
    s = str(uri or "").strip()
    if not s.startswith("hf://datasets/"):
        return None
    rest = s[len("hf://datasets/"):].lstrip("/")
    parts = rest.split("/", 2)
    if len(parts) < 3:
        return None
    owner, repo_part, relpath = (p.strip() for p in parts)
    relpath = relpath.lstrip("/")
    if not owner or not repo_part or not relpath:
        return None
    if "@" in repo_part:
        repo, rev = repo_part.split("@", 1)
    else:
        repo, rev = repo_part, "main"
    repo, rev = repo.strip(), rev.strip()
    if not repo or not rev:
        return None
    return (
        f"https://huggingface.co/datasets/{urllib.parse.quote(owner, safe='')}/"
        f"{urllib.parse.quote(repo, safe='')}/resolve/{urllib.parse.quote(rev, safe='')}/"
        f"{urllib.parse.quote(relpath, safe='/')}"
    )


def _fetch_hf_audio_bytes(aud: Any, *, timeout: int = 20) -> bytes | None:
    """Return raw audio bytes from an inline HF parquet struct or an hf://datasets/... URI."""
    if isinstance(aud, dict):
        inline = aud.get("bytes")
        if inline:
            return bytes(inline)
        uri = str(aud.get("path") or "").strip()
    elif isinstance(aud, str):
        uri = aud.strip()
    else:
        return None
    url = _hf_uri_to_resolve_url(uri)
    if not url:
        return None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=_hf_auth_headers())
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            if data:
                return data
        except Exception as exc:
            if attempt < 2:
                is_429 = getattr(exc, "code", None) == 429 or "429" in str(exc)
                time.sleep((3.0, 8.0)[attempt] if is_429 else (0.5, 1.0)[attempt])
    return None


def _iter_parquet_audio_rows(
    tbl,
    *,
    text_cols: tuple[str, ...],
    max_needed: int,
    seed: int,
    normalize_fn,
    seen_sigs: set[tuple[str, int]] | None = None,
    max_sec: float = 29.5,
    max_workers: int = 12,
):
    """Yield (wav, txt, dur) from inline parquet audio bytes or hf:// URI rows concurrently."""
    if max_needed <= 0:
        return
    tcol = next((c for c in text_cols if c in tbl.column_names), text_cols[0])
    yielded = 0
    uri_cands: list[tuple[str, Any]] = []
    for row in tbl.to_pylist():
        if yielded >= max_needed:
            return
        txt = str(row.get(tcol) or "").strip()
        if not txt:
            for alt in text_cols:
                txt = str(row.get(alt) or "").strip()
                if txt:
                    break
        aud = row.get("audio")
        if not txt or aud is None or len(normalize_fn(txt)) < 3:
            continue
        raw_b = aud.get("bytes") if isinstance(aud, dict) else None
        if raw_b:
            sig = (normalize_fn(txt), len(raw_b))
            if seen_sigs is not None and sig in seen_sigs:
                continue
            wav, dur = _decode_wav_bytes(raw_b, max_sec=max_sec, drop_over_max=True)
            if wav is not None:
                if seen_sigs is not None:
                    seen_sigs.add(sig)
                yielded += 1
                yield wav, txt, dur
        else:
            path_s = aud.get("path") if isinstance(aud, dict) else (aud if isinstance(aud, str) else "")
            if _hf_uri_to_resolve_url(str(path_s or "")):
                uri_cands.append((txt, aud))

    if yielded >= max_needed or not uri_cands:
        return
    random.Random(seed).shuffle(uri_cands)
    uri_cands = uri_cands[: min(len(uri_cands), (max_needed - yielded) + 250)]

    def _fetch_one(item: tuple[str, Any]):
        txt_i, aud_i = item
        raw_b = _fetch_hf_audio_bytes(aud_i)
        if not raw_b:
            return None
        wav_i, dur_i = _decode_wav_bytes(raw_b, max_sec=max_sec, drop_over_max=True)
        if wav_i is None:
            return None
        return wav_i, txt_i, dur_i, len(raw_b)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for ci in range(0, len(uri_cands), 240):
            if yielded >= max_needed:
                break
            futs = [pool.submit(_fetch_one, item) for item in uri_cands[ci : ci + 240]]
            try:
                for fut in futs:
                    if yielded >= max_needed:
                        break
                    res = fut.result()
                    if res is None:
                        continue
                    wav_i, txt_i, dur_i, nbytes = res
                    sig = (normalize_fn(txt_i), nbytes)
                    if seen_sigs is not None:
                        if sig in seen_sigs:
                            continue
                        seen_sigs.add(sig)
                    yielded += 1
                    yield wav_i, txt_i, dur_i
            finally:
                for fut in futs:
                    fut.cancel()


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


def _retry_after_seconds(exc: BaseException) -> float | None:
    """Extract and clamp numeric HTTP Retry-After header from an exception chain."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        resp = getattr(cur, "response", None)
        headers = getattr(resp, "headers", None) if resp is not None else getattr(cur, "headers", None)
        if headers is not None and hasattr(headers, "get"):
            raw = headers.get("Retry-After") or headers.get("retry-after")
            if raw is not None:
                try:
                    return max(5.0, min(120.0, float(str(raw).strip())))
                except (TypeError, ValueError):
                    pass
        cur = getattr(cur, "__cause__", None) or getattr(cur, "__context__", None)
    return None


def _hf_call_retry(fn, *args: Any, max_attempts: int = 8, label: str = "hf", **kwargs: Any):
    """Call a Hugging Face Hub helper with Retry-After and exponential backoff on 429/transient errors."""
    attempts = max(1, int(max_attempts))
    for attempt in range(1, attempts + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            if attempt >= attempts or not _is_retryable_hf_exc(exc):
                raise
            ra = _retry_after_seconds(exc)
            delay = ra if ra is not None else min(90.0, float(6 * (2 ** (attempt - 1))))
            print(
                f"[asr-v3] HF {label} retry {attempt}/{attempts} in {delay:.0f}s: {type(exc).__name__}",
                flush=True,
            )
            time.sleep(delay)
    raise RuntimeError(f"Unreachable HF retry state for {label}")


def _hf_download_retry(repo_id: str, filename: str, *, max_attempts: int = 8, **kwargs: Any) -> Path:
    from huggingface_hub import hf_hub_download

    dl_kwargs = dict(kwargs)
    tok = dl_kwargs.pop("token", None) or _hf_write_token()
    if tok:
        dl_kwargs["token"] = tok
    res = _hf_call_retry(
        hf_hub_download,
        repo_id,
        filename,
        max_attempts=max_attempts,
        label=f"download {repo_id}/{filename}",
        **dl_kwargs,
    )
    return Path(res)


def _tpu_constraint_args() -> list[str]:
    """Pin pre-installed torch/torch_tpu versions on Colab TPU VMs so pip never clobbers the TPU backend."""
    has_tpu_pkg = importlib.util.find_spec("torch_tpu") is not None
    if not has_tpu_pkg and os.environ.get("PJRT_DEVICE", "").upper() != "TPU" and not os.environ.get("TPU_ACCELERATOR_TYPE"):
        return []
    pins: list[str] = []
    for pkg in ("torch", "torch_tpu", "torch-tpu", "numpy"):
        try:
            ver = importlib.metadata.version(pkg)
            pins.append(f"{pkg}=={ver}")
        except Exception:
            continue
    if not pins:
        return []
    c_path = Path("/tmp/tpu_torch_constraint.txt")
    c_path.write_text("\n".join(pins) + "\n", encoding="utf-8")
    return ["-c", str(c_path)]


def _ensure_deps(full_finetune: bool = False) -> None:
    pkgs = ["transformers>=4.49,<5", "peft", "accelerate", "soundfile", "librosa", "jiwer", "pyarrow", "huggingface_hub", "scipy"]
    c_args = _tpu_constraint_args()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *c_args, *pkgs], check=True)
    if full_finetune and not c_args:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"], check=False)


_PUNCT_RE = re.compile(r"[।॥,.?!;:'\"`´‘’“”„‟«»()\[\]{}\-" + "\u2014" + r"–/\\]+")


def canonicalize_bangla_target(text: str) -> str:
    """Clean and canonicalize training transcript text (strip XML-like tags, repair split kars/nuktas)."""
    cleaned = re.sub(r"<[^>]*>", " ", str(text or ""))
    try:
        from shobdo_v3.postprocess import canonicalize_bangla_unicode

        return canonicalize_bangla_unicode(cleaned)
    except Exception:
        out = unicodedata.normalize("NFC", cleaned)
        for src, dst in (("\u09c7\u09be", "\u09cb"), ("\u09be\u09c7", "\u09cb"), ("\u09c7\u09d7", "\u09cc"), ("\u09d7\u09c7", "\u09cc")):
            out = out.replace(src, dst)
        for src, dst in (("\u09a1\u09bc", "\u09dc"), ("\u09a2\u09bc", "\u09dd"), ("\u09af\u09bc", "\u09df")):
            out = out.replace(src, dst)
        return " ".join(out.split()).strip()


def normalize_eval_text(text: str) -> str:
    t = unicodedata.normalize("NFC", str(text or ""))
    t = _PUNCT_RE.sub(" ", t)
    return " ".join(t.split()).strip()


def _decode_wav_bytes(
    raw_bytes: bytes,
    *,
    target_sr: int = 16000,
    max_sec: float = 30.0,
    drop_over_max: bool = False,
):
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
        if drop_over_max:
            return None, 0.0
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

    p = Path(path)
    if p.suffix.lower() in (".flac", ".wav", ".ogg"):
        import soundfile as sf

        arr, _ = sf.read(str(p), dtype="float32", always_2d=False)
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        return arr
    return np.load(p, allow_pickle=False).astype(np.float32) / 32767.0


def _spot_check_audio_paths(items: Any) -> bool:
    """Verify non-empty item list has existing audio files at head and tail."""
    if not isinstance(items, list) or not items:
        return False
    first_p = items[0].get("path") if isinstance(items[0], dict) else None
    last_p = items[-1].get("path") if isinstance(items[-1], dict) else None
    return bool(first_p and last_p and Path(str(first_p)).is_file() and Path(str(last_p)).is_file())


def _interleave_train_parquets(parquets: list[str]) -> list[str]:
    """Spread base shards and round-robin interleave ext_<source>_* shards across sources."""
    groups: dict[str, list[str]] = {}
    for rel in sorted(parquets):
        stem = Path(rel).stem
        if stem.startswith("ext_"):
            parts = stem.split("_")
            # ext_indicvoices_r_0001 -> ext_indicvoices_r
            key = "_".join(parts[:-1]) if len(parts) >= 3 and parts[-1].isdigit() else stem
        else:
            key = "shard"
        groups.setdefault(key, []).append(rel)

    if "shard" in groups and len(groups["shard"]) > 2:
        sh = groups["shard"]
        # Stride base shards so early (Ben-10/SUBAK.KO), mid (CV22), and late (Shrutilipi) mix evenly
        stride = max(1, len(sh) // 6)
        strided: list[str] = []
        for off in range(stride):
            strided.extend(sh[off::stride])
        groups["shard"] = strided

    ordered_keys = (["shard"] if "shard" in groups else []) + sorted(k for k in groups if k != "shard")
    out: list[str] = []
    max_len = max((len(groups[k]) for k in ordered_keys), default=0)
    for idx in range(max_len):
        for k in ordered_keys:
            if idx < len(groups[k]):
                out.append(groups[k][idx])
    return out


def _fetch_remote_corpus_version(corpus_repo: str, raw_tmp: Path) -> str:
    """Return compact version string for remote corpus_manifest.json, or '' if unavailable."""
    if not corpus_repo:
        return ""
    mp: Path | None = None
    try:
        mp = _hf_download_retry(
            corpus_repo,
            "corpus_manifest.json",
            repo_type="dataset",
            local_dir=str(raw_tmp / "_manifest_chk"),
        )
        data = json.loads(Path(mp).read_text(encoding="utf-8"))
        return f"{data.get('total_utts', 0)}:{data.get('shard_count', 0)}:{data.get('generated_at_utc', '')}"
    except Exception:
        return ""
    finally:
        if mp is not None:
            try:
                Path(mp).unlink(missing_ok=True)
            except Exception:
                pass


def build_datasets(
    cache_dir: Path,
    *,
    max_subak_shards: int = 8,
    max_ben10: int = 1500,
    max_cv: int = 1500,
    max_indictts: int = 2000,
    max_telecom: int = 12000,
    max_banglish: int = 5500,
    max_shrutilipi: int = 0,
    cv_repo: str = "fsicoli/common_voice_17_0",
    corpus_repo: str = "",
    pseudo_manifest: str = "",
    eval_n: int = 100,
    include_fleurs_train: bool = False,
    eval_only: bool = False,
    min_free_disk_gb: float = 12.0,
) -> dict[str, Any]:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi

    api = HfApi(token=_hf_write_token())
    effective_eval_only = bool(eval_only) or (
        not include_fleurs_train
        and all(
            int(x) <= 0
            for x in (max_subak_shards, max_ben10, max_cv, max_indictts, max_telecom, max_banglish, max_shrutilipi)
        )
    )
    raw_tmp = cache_dir / "_raw"
    audio_dir = (cache_dir / "eval_pcm") if effective_eval_only else (cache_dir / "pcm")

    build_args = {
        "max_subak_shards": int(max_subak_shards),
        "max_ben10": int(max_ben10),
        "max_cv": int(max_cv),
        "max_indictts": int(max_indictts),
        "max_telecom": int(max_telecom),
        "max_banglish": int(max_banglish),
        "max_shrutilipi": int(max_shrutilipi),
        "cv_repo": str(cv_repo),
        "corpus_repo": str(corpus_repo),
        "pseudo_manifest": str(pseudo_manifest),
        "eval_n": int(eval_n),
        "include_fleurs_train": bool(include_fleurs_train),
    }
    if effective_eval_only:
        build_args["eval_only"] = True
    manifest_path = (cache_dir / "eval_manifest.json") if effective_eval_only else (cache_dir / "manifest.json")
    required_evals = {"fleurs_bn_test", "subakko_bd_test", "subakko_noisy_5db", "ben10_dialect_test", "commonvoice_bn_test"}

    if effective_eval_only:
        for cand_mp in (cache_dir / "manifest.json", cache_dir / "eval_manifest.json"):
            if not cand_mp.is_file():
                continue
            try:
                cached_manifest = json.loads(cand_mp.read_text(encoding="utf-8"))
            except Exception:
                continue
            cached_eval = cached_manifest.get("eval") or {}
            cached_ba = cached_manifest.get("build_args") or {}
            try:
                cached_eval_n = int(cached_ba.get("eval_n", -1))
            except Exception:
                cached_eval_n = -1
            if required_evals <= set(cached_eval.keys()) and all(
                _spot_check_audio_paths((cached_eval.get(sp) or [])[: max(1, int(eval_n))])
                and (cached_eval_n >= int(eval_n) or len(cached_eval.get(sp) or []) >= int(eval_n))
                for sp in required_evals
            ):
                return {
                    "train": [],
                    "eval": {sp: list(cached_eval[sp])[:eval_n] for sp in sorted(required_evals)},
                    "build_args": build_args,
                }
    elif manifest_path.is_file():
        try:
            cached_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            cached_manifest = {}
        cached_eval = cached_manifest.get("eval") or {}
        cached_train = cached_manifest.get("train") or []
        cached_ba = cached_manifest.get("build_args") or {}
        try:
            cached_eval_n = int(cached_ba.get("eval_n", -1))
        except Exception:
            cached_eval_n = -1
        exact_match = cached_ba == build_args
        remote_ver = _fetch_remote_corpus_version(str(corpus_repo), raw_tmp) if corpus_repo else ""
        cached_ver = str(cached_manifest.get("corpus_version") or "")
        version_ok = (not remote_ver) or (cached_ver == remote_ver)
        packed_match = (
            bool(corpus_repo)
            and cached_ba.get("corpus_repo") == str(corpus_repo)
            and str(cached_ba.get("pseudo_manifest") or "") == str(pseudo_manifest)
            and cached_eval_n == int(eval_n)
            and (bool(cached_manifest.get("packed_corpus_loaded")) or len(cached_train) >= 200000)
            and version_ok
        )
        if (
            ((exact_match and (not corpus_repo or version_ok)) or packed_match)
            and required_evals <= set(cached_eval.keys())
            and all(_spot_check_audio_paths(cached_eval.get(sp)) for sp in required_evals)
            and _spot_check_audio_paths(cached_train)
        ):
            return cached_manifest

    # Cache miss: reset audio_dir cleanly so stale files never accumulate across runs on warm VMs
    raw_tmp.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(audio_dir, ignore_errors=True)
    audio_dir.mkdir(parents=True, exist_ok=True)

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
        clean_txt = unicodedata.normalize("NFC", str(text or "").strip()) if is_eval else canonicalize_bangla_target(text)
        norm = normalize_eval_text(clean_txt)
        if not norm or len(norm) < 2:
            return
        fp = audio_dir / f"u_{uid:07d}.npy"
        uid += 1
        _save_pcm16(fp, wav)
        dst.append({"path": str(fp), "text": clean_txt, "norm": norm, "dur": round(dur, 2), "source": source})
        if is_eval:
            held_texts.add(norm)
            held_texts.add(normalize_eval_text(canonicalize_bangla_target(clean_txt)))

    def _load_pseudo_rows(train_dst: list[dict[str, Any]]) -> int:
        if not pseudo_manifest:
            return 0
        if "::" in pseudo_manifest:
            p_repo, p_rel = pseudo_manifest.split("::", 1)
        else:
            p_repo, p_rel = pseudo_manifest, "pseudo/consensus_v1.parquet"
        added = 0
        lp_p: Path | None = None
        try:
            lp_p = _hf_download_retry(p_repo.strip(), p_rel.strip(), repo_type="dataset", local_dir=str(raw_tmp))
            ptbl = pq.read_table(lp_p)
            for prow in ptbl.to_pylist():
                wer_ag = prow.get("agreement_wer")
                if isinstance(wer_ag, (int, float)) and float(wer_ag) > 12.0:
                    continue
                ptxt = canonicalize_bangla_target(str(prow.get("text") or prow.get("transcription") or ""))
                pnorm = normalize_eval_text(ptxt)
                aud = prow.get("audio")
                raw_b = aud.get("bytes") if isinstance(aud, dict) else prow.get("audio_bytes")
                if not pnorm or len(pnorm) < 3 or pnorm in held_texts or not raw_b:
                    continue
                pwav, pdur = _decode_wav_bytes(raw_b, max_sec=29.5, drop_over_max=True)
                if pwav is not None:
                    _add_item(train_dst, pwav, ptxt, "pseudo", pdur, is_eval=False)
                    added += 1
            del ptbl
            pa.default_memory_pool().release_unused()
            gc.collect()
        except Exception as pe:
            print(f"[asr-v3] Pseudo manifest skip warning ({pseudo_manifest}): {pe}", flush=True)
        finally:
            if lp_p is not None:
                lp_p.unlink(missing_ok=True)
        if added > 0:
            print(f"[asr-v3] Pseudo consensus added={added} (total={len(train_dst)})", flush=True)
        return added

    # Fast path: load pre-packed clean-room 16kHz corpus shards from HF Hub
    if corpus_repo:
        try:
            cfiles = sorted(_hf_call_retry(api.list_repo_files, corpus_repo, repo_type="dataset", label=f"list {corpus_repo}"))
            eval_parquets = {Path(f).stem: f for f in cfiles if f.startswith("eval/") and f.endswith(".parquet")}
            train_parquets = [f for f in cfiles if f.startswith("train/") and f.endswith(".parquet")]

            def _load_packed_evals() -> None:
                for sp in sorted(required_evals):
                    epq = _hf_download_retry(corpus_repo, eval_parquets[sp], repo_type="dataset", local_dir=str(raw_tmp))
                    try:
                        etbl = pq.read_table(epq)
                        for row in etbl.to_pylist():
                            if len(eval_sets[sp]) >= eval_n:
                                break
                            txt = str(row.get("text") or "")
                            raw_b = row.get("audio_bytes") or ((row.get("audio") or {}).get("bytes") if isinstance(row.get("audio"), dict) else None)
                            if txt and raw_b:
                                wav, dur = _decode_wav_bytes(raw_b, max_sec=60.0, drop_over_max=False)
                                if wav is not None:
                                    _add_item(eval_sets[sp], wav, txt, sp, dur, is_eval=True)
                        del etbl
                    finally:
                        Path(epq).unlink(missing_ok=True)

            if effective_eval_only and required_evals <= set(eval_parquets.keys()):
                print(f"[asr-v3] Fast-loading eval-only splits from {corpus_repo}...", flush=True)
                _load_packed_evals()
                if all(len(eval_sets[sp]) > 0 for sp in required_evals):
                    manifest = {
                        "train": [],
                        "eval": eval_sets,
                        "build_args": build_args,
                        "packed_corpus_loaded": True,
                    }
                    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, allow_nan=False), encoding="utf-8")
                    return manifest
            elif (not effective_eval_only) and required_evals <= set(eval_parquets.keys()) and train_parquets:
                train_parquets = _interleave_train_parquets(train_parquets)
                remote_ver = _fetch_remote_corpus_version(corpus_repo, raw_tmp)
                print(f"[asr-v3] Fast-loading pre-packed corpus from {corpus_repo} ({len(train_parquets)} interleaved train shards)...", flush=True)
                _load_packed_evals()
                train_items: list[dict[str, Any]] = []
                min_free_bytes = int(max(0.0, float(min_free_disk_gb)) * 1e9)
                with ThreadPoolExecutor(max_workers=1) as dl_pool:
                    next_fut = dl_pool.submit(
                        _hf_download_retry,
                        corpus_repo,
                        train_parquets[0],
                        repo_type="dataset",
                        local_dir=str(raw_tmp),
                    )
                    try:
                        for si, _trel in enumerate(train_parquets, 1):
                            if next_fut is None:
                                break
                            cur_fut = next_fut
                            next_fut = None
                            tpq = cur_fut.result()
                            free_now = shutil.disk_usage(cache_dir).free
                            if min_free_bytes > 0 and free_now < min_free_bytes and train_items:
                                Path(tpq).unlink(missing_ok=True)
                                print(
                                    f"[asr-v3] Disk safety stop at shard {si - 1}/{len(train_parquets)} "
                                    f"(free={free_now / 1e9:.1f}GB, train={len(train_items)})",
                                    flush=True,
                                )
                                break
                            if si < len(train_parquets) and (min_free_bytes <= 0 or free_now >= min_free_bytes):
                                next_fut = dl_pool.submit(
                                    _hf_download_retry,
                                    corpus_repo,
                                    train_parquets[si],
                                    repo_type="dataset",
                                    local_dir=str(raw_tmp),
                                )
                            try:
                                ttbl = pq.read_table(tpq)
                                for row in ttbl.to_pylist():
                                    txt = canonicalize_bangla_target(str(row.get("text") or ""))
                                    norm = normalize_eval_text(txt)
                                    src = str(row.get("source") or "subakko")
                                    raw_b = row.get("audio_bytes") or ((row.get("audio") or {}).get("bytes") if isinstance(row.get("audio"), dict) else None)
                                    if not norm or len(norm) < 3 or norm in held_texts or not raw_b:
                                        continue
                                    raw_bytes = bytes(raw_b) if isinstance(raw_b, (bytes, bytearray, memoryview)) else None
                                    row_dur = row.get("dur")
                                    if (
                                        raw_bytes is not None
                                        and raw_bytes[:4] == b"fLaC"
                                        and isinstance(row_dur, (int, float))
                                        and not isinstance(row_dur, bool)
                                        and 0.8 <= float(row_dur) <= 29.5
                                    ):
                                        fp = audio_dir / f"u_{uid:07d}.flac"
                                        uid += 1
                                        fp.write_bytes(raw_bytes)
                                        train_items.append({
                                            "path": str(fp),
                                            "text": txt,
                                            "norm": norm,
                                            "dur": round(float(row_dur), 2),
                                            "source": src,
                                        })
                                    else:
                                        wav, dur = _decode_wav_bytes(raw_b, max_sec=29.5, drop_over_max=True)
                                        if wav is not None:
                                            _add_item(train_items, wav, txt, src, dur, is_eval=False)
                                del ttbl
                                pa.default_memory_pool().release_unused()
                                gc.collect()
                            finally:
                                Path(tpq).unlink(missing_ok=True)
                            if si % 10 == 0 or si == len(train_parquets):
                                print(f"[asr-v3] Packed shard {si}/{len(train_parquets)}: train={len(train_items)}", flush=True)
                            if min_free_bytes > 0 and train_items:
                                free_post = shutil.disk_usage(cache_dir).free
                                if free_post < min_free_bytes:
                                    print(
                                        f"[asr-v3] Disk safety stop at shard {si}/{len(train_parquets)} "
                                        f"(free={free_post / 1e9:.1f}GB, train={len(train_items)})",
                                        flush=True,
                                    )
                                    break
                    finally:
                        if next_fut is not None:
                            try:
                                leftover = next_fut.result()
                                if leftover is not None:
                                    Path(leftover).unlink(missing_ok=True)
                            except Exception:
                                pass
                _load_pseudo_rows(train_items)
                if train_items and all(len(eval_sets[sp]) > 0 for sp in required_evals):
                    manifest = {
                        "train": train_items,
                        "eval": eval_sets,
                        "build_args": build_args,
                        "packed_corpus_loaded": True,
                        "corpus_version": remote_ver,
                    }
                    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, allow_nan=False), encoding="utf-8")
                    return manifest
            else:
                print(f"[asr-v3] Corpus repo {corpus_repo} has no packed shards yet; falling back to direct loaders", flush=True)
        except Exception as ce:
            print(f"[asr-v3] Corpus fast-load warning ({corpus_repo}): {ce}; falling back to direct loaders", flush=True)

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
            wav, dur = _decode_wav_bytes(aud["bytes"], max_sec=60.0, drop_over_max=False)
            if wav is not None:
                _add_item(eval_sets["fleurs_bn_test"], wav, txt, "fleurs_bn_test", dur, is_eval=True)
        if len(eval_sets["fleurs_bn_test"]) >= eval_n:
            break
    del tbl
    fl_pq.unlink(missing_ok=True)
    print(f"[asr-v3] fleurs_bn_test: {len(eval_sets['fleurs_bn_test'])} utts", flush=True)

    # 2. SUBAK.KO test + noisy 5 dB telephony
    sub_files = sorted(f for f in _hf_call_retry(api.list_repo_files, "SUST-CSE-Speech/SUBAK.KO", repo_type="dataset", label="list SUBAK.KO") if f.startswith("data/") and f.endswith(".parquet"))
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
                wav, dur = _decode_wav_bytes(aud["bytes"], max_sec=60.0, drop_over_max=False)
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
        cv_repo_files = sorted(_hf_call_retry(api.list_repo_files, "fsicoli/common_voice_17_0", repo_type="dataset", label="list cv17"))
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
                                wav, dur = _decode_wav_bytes(fobj.read(), max_sec=60.0, drop_over_max=False)
                                if wav is not None:
                                    _add_item(eval_sets["commonvoice_bn_test"], wav, sent, "commonvoice_bn_test", dur, is_eval=True)
                finally:
                    tp.unlink(missing_ok=True)
        print(f"[asr-v3] commonvoice_bn_test: {len(eval_sets['commonvoice_bn_test'])} utts", flush=True)
    except Exception as e:
        print(f"[asr-v3] CommonVoice test skip warning: {e}", flush=True)

    train_items: list[dict[str, Any]] = []

    def _safe_add_train(wav, text: str, source: str, dur: float) -> bool:
        clean_txt = canonicalize_bangla_target(text)
        norm = normalize_eval_text(clean_txt)
        if not norm or norm in held_texts or len(norm) < 3:
            return False
        _add_item(train_items, wav, clean_txt, source, dur, is_eval=False)
        return True

    # 4. bengaliAI/Ben-10 regional BD dialects (held-out eval first, then train + valid)
    try:
        all_ben10_files = _hf_call_retry(api.list_repo_files, "bengaliAI/Ben-10", repo_type="dataset", label="list Ben-10")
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
                    wav, dur = _decode_wav_bytes(raw, max_sec=60.0 if len(eval_sets["ben10_dialect_test"]) < ben10_eval_n else 29.5, drop_over_max=False)
                    if wav is not None and len(eval_sets["ben10_dialect_test"]) < ben10_eval_n:
                        return (wav, pair[1], dur)
                    if wav is not None and dur <= 29.5:
                        return (wav, pair[1], dur)
                    return None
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
    if max_subak_shards > 0:
        for si, rel in enumerate([f for f in sub_files if "/train-" in f][:max_subak_shards], 1):
            lp = _hf_download_retry("SUST-CSE-Speech/SUBAK.KO", rel, repo_type="dataset", local_dir=str(raw_tmp))
            tbl = pq.read_table(lp)
            for row in tbl.to_pylist():
                if "yt" in str(row.get("file_path") or "").lower():
                    continue
                txt, aud = str(row.get("transcription") or row.get("text") or ""), row.get("audio")
                if txt and isinstance(aud, dict) and aud.get("bytes"):
                    wav, dur = _decode_wav_bytes(aud["bytes"], max_sec=29.5, drop_over_max=True)
                    if wav is not None:
                        _safe_add_train(wav, txt, "subakko", dur)
            del tbl
            lp.unlink(missing_ok=True)
            pa.default_memory_pool().release_unused()
            gc.collect()
            if si % 4 == 0 or si == max_subak_shards:
                print(f"[asr-v3] SUBAK.KO shard {si}/{max_subak_shards}: train={len(train_items)}", flush=True)

    # 6. SPRINGLab/IndicTTS_Bengali
    if max_indictts > 0:
        ind_files = sorted(f for f in _hf_call_retry(api.list_repo_files, "SPRINGLab/IndicTTS_Bengali", repo_type="dataset", label="list IndicTTS") if f.startswith("data/") and f.endswith(".parquet"))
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
                    wav, dur = _decode_wav_bytes(aud["bytes"], max_sec=29.5, drop_over_max=True)
                    if wav is not None and _safe_add_train(wav, str(txt_raw), "indictts", dur):
                        ind_added += 1
            del tbl
            lp.unlink(missing_ok=True)
        print(f"[asr-v3] IndicTTS added={ind_added} (total={len(train_items)})", flush=True)

    # 7. CommonVoice (17.0 or 22.0) bn train + dev + validated other (strictly deduped vs held_texts)
    if max_cv > 0:
        try:
            cv_added = 0
            train_cv_repo = str(cv_repo or "fsicoli/common_voice_17_0")
            train_cv_files = cv_repo_files if (train_cv_repo == "fsicoli/common_voice_17_0" and cv_repo_files) else sorted(_hf_call_retry(api.list_repo_files, train_cv_repo, repo_type="dataset", label=f"list {train_cv_repo}"))
            cv_splits = [("train", "train"), ("dev", "dev"), ("other", "validated")]
            for audio_split, tsv_name in cv_splits:
                if cv_added >= max_cv:
                    break
                tsv_p = _hf_download_retry(train_cv_repo, f"transcript/bn/{tsv_name}.tsv", repo_type="dataset", local_dir=str(raw_tmp))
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
                cv_tars = [f for f in train_cv_files if f.startswith(f"audio/bn/{audio_split}/") and f.endswith(".tar")]
                if audio_split == "other":
                    cv_tars = cv_tars[:30]
                for tar_rel in cv_tars:
                    if cv_added >= max_cv:
                        break
                    tp = _hf_download_retry(train_cv_repo, tar_rel, repo_type="dataset", local_dir=str(raw_tmp))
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
                                        wav, dur = _decode_wav_bytes(fobj.read(), max_sec=29.5, drop_over_max=True)
                                        if wav is not None and _safe_add_train(wav, cv_map[bn], "common_voice", dur):
                                            cv_added += 1
                    finally:
                        tp.unlink(missing_ok=True)
            print(f"[asr-v3] {train_cv_repo} bn train+dev+validated added={cv_added} (total={len(train_items)})", flush=True)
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
                        wav, dur = _decode_wav_bytes(aud["bytes"], max_sec=29.5, drop_over_max=True)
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
                    for wav, txt, dur in _iter_parquet_audio_rows(
                        tbl,
                        text_cols=("text", "transcription", "sentence"),
                        max_needed=(max_telecom - tel_added) + 64,
                        seed=20261217,
                        normalize_fn=normalize_eval_text,
                        seen_sigs=tel_seen_audio,
                        max_sec=29.5,
                    ):
                        if tel_added >= max_telecom:
                            break
                        if _safe_add_train(wav, txt, "telecom", dur):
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
            for wav, txt, dur in _iter_parquet_audio_rows(
                tbl,
                text_cols=("transcription", "text", "sentence"),
                max_needed=max_banglish + 64,
                seed=20261218,
                normalize_fn=normalize_eval_text,
                max_sec=29.5,
            ):
                if bng_added >= max_banglish:
                    break
                if _safe_add_train(wav, txt, "banglish", dur):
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

    # 11. Clean-room amithm3/shrutilipi Bengali parquet shards (~441h broadcast speech)
    if max_shrutilipi > 0:
        shr_added = 0
        try:
            shr_files = sorted(
                f for f in _hf_call_retry(api.list_repo_files, "amithm3/shrutilipi", repo_type="dataset", label="list shrutilipi")
                if f.startswith("data/bn/") and f.endswith(".parquet") and ("/train-" in f or "/validation-" in f)
            )
            for rel in shr_files:
                if shr_added >= max_shrutilipi:
                    break
                spq = _hf_download_retry("amithm3/shrutilipi", rel, repo_type="dataset", local_dir=str(raw_tmp))
                try:
                    tbl = pq.read_table(spq)
                    tcol = next((c for c in ("transcription", "text", "sentence") if c in tbl.column_names), "transcription")
                    for row in tbl.to_pylist():
                        if shr_added >= max_shrutilipi:
                            break
                        txt = str(row.get(tcol) or "").strip()
                        aud = row.get("audio")
                        raw_b = aud.get("bytes") if isinstance(aud, dict) else None
                        if txt and raw_b:
                            wav, dur = _decode_wav_bytes(raw_b, max_sec=29.5, drop_over_max=True)
                            if wav is not None and _safe_add_train(wav, txt, "shrutilipi", dur):
                                shr_added += 1
                    del tbl
                    pa.default_memory_pool().release_unused()
                    gc.collect()
                finally:
                    spq.unlink(missing_ok=True)
        except Exception as e:
            print(f"[asr-v3] Shrutilipi skip warning: {e}", flush=True)
        print(f"[asr-v3] Shrutilipi added={shr_added} (total={len(train_items)})", flush=True)

    # 12. Optional cross-architecture consensus pseudo-labeled clips
    if not effective_eval_only:
        _load_pseudo_rows(train_items)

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


def _model_decoder_layers(model: Any) -> int:
    """Read decoder layer count from plain or PEFT-wrapped Whisper models."""
    cfg = getattr(model, "config", None)
    val = getattr(cfg, "decoder_layers", None)
    if val is None:
        base_m = getattr(model, "base_model", None)
        if base_m is not None:
            inner = getattr(base_m, "model", None)
            val = getattr(getattr(inner, "config", None), "decoder_layers", None)
            if val is None:
                val = getattr(getattr(base_m, "config", None), "decoder_layers", None)
    try:
        return int(val or 0)
    except (TypeError, ValueError):
        return 0


def _length_sorted_order(wav_list: list[Any]) -> tuple[list[int], list[Any]]:
    """Return length-sorted indices and waveforms to minimize padded CPU eval steps."""
    order = sorted(range(len(wav_list)), key=lambda i: len(wav_list[i]))
    return order, [wav_list[i] for i in order]


def _effective_eval_beams(
    eval_beams: int,
    *,
    backend: str,
    is_final_eval: bool,
    decoder_layers: int = 0,
) -> int:
    """Use reduced beams on TPU CPU evals (beam=1/2 for >=20-layer decoders) and full width on GPU."""
    b = max(1, int(eval_beams))
    if str(backend).lower() == "tpu":
        if int(decoder_layers) >= 20:
            return min(2, b) if is_final_eval else 1
        if not is_final_eval:
            return min(2, b)
    return b


def _ema_step_decay(base_decay: float, step: int, *, resumed_step: int = 0) -> float:
    """Ramp EMA decay on fresh runs so early shadow weights do not stay anchored to base initialization."""
    base = float(base_decay)
    if int(resumed_step) > 0 or int(step) <= 0:
        return base
    return min(base, (1.0 + float(step)) / (10.0 + float(step)))


def _should_eval_ema(
    has_ema: bool,
    step: int,
    *,
    is_final_eval: bool,
    raw_eval_s: float,
    min_ema_step: int = 400,
    max_final_raw_eval_s: float = 1500.0,
    over_budget: bool = False,
) -> bool:
    """Decide whether to run a second 5-split EMA eval pass without blowing final-eval headroom."""
    if not has_ema or int(step) < int(min_ema_step):
        return False
    if (is_final_eval or over_budget) and float(raw_eval_s) > float(max_final_raw_eval_s):
        return False
    return True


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


def _effective_chunk_eval_sec(raw_sec: float) -> float:
    """Return 0 when disabled, otherwise clamp chunked eval windows to >= 29s."""
    val = float(raw_sec or 0.0)
    if val <= 0.0:
        return 0.0
    return max(29.0, val)


def _stitch_chunk_texts(chunks: list[str]) -> str:
    """Join overlapping window transcripts while deduplicating 1-to-5 word boundary overlaps."""
    out_words: list[str] = []
    for raw in chunks:
        words = [w for w in str(raw or "").strip().split() if w]
        if not words:
            continue
        if not out_words:
            out_words.extend(words)
            continue
        max_k = min(5, len(out_words), len(words))
        overlap = 0
        for k in range(max_k, 0, -1):
            if out_words[-k:] == words[:k]:
                overlap = k
                break
        out_words.extend(words[overlap:])
    return " ".join(out_words)


def _split_eval_windows(wav, *, sample_rate: int = 16000, max_sec: float = 29.0, overlap_sec: float = 0.35) -> list[Any]:
    """Split long eval audio at low-energy pause frames into overlapping windows <= max_sec."""
    max_len = int(max(3.0, max_sec) * sample_rate)
    if len(wav) <= max_len:
        return [wav]

    win_hop = max(1, int(0.08 * sample_rate))
    overlap = max(0, int(overlap_sec * sample_rate))
    search_back = int(1.4 * sample_rate)
    chunks: list[Any] = []
    pos = 0
    total = len(wav)
    np_mod: Any = None
    while pos < total:
        end = min(total, pos + max_len)
        if end < total:
            if (total - end) <= int(2.0 * sample_rate) and (total - pos) <= int(30.0 * sample_rate):
                end = total
            else:
                if np_mod is None:
                    try:
                        import numpy as _np

                        np_mod = _np
                    except ModuleNotFoundError:
                        np_mod = False
                search_lo = max(pos + int(3.0 * sample_rate), end - search_back)
                best_split = end
                best_energy = float("inf")
                for cand in range(search_lo, end - win_hop + 1, win_hop):
                    seg = wav[cand : cand + win_hop]
                    e = float(np_mod.mean(seg * seg)) if np_mod else (sum(float(v) * float(v) for v in seg) / max(1, len(seg)))
                    if e < best_energy:
                        best_energy = e
                        best_split = cand + win_hop // 2
                end = min(total, max(pos + int(2.0 * sample_rate), best_split))
        chunks.append(wav[pos:end])
        if end >= total:
            break
        pos = max(pos + sample_rate, end - overlap)
    return chunks


def _resolve_asr_device(torch_mod: Any) -> tuple[str, str, float, bool]:
    """Return (device_str, backend_str, vram_gb, use_bf16) preferring CUDA, then native torch_tpu, then CPU."""
    if torch_mod.cuda.is_available():
        cap_major = int(torch_mod.cuda.get_device_capability(0)[0])
        vram_gb = float(torch_mod.cuda.get_device_properties(0).total_memory / 1e9)
        return "cuda", "cuda", vram_gb, (cap_major >= 8)
    accel_mod = getattr(torch_mod, "accelerator", None)
    try:
        if accel_mod is not None and callable(getattr(accel_mod, "is_available", None)) and accel_mod.is_available():
            cur = str(accel_mod.current_accelerator() or "").lower()
            if cur == "tpu":
                mem_gb = 16.0
                try:
                    tpu_mod = getattr(torch_mod, "tpu", None)
                    if tpu_mod is not None and callable(getattr(tpu_mod, "get_device_properties", None)):
                        props = tpu_mod.get_device_properties()
                        total_mem = float(getattr(props, "total_memory", 0.0) or 0.0)
                        if total_mem > 0.0:
                            mem_gb = total_mem / 1e9
                except Exception:
                    pass
                return "tpu:0", "tpu", mem_gb, True
    except Exception:
        pass
    return "cpu", "cpu", 0.0, False


def _compute_asr_batch_config(
    base_model: str,
    vram_gb: float,
    full_finetune: bool,
    backend: str = "cuda",
) -> dict[str, Any]:
    """Choose VRAM- and backend-optimal Whisper train/eval batch sizes and gradient checkpointing."""
    bm = str(base_model or "").lower()
    is_small = "small" in bm
    is_large_v3 = ("large-v3" in bm) and ("turbo" not in bm)
    is_heavy = ("large" in bm) or ("medium" in bm)
    if str(backend).lower() == "tpu":
        if is_small:
            if full_finetune:
                return {"train_bs": 8, "grad_accum": 4, "eval_bs": 16, "use_grad_ckpt": True}
            return {"train_bs": 16, "grad_accum": 2, "eval_bs": 16, "use_grad_ckpt": False}
        if (full_finetune and is_heavy) or is_large_v3:
            tpu_bs = 4 if vram_gb >= 24.0 else 2
            return {"train_bs": tpu_bs, "grad_accum": max(1, 32 // tpu_bs), "eval_bs": 8, "use_grad_ckpt": True}
        tpu_bs = 8 if vram_gb >= 24.0 else 4
        return {"train_bs": tpu_bs, "grad_accum": max(1, 32 // tpu_bs), "eval_bs": 8, "use_grad_ckpt": True}
    if vram_gb >= 70.0:
        return {
            "train_bs": 32,
            "grad_accum": 1,
            "eval_bs": 32 if is_large_v3 else 48,
            "use_grad_ckpt": False,
        }
    if vram_gb >= 38.0:
        train_bs = 32 if is_small else (8 if (full_finetune and is_large_v3) else 16)
        return {
            "train_bs": train_bs,
            "grad_accum": max(1, 32 // train_bs),
            "eval_bs": 24 if is_large_v3 else 32,
            "use_grad_ckpt": bool(full_finetune and is_large_v3),
        }
    if vram_gb >= 22.0:
        if is_small and full_finetune:
            return {"train_bs": 8, "grad_accum": 4, "eval_bs": 20, "use_grad_ckpt": True}
        train_bs = 16 if is_small else (8 if full_finetune else 12)
        return {
            "train_bs": train_bs,
            "grad_accum": max(1, 32 // train_bs),
            "eval_bs": 12 if is_large_v3 else 20,
            "use_grad_ckpt": not is_small,
        }
    train_bs = 2 if (full_finetune and is_heavy) else 4
    return {
        "train_bs": train_bs,
        "grad_accum": max(1, 32 // train_bs),
        "eval_bs": 8 if is_large_v3 else 12,
        "use_grad_ckpt": True,
    }


def _sync_device(torch_mod: Any, backend: str) -> None:
    if backend == "tpu":
        accel_mod = getattr(torch_mod, "accelerator", None)
        if accel_mod is not None and callable(getattr(accel_mod, "synchronize", None)):
            try:
                accel_mod.synchronize()
            except Exception:
                pass


def _load_peft_model_safe(
    peft_model_cls: Any,
    base: Any,
    model_id: str | Path,
    *,
    is_trainable: bool = True,
) -> Any:
    """Load PEFT adapter weights onto CPU safely on TPU (avoids safetensors `device='tpu'` error)."""
    patches: list[tuple[Any, str, Any]] = []

    def _wrap_safe_load(orig_fn: Any):
        def _wrapped(filename: Any, device: Any = "cpu", *args: Any, **kwargs: Any) -> Any:
            if str(device).lower().startswith("tpu"):
                device = "cpu"
            return orig_fn(filename, device=device, *args, **kwargs)

        return _wrapped

    for mod_name, attr_name in (
        ("safetensors.torch", "load_file"),
        ("peft.utils.save_and_load", "safe_load_file"),
    ):
        try:
            mod = __import__(mod_name, fromlist=[attr_name])
            orig = getattr(mod, attr_name, None)
            if callable(orig):
                setattr(mod, attr_name, _wrap_safe_load(orig))
                patches.append((mod, attr_name, orig))
        except Exception:
            continue

    try:
        try:
            return peft_model_cls.from_pretrained(
                base,
                str(model_id),
                is_trainable=is_trainable,
                torch_device="cpu",
            )
        except TypeError as exc:
            if "torch_device" not in str(exc):
                raise
            return peft_model_cls.from_pretrained(
                base,
                str(model_id),
                is_trainable=is_trainable,
            )
    finally:
        for mod, attr_name, orig in reversed(patches):
            setattr(mod, attr_name, orig)


def _should_upload_asr_checkpoint(
    *,
    cur_comp_wer: float,
    remote_best_comp_wer: float | None,
    resumed_from_hf: bool,
    fresh: bool,
) -> bool:
    """Block a failed-resume fresh fallback from overwriting a stronger remote HF checkpoint."""
    if fresh or resumed_from_hf or remote_best_comp_wer is None:
        return True
    return float(cur_comp_wer) < float(remote_best_comp_wer)


def _ensure_tied_weights(model: Any) -> None:
    """Re-tie shared embeddings and LM head after device/dtype moves or EMA swaps (torch_tpu breaks sharing on .to())."""
    base_m = getattr(model, "base_model", None)
    inner = getattr(base_m, "model", base_m) if base_m is not None else model
    get_in = getattr(inner, "get_input_embeddings", None)
    get_out = getattr(inner, "get_output_embeddings", None)
    if callable(get_in) and callable(get_out):
        try:
            in_emb = get_in()
            out_emb = get_out()
        except (NotImplementedError, AttributeError):
            in_emb = None
            out_emb = None
        is_mts = any(
            hasattr(emb, "modules_to_save") or hasattr(emb, "original_module")
            for emb in (in_emb, out_emb)
            if emb is not None
        )
        if is_mts:
            if bool(getattr(getattr(inner, "config", None), "tie_word_embeddings", True)) and in_emb is not None and out_emb is not None:
                in_orig = getattr(in_emb, "original_module", in_emb)
                out_orig = getattr(out_emb, "original_module", out_emb)
                if hasattr(in_orig, "weight") and hasattr(out_orig, "weight"):
                    out_orig.weight = in_orig.weight
                in_mts = getattr(in_emb, "modules_to_save", None)
                out_mts = getattr(out_emb, "modules_to_save", None)
                if in_mts is not None and out_mts is not None and hasattr(in_mts, "keys") and hasattr(out_mts, "keys"):
                    for k in list(out_mts.keys()):
                        if k in in_mts and hasattr(in_mts[k], "weight") and hasattr(out_mts[k], "weight"):
                            out_mts[k].weight = in_mts[k].weight
            return
    tie_fn = getattr(model, "tie_weights", None)
    if callable(tie_fn):
        try:
            tie_fn()
        except (KeyError, NotImplementedError):
            pass
    if base_m is not None:
        base_tie = getattr(base_m, "tie_weights", None)
        if callable(base_tie):
            try:
                base_tie()
            except (KeyError, NotImplementedError):
                pass


def _save_model_safely(model: Any, processor: Any, save_dir: Path, backend: str, torch_mod: Any) -> None:
    shutil.rmtree(save_dir, ignore_errors=True)
    save_dir.mkdir(parents=True, exist_ok=True)
    if backend == "tpu":
        _sync_device(torch_mod, backend)
        _ensure_tied_weights(model)
        try:
            seen_cpu: dict[tuple[Any, tuple[int, ...], str], Any] = {}
            cpu_sd: dict[str, Any] = {}
            for k, v in model.state_dict().items():
                key_t = None
                if hasattr(v, "data_ptr") and hasattr(v, "shape") and hasattr(v, "dtype"):
                    try:
                        ptr = v.data_ptr()
                        if ptr:
                            key_t = (ptr, tuple(int(d) for d in v.shape), str(v.dtype))
                    except Exception:
                        key_t = None
                if key_t is not None and key_t in seen_cpu:
                    cpu_sd[k] = seen_cpu[key_t]
                else:
                    t_cpu = v.detach().cpu().contiguous()
                    if key_t is not None:
                        seen_cpu[key_t] = t_cpu
                    cpu_sd[k] = t_cpu
            if (
                not hasattr(model, "peft_config")
                and getattr(getattr(model, "config", None), "tie_word_embeddings", True)
                and "model.decoder.embed_tokens.weight" in cpu_sd
                and "proj_out.weight" in cpu_sd
            ):
                cpu_sd["proj_out.weight"] = cpu_sd["model.decoder.embed_tokens.weight"]
            model.save_pretrained(save_dir, state_dict=cpu_sd)
        except TypeError:
            model.save_pretrained(save_dir)
    else:
        model.save_pretrained(save_dir)
    processor.save_pretrained(save_dir)


def _should_use_cuda_amp(*, backend: str, use_bf16: bool, full_finetune: bool) -> bool:
    """Use CUDA autocast on bf16 GPUs or LoRA; keep fp16-only GPUs (T4) in fp32 for full-FT stability."""
    if str(backend).lower() != "cuda":
        return False
    return bool(use_bf16 or not full_finetune)


def _effective_model_dropout(
    requested_dropout: float,
    *,
    resumed_step: int,
    full_finetune: bool,
) -> dict[str, float]:
    """Return safe Whisper dropout rates without shocking converged full-FT resumes or enabling attn/act dropout."""
    req = min(0.3, max(0.0, float(requested_dropout)))
    if full_finetune and int(resumed_step) >= 1000:
        return {"dropout": 0.0, "attention_dropout": 0.0, "activation_dropout": 0.0}
    return {"dropout": min(0.05, req), "attention_dropout": 0.0, "activation_dropout": 0.0}


def _apply_model_dropout(
    model: Any,
    *,
    dropout: float,
    attention_dropout: float = 0.0,
    activation_dropout: float = 0.0,
) -> int:
    """Sync Whisper config and live float dropout attributes without touching PEFT nn.Dropout/lora_dropout."""
    base_m = getattr(model, "base_model", None)
    inner = getattr(base_m, "model", None) if base_m is not None else None
    for cfg_obj in (
        getattr(model, "config", None),
        getattr(base_m, "config", None),
        getattr(inner, "config", None),
    ):
        if cfg_obj is not None:
            if hasattr(cfg_obj, "dropout"):
                setattr(cfg_obj, "dropout", float(dropout))
            if hasattr(cfg_obj, "attention_dropout"):
                setattr(cfg_obj, "attention_dropout", float(attention_dropout))
            if hasattr(cfg_obj, "activation_dropout"):
                setattr(cfg_obj, "activation_dropout", float(activation_dropout))
    updated = 0
    mods_fn = getattr(model, "modules", None)
    if callable(mods_fn):
        for mod in mods_fn():
            is_attn = "attention" in type(mod).__name__.lower()
            cur_drop = getattr(mod, "dropout", None)
            if isinstance(cur_drop, float):
                setattr(mod, "dropout", float(attention_dropout if is_attn else dropout))
                updated += 1
            cur_attn = getattr(mod, "attention_dropout", None)
            if isinstance(cur_attn, float):
                setattr(mod, "attention_dropout", float(attention_dropout))
                updated += 1
            cur_act = getattr(mod, "activation_dropout", None)
            if isinstance(cur_act, float):
                setattr(mod, "activation_dropout", float(activation_dropout))
                updated += 1
    return updated


def _configure_backend_precision(torch_mod: Any, backend: str) -> None:
    """Configure matmul/backend precision safely for TPU (medium) vs CUDA (high/TF32)."""
    try:
        if str(backend).lower() == "tpu":
            if hasattr(torch_mod, "set_float32_matmul_precision"):
                torch_mod.set_float32_matmul_precision("medium")
            return
        if hasattr(torch_mod.backends, "cuda") and hasattr(torch_mod.backends.cuda, "matmul"):
            torch_mod.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch_mod.backends, "cudnn"):
            torch_mod.backends.cudnn.benchmark = True
        if hasattr(torch_mod, "set_float32_matmul_precision"):
            torch_mod.set_float32_matmul_precision("high")
    except Exception:
        pass


def _should_run_initial_eval(
    skip_initial_eval: bool,
    *,
    resumed_step: int,
    resumed_from_hf: bool,
    branched_from_root: bool,
    history_len: int,
    backend: str,
) -> bool:
    """Skip slow step-0 zero-shot baseline eval on TPU (already benchmarked in V3-SOTA-BENCH-02)."""
    if (
        str(backend).lower() == "tpu"
        and int(resumed_step) == 0
        and not resumed_from_hf
        and not branched_from_root
    ):
        return False
    return (not (skip_initial_eval and int(resumed_step) > 0)) or (int(history_len) == 0)


def _build_cpu_eval_whisper(model: Any, torch_mod: Any) -> Any:
    """Build an isolated CPU FP32 Whisper eval copy without mutating TPU model/optimizer state."""
    import copy
    from transformers import WhisperForConditionalGeneration

    cpu_sd = {
        k: v.detach().cpu().to(dtype=torch_mod.float32)
        for k, v in model.state_dict().items()
    }
    if hasattr(model, "peft_config") and hasattr(model, "base_model"):
        from peft import get_peft_model

        base_cpu = WhisperForConditionalGeneration(model.base_model.model.config)
        wrapped = get_peft_model(base_cpu, copy.deepcopy(model.peft_config["default"]))
        wrapped.load_state_dict(cpu_sd, strict=True)
        cpu_eval = wrapped.merge_and_unload()
    else:
        cpu_eval = WhisperForConditionalGeneration(model.config)
        cpu_eval.load_state_dict(cpu_sd, strict=True)
    if getattr(model, "generation_config", None) is not None:
        cpu_eval.generation_config = copy.deepcopy(model.generation_config)
    cpu_eval.config.use_cache = True
    cpu_eval.eval()
    return cpu_eval


def evaluate_model(
    model,
    processor,
    eval_sets: dict[str, list[dict[str, Any]]],
    *,
    device: str,
    dtype,
    batch_size: int = 8,
    eval_beams: int = 1,
    chunk_eval_sec: float = 0.0,
    length_penalty: float = 1.0,
    repetition_penalty: float = 1.0,
) -> dict[str, dict[str, float]]:
    import contextlib
    import types
    import jiwer
    import torch

    model.eval()
    dev_s = str(device).lower()
    is_cuda = dev_s.startswith("cuda")
    is_tpu = dev_s.startswith("tpu")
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
    # Never set small no_repeat_ngram_size on Whisper Bengali: UTF-8 byte-BPE uses 3 tokens/char
    # (0xE0 0xA6/0xA7 XX), so 4-gram blocking bans valid recurring Bengali characters and spikes WER to ~84%.
    extra_gen: dict[str, Any] = {}
    if float(length_penalty) != 1.0:
        extra_gen["length_penalty"] = float(length_penalty)
    if float(repetition_penalty) != 1.0:
        extra_gen["repetition_penalty"] = float(repetition_penalty)
    cpu_eval = None
    bmo_cls: Any = None
    if is_tpu:
        _sync_device(torch, "tpu")
        cpu_eval = _build_cpu_eval_whisper(model, torch)
        try:
            from transformers.modeling_outputs import BaseModelOutput as _BMO

            bmo_cls = _BMO
        except Exception:
            bmo_cls = lambda last_hidden_state: types.SimpleNamespace(last_hidden_state=last_hidden_state)

    def _infer_windows(wav_list: list[Any], *, split_name: str = "", progress_sec: float = 180.0) -> list[str]:
        out_texts: list[str] = []
        last_log = time.monotonic()
        total_n = len(wav_list)
        idx0 = 0
        cur_bs = max(1, int(batch_size))
        sort_order: list[int] | None = None
        work_wavs = wav_list
        if is_tpu and cpu_eval is not None:
            if _model_decoder_layers(cpu_eval) >= 20:
                cur_bs = min(cur_bs, 4)
            if len(wav_list) > 1:
                sort_order, work_wavs = _length_sorted_order(wav_list)
        while idx0 < total_n:
            wbatch = work_wavs[idx0 : idx0 + cur_bs]
            feats_cpu = processor.feature_extractor(wbatch, sampling_rate=16000, return_tensors="pt").input_features
            if is_tpu and cpu_eval is not None:
                real_b = int(feats_cpu.shape[0])
                if real_b < cur_bs:
                    pad_zeros = torch.zeros((cur_bs - real_b, *feats_cpu.shape[1:]), dtype=feats_cpu.dtype)
                    feats_pad = torch.cat([feats_cpu, pad_zeros], dim=0)
                else:
                    feats_pad = feats_cpu
                feats_tpu = feats_pad.to(device=device, dtype=feat_dtype)
                ac_ctx = autocast_fn("tpu", dtype=dtype, enabled=True) if autocast_fn is not None else contextlib.nullcontext()
                with torch.inference_mode(), ac_ctx:
                    enc_raw = model.get_encoder()(feats_tpu)
                    enc_hid = getattr(enc_raw, "last_hidden_state", enc_raw[0] if isinstance(enc_raw, (tuple, list)) else enc_raw)
                    enc_cpu = enc_hid[:real_b].detach().cpu().float()
                enc_out = bmo_cls(last_hidden_state=enc_cpu)
                try:
                    with torch.inference_mode():
                        gen = cpu_eval.generate(
                            encoder_outputs=enc_out,
                            language="bn",
                            task="transcribe",
                            max_new_tokens=320,
                            num_beams=beams,
                            **extra_gen,
                        )
                except (TypeError, ValueError):
                    with torch.inference_mode():
                        gen = cpu_eval.generate(
                            input_features=feats_cpu.float(),
                            language="bn",
                            task="transcribe",
                            max_new_tokens=320,
                            num_beams=beams,
                            **extra_gen,
                        )
            else:
                feats = feats_cpu.to(device=device, dtype=feat_dtype)
                if is_cuda and autocast_fn is not None:
                    ac_ctx = autocast_fn("cuda", dtype=dtype, enabled=True)
                else:
                    ac_ctx = contextlib.nullcontext()
                try:
                    with torch.inference_mode(), ac_ctx:
                        gen = model.generate(
                            input_features=feats,
                            language="bn",
                            task="transcribe",
                            max_new_tokens=440,
                            num_beams=beams,
                            **extra_gen,
                        )
                except RuntimeError as oom_exc:
                    oom_cls = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", ())
                    is_oom = (isinstance(oom_exc, oom_cls) if oom_cls else False) or ("out of memory" in str(oom_exc).lower())
                    if is_oom and cur_bs > 1:
                        if is_cuda:
                            torch.cuda.empty_cache()
                        cur_bs = max(1, cur_bs // 2)
                        print(f"[asr-v3] Eval OOM; reducing eval batch_size -> {cur_bs}", flush=True)
                        continue
                    raise
            out_texts.extend(processor.batch_decode(gen, skip_special_tokens=True))
            idx0 += len(wbatch)
            if split_name and total_n > cur_bs and idx0 < total_n:
                now_m = time.monotonic()
                if now_m - last_log >= progress_sec:
                    print(f"[asr-v3]   eval {split_name}: {idx0}/{total_n} windows...", flush=True)
                    last_log = now_m
        if sort_order is not None:
            restored = [""] * len(out_texts)
            for orig_i, txt in zip(sort_order, out_texts):
                restored[orig_i] = txt
            return restored
        return out_texts

    results: dict[str, dict[str, float]] = {}
    try:
        for name, items in eval_sets.items():
            refs, hyps = [], []
            if chunk_eval_sec > 0.0:
                flat_wavs: list[Any] = []
                spans: list[tuple[int, int]] = []
                for it in items:
                    wav = _load_pcm16(Path(it["path"]))
                    wins = _split_eval_windows(wav, max_sec=chunk_eval_sec, overlap_sec=0.35)
                    start_i = len(flat_wavs)
                    flat_wavs.extend(wins)
                    spans.append((start_i, len(flat_wavs)))
                win_texts = _infer_windows(flat_wavs, split_name=name) if flat_wavs else []
                for it, (s_i, e_i) in zip(items, spans):
                    hyp = _stitch_chunk_texts(win_texts[s_i:e_i])
                    refs.append(it["norm"])
                    hyps.append(normalize_eval_text(hyp) or "<empty>")
            else:
                last_log = time.monotonic()
                total_items = len(items)
                for i in range(0, total_items, batch_size):
                    batch = items[i : i + batch_size]
                    wavs = [_load_pcm16(Path(it["path"])) for it in batch]
                    texts = _infer_windows(wavs)
                    for it, hyp in zip(batch, texts):
                        refs.append(it["norm"])
                        hyps.append(normalize_eval_text(hyp) or "<empty>")
                    done_n = min(total_items, i + len(batch))
                    if total_items > batch_size and done_n < total_items:
                        now_m = time.monotonic()
                        if now_m - last_log >= 180.0:
                            print(f"[asr-v3]   eval {name}: {done_n}/{total_items} clips...", flush=True)
                            last_log = now_m
            if not refs:
                results[name] = {"wer_pct": 100.0, "cer_pct": 100.0, "canonical_wer_pct": 100.0, "n": 0}
                continue
            wer = float(jiwer.wer(refs, hyps)) * 100.0
            cer = float(jiwer.cer(refs, hyps)) * 100.0
            can_refs = [normalize_eval_text(canonicalize_bangla_target(r)) or r for r in refs]
            can_hyps = [normalize_eval_text(canonicalize_bangla_target(h)) or "<empty>" for h in hyps]
            can_wer = float(jiwer.wer(can_refs, can_hyps)) * 100.0
            results[name] = {
                "wer_pct": round(wer, 2),
                "cer_pct": round(cer, 2),
                "canonical_wer_pct": round(can_wer, 2),
                "n": len(refs),
            }
            print(f"[asr-v3]   eval {name}: wer={wer:.2f}% cer={cer:.2f}% (n={len(refs)})", flush=True)
    finally:
        if cpu_eval is not None:
            del cpu_eval
            gc.collect()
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
    p.add_argument("--max-shrutilipi", type=int, default=0, help="Max Bengali utterances from amithm3/shrutilipi when direct-loading.")
    p.add_argument("--cv-repo", default="fsicoli/common_voice_17_0", help="CommonVoice dataset repo for training splits.")
    p.add_argument("--corpus-repo", default="", help="Optional pre-packed HF dataset repo (e.g. muhib-karim/shobdo-v3-asr-corpus).")
    p.add_argument("--pseudo-manifest", default="", help="Optional repo[::rel_path] for consensus pseudo-labeled clips.")
    p.add_argument("--eval-n", type=int, default=100)
    p.add_argument("--fresh", action="store_true", help="Skip downloading/resuming from HF repo")
    p.add_argument("--lora-r", type=int, default=0, help="LoRA rank (0 = auto 64/48/32 by VRAM)")
    p.add_argument("--lora-train-embeddings", action="store_true", help="Train decoder embed_tokens and proj_out alongside LoRA adapters.")
    p.add_argument("--lr", type=float, default=0.0, help="Learning rate (0.0 = auto 1.5e-4 resume / 3e-4 fresh)")
    p.add_argument("--skip-initial-eval", action="store_true", help="Skip initial eval when resumed_step > 0")
    p.add_argument("--hf-subdir", default="", help="Optional subdirectory inside HF repo (e.g. challengers/asr_r64)")
    p.add_argument("--no-hf-upload", action="store_true", help="Disable uploading checkpoints and metrics to HF")
    p.add_argument("--include-fleurs-train", action="store_true", help="Include google/fleurs bn_in train+validation in training (zero-leakage vs held_texts).")
    p.add_argument("--source-balanced", action="store_true", help="Sample batches balanced across SUBAK.KO, Ben-10 dialects, CommonVoice, IndicTTS, Shrutilipi, and FLEURS.")
    p.add_argument("--full-finetune", action="store_true", help="Full model fine-tuning (recommended for whisper-small mobile dictation) instead of LoRA.")
    p.add_argument("--noise-prob", type=float, default=0.25, help="Probability of heavy 300-3400Hz telephony noise augmentation per sample.")
    p.add_argument("--speed-perturb-prob", type=float, default=0.25, help="Probability of 0.9x/1.1x speed perturbation during training.")
    p.add_argument("--pack-audio-prob", type=float, default=0.0, help="Probability of packing 2-3 short clips into a 30s window.")
    p.add_argument("--ema-decay", type=float, default=0.0, help="Optional EMA decay (e.g. 0.999) for trainable parameters.")
    p.add_argument("--chunk-eval-sec", type=float, default=0.0, help="Window long eval audio above N seconds at pauses (0 disables).")
    p.add_argument("--eval-beams", type=int, default=1, help="Beam width for Whisper evaluation decoding.")
    p.add_argument("--label-smoothing", type=float, default=0.0, help="Optional token cross-entropy label smoothing (0.0 disables).")
    p.add_argument("--specaug-prob", type=float, default=0.40, help="Probability of SpecAugment mel masking (>0.45 applies 2 masks).")
    p.add_argument("--model-dropout", type=float, default=0.0, help="Whisper dropout / attention_dropout for long Full-FT regularization.")
    p.add_argument("--length-penalty", type=float, default=1.0, help="Beam-search length penalty during eval generation.")
    p.add_argument("--repetition-penalty", type=float, default=1.0, help="Beam-search repetition penalty during eval generation.")
    p.add_argument("--source-weights", default="", help="Optional comma-separated source sampling weights (e.g. ben10=0.40,subakko=0.30).")
    p.add_argument("--warm-start-root", action="store_true", help="When --hf-subdir has no checkpoint yet, branch from HF repo root incumbent.")
    args = p.parse_args()
    effective_chunk_eval_sec = _effective_chunk_eval_sec(args.chunk_eval_sec)
    if args.chunk_eval_sec > 0.0 and effective_chunk_eval_sec != float(args.chunk_eval_sec):
        print(
            f"[asr-v3] Clamping --chunk-eval-sec {args.chunk_eval_sec} -> {effective_chunk_eval_sec}s (Whisper native 30s window)",
            flush=True,
        )

    _ensure_deps(full_finetune=args.full_finetune)
    import torch
    from huggingface_hub import HfApi
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import WhisperForConditionalGeneration, WhisperProcessor, get_cosine_schedule_with_warmup

    t_start = time.monotonic()
    device, backend, vram_gb, use_bf16 = _resolve_asr_device(torch)
    _configure_backend_precision(torch, backend)
    is_cuda = backend == "cuda"
    is_tpu = backend == "tpu"
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if is_cuda else torch.float32)
    bcfg = _compute_asr_batch_config(args.base_model, vram_gb, args.full_finetune, backend=backend)
    bs = int(bcfg["train_bs"])
    grad_accum = int(bcfg["grad_accum"])
    eval_bs = int(bcfg["eval_bs"])
    use_grad_ckpt = bool(bcfg["use_grad_ckpt"])
    lora_r = 0 if args.full_finetune else (args.lora_r if args.lora_r > 0 else (64 if vram_gb >= 38 else (48 if vram_gb >= 22 else 32)))
    print(
        f"[asr-v3] device={device} backend={backend} vram={vram_gb:.1f}GB dtype={dtype} "
        f"bs={bs} grad_accum={grad_accum} eval_bs={eval_bs} grad_ckpt={use_grad_ckpt} "
        f"mode={'full_finetune' if args.full_finetune else f'lora_r={lora_r}'}",
        flush=True,
    )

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
        max_shrutilipi=args.max_shrutilipi,
        cv_repo=args.cv_repo,
        corpus_repo=args.corpus_repo,
        pseudo_manifest=args.pseudo_manifest,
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
    remote_best_comp_wer: float | None = None
    model = None
    processor = None

    def _load_whisper_model(src: str, model_dtype):
        try:
            return WhisperForConditionalGeneration.from_pretrained(src, torch_dtype=model_dtype, attn_implementation="sdpa")
        except Exception:
            return WhisperForConditionalGeneration.from_pretrained(src, torch_dtype=model_dtype)

    if args.full_finetune:
        if not args.fresh:
            try:
                _rogue_full_ft_files = ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin", "chat_template.jinja")
                rfiles = set(_hf_call_retry(api.list_repo_files, args.hf_repo, label=f"list {args.hf_repo}"))
                has_full_ckpt = (
                    f"{prefix}config.json" in rfiles
                    and (f"{prefix}model.safetensors" in rfiles or f"{prefix}pytorch_model.bin" in rfiles)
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
                        else [f for f in rfiles if "/" not in f and not f.endswith(".md") and f not in _rogue_full_ft_files]
                    )
                    snap = _hf_call_retry(
                        snapshot_download,
                        args.hf_repo,
                        local_dir=str(resume_root),
                        allow_patterns=allow_patterns,
                        ignore_patterns=list(_rogue_full_ft_files),
                        token=hf_tok,
                        label=f"snapshot {args.hf_repo}",
                    )
                    snap_dir = (Path(snap) / subdir) if (has_full_ckpt and subdir) else Path(snap)
                    for fn in _rogue_full_ft_files:
                        fp = snap_dir / fn
                        if fp.is_file():
                            fp.unlink()
                    proc_src = str(snap_dir) if (snap_dir / "preprocessor_config.json").is_file() else args.base_model
                    processor = WhisperProcessor.from_pretrained(proc_src, language="bn", task="transcribe")
                    model = _load_whisper_model(str(snap_dir), torch.float32)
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
            model = _load_whisper_model(args.base_model, torch.float32)
        model.generation_config.language = "bn"
        model.generation_config.task = "transcribe"
        model.generation_config.forced_decoder_ids = None
        for p_ in model.parameters():
            p_.requires_grad = True
    else:
        processor = WhisperProcessor.from_pretrained(args.base_model, language="bn", task="transcribe")
        base = _load_whisper_model(args.base_model, dtype)
        base.generation_config.language = "bn"
        base.generation_config.task = "transcribe"
        base.generation_config.forced_decoder_ids = None

        if not args.fresh:
            try:
                rfiles = set(_hf_call_retry(api.list_repo_files, args.hf_repo, label=f"list {args.hf_repo}"))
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
                    snap = _hf_call_retry(
                        snapshot_download,
                        args.hf_repo,
                        local_dir=str(resume_root),
                        allow_patterns=allow_patterns,
                        token=hf_tok,
                        label=f"snapshot {args.hf_repo}",
                    )
                    snap_dir = (Path(snap) / subdir) if (has_sub_lora and subdir) else Path(snap)
                    model = _load_peft_model_safe(PeftModel, base, snap_dir, is_trainable=True)
                    peft_cfg = getattr(model, "peft_config", None) or {}
                    def_cfg = peft_cfg.get("default")
                    root_r = getattr(def_cfg, "r", None) if def_cfg is not None else None
                    root_mts = set(getattr(def_cfg, "modules_to_save", None) or []) if def_cfg is not None else set()
                    if has_sub_lora:
                        if root_r:
                            lora_r = int(root_r)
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
                    elif (
                        has_root_lora
                        and (
                            (args.lora_r > 0 and root_r is not None and int(args.lora_r) != int(root_r))
                            or (args.lora_train_embeddings and "embed_tokens" not in root_mts)
                        )
                    ):
                        base = model.merge_and_unload()
                        model = None
                        branched_from_root = True
                        lora_r = int(args.lora_r) if args.lora_r > 0 else int(root_r or lora_r)
                        print(
                            f"[asr-v3] Merged root LoRA into base for challenger upgrade "
                            f"(lora_r={lora_r}, train_embeddings={args.lora_train_embeddings})",
                            flush=True,
                        )
                    else:
                        if root_r:
                            lora_r = int(root_r)
                        branched_from_root = True
                        print(
                            f"[asr-v3] Warm-started LoRA challenger {subdir} from {args.hf_repo} root (r={lora_r})",
                            flush=True,
                        )
            except Exception as e:
                if hasattr(base, "peft_config"):
                    base = _load_whisper_model(args.base_model, dtype)
                model = None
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
                try:
                    if "ensure_weight_tying" in inspect.signature(LoraConfig.__init__).parameters:
                        lcfg_kw["ensure_weight_tying"] = True
                except Exception:
                    pass
            lcfg = LoraConfig(**lcfg_kw)
            model = get_peft_model(base, lcfg)

    eff_drop = _effective_model_dropout(
        float(args.model_dropout),
        resumed_step=resumed_step,
        full_finetune=bool(args.full_finetune),
    )
    n_drop_mods = _apply_model_dropout(model, **eff_drop)
    print(
        f"[asr-v3] Applied model dropout={eff_drop['dropout']:.3f} "
        f"attn={eff_drop['attention_dropout']:.3f} act={eff_drop['activation_dropout']:.3f} "
        f"(requested={float(args.model_dropout):.3f}, updated_attrs={n_drop_mods})",
        flush=True,
    )

    model.to(device)
    if is_tpu and args.full_finetune:
        model.to(dtype=torch.bfloat16)
    elif not is_tpu:
        for p_ in model.parameters():
            if p_.requires_grad and p_.dtype != torch.float32:
                p_.data = p_.data.float()
    else:
        for p_ in model.parameters():
            if p_.requires_grad and p_.dtype != torch.bfloat16:
                p_.data = p_.data.to(torch.bfloat16)
    _ensure_tied_weights(model)
    if use_grad_ckpt:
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
        skip_remote: bool = False,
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
        if skip_remote:
            print(f"[asr-v3] Saved metrics locally (skip_remote) at step={step}", flush=True)
            return
        if not upload_weights:
            if args.no_hf_upload:
                print(f"[asr-v3] Saved metrics locally (--no-hf-upload) at step={step}", flush=True)
                return
            metrics_repo_path = f"{subdir}/eval_metrics.json" if subdir else "eval_metrics.json"
            _hf_call_retry(
                api.upload_file,
                path_or_fileobj=str(metrics_fp),
                path_in_repo=metrics_repo_path,
                repo_id=args.hf_repo,
                commit_message=f"shobdo-v3-asr step {step} metrics",
                label=f"upload_file {metrics_repo_path}",
            )
            print(f"[asr-v3] Pushed metrics to {args.hf_repo}/{metrics_repo_path} at step={step}", flush=True)
            return
        save_dir = ckpt_dir / "latest"
        _save_model_safely(model, processor, save_dir, backend, torch)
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
        _hf_call_retry(api.upload_folder, label=f"upload_folder {args.hf_repo}", **upload_kw)
        print(f"[asr-v3] Pushed checkpoint + metrics to {args.hf_repo} ({subdir or 'root'}) at step={step}", flush=True)

    if not args.fresh and not resumed_from_hf and not args.no_hf_upload:
        try:
            from huggingface_hub import hf_hub_download

            m_rel = f"{prefix}eval_metrics.json"
            m_dl = hf_hub_download(args.hf_repo, m_rel, token=hf_tok, local_dir=str(ckpt_dir / "_remote_check"))
            rem_d = json.loads(Path(m_dl).read_text(encoding="utf-8"))
            rb = rem_d.get("best_composite_wer_pct")
            if isinstance(rb, (int, float)) and math.isfinite(float(rb)):
                remote_best_comp_wer = float(rb)
                print(f"[asr-v3] Remote best_composite_wer_pct={remote_best_comp_wer:.3f}% recorded for overwrite protection", flush=True)
        except Exception:
            pass

    if _should_run_initial_eval(
        args.skip_initial_eval,
        resumed_step=resumed_step,
        resumed_from_hf=resumed_from_hf,
        branched_from_root=branched_from_root,
        history_len=len(history),
        backend=backend,
    ):
        step0_beams = 1 if (resumed_step == 0 and not resumed_from_hf and not branched_from_root) else args.eval_beams
        step0_beams = _effective_eval_beams(
            step0_beams,
            backend=backend,
            is_final_eval=False,
            decoder_layers=_model_decoder_layers(model),
        )
        step0 = evaluate_model(
            model,
            processor,
            eval_sets,
            device=device,
            dtype=dtype,
            batch_size=eval_bs,
            eval_beams=step0_beams,
            chunk_eval_sec=effective_chunk_eval_sec,
            length_penalty=float(args.length_penalty),
            repetition_penalty=float(args.repetition_penalty),
        )
        print(f"[asr-v3] STEP {resumed_step} BASELINE: {json.dumps(step0, allow_nan=False)}", flush=True)
        history.append({"step": resumed_step, "elapsed_s": round(time.monotonic() - t_start, 1), "metrics": step0})
        cur0_wer = step0["fleurs_bn_test"]["wer_pct"]
        cur0_comp = _asr_weighted_wer(step0)
        best_wer = min(best_wer, cur0_wer) if has_prev_best else cur0_wer
        best_comp_wer = min(best_comp_wer, cur0_comp) if has_prev_comp_best else cur0_comp
        if resumed_step == 0:
            _upload_state(resumed_step, history, best_wer, best_comp_wer, upload_weights=False)
    elif is_tpu and resumed_step == 0 and not resumed_from_hf and not branched_from_root:
        print("[asr-v3] Skipping step-0 zero-shot baseline eval on TPU (already benchmarked in V3-SOTA-BENCH-02)", flush=True)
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
    def _adamw_fast():
        if is_cuda:
            try:
                return torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01, fused=True)
            except Exception:
                pass
        return torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)

    if args.full_finetune and is_cuda:
        try:
            import bitsandbytes as bnb
            optimizer = bnb.optim.AdamW8bit(trainable, lr=lr, weight_decay=0.01)
        except Exception:
            optimizer = _adamw_fast()
    else:
        optimizer = _adamw_fast()
    sched = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=remaining_steps)
    use_cuda_amp = _should_use_cuda_amp(backend=backend, use_bf16=use_bf16, full_finetune=bool(args.full_finetune))
    scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda_amp and dtype == torch.float16))
    print(f"[asr-v3] Training schedule: lr={lr:.2e} remaining_steps={remaining_steps} warmup_steps={warmup_steps}", flush=True)

    source_buckets: dict[str, list[int]] = {}
    for idx_s, it_s in enumerate(train_items):
        source_buckets.setdefault(str(it_s.get("source") or "subakko"), []).append(idx_s)
    target_src_weights = {
        "subakko": 0.25,
        "shrutilipi": 0.22,
        "ben10": 0.17,
        "common_voice": 0.12,
        "telecom": 0.10,
        "banglish": 0.06,
        "indictts": 0.04,
        "fleurs_train": 0.04,
        "fleurs_r": 0.04,
        "kathbath": 0.14,
        "indicvoices_r": 0.14,
        "rasa": 0.08,
        "vaani": 0.14,
        "vaani_ext": 0.12,
        "yodas31": 0.14,
        "indicvoices": 0.14,
        "bangla10k": 0.20,
        "pseudo": 0.14,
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
    pack_audio_prob = max(0.0, min(1.0, float(args.pack_audio_prob)))
    specaug_prob = max(0.0, min(1.0, float(args.specaug_prob)))
    label_smoothing = min(0.3, max(0.0, float(args.label_smoothing)))
    ema_decay = float(args.ema_decay)
    ema_shadow: dict[str, Any] | None = None
    if 0.0 < ema_decay < 1.0:
        ema_shadow = {n: p.detach().float().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}

    def _prepare_step_batches(step_seed: int) -> list[tuple[Any, Any, Any]]:
        import numpy as np

        step_rng = random.Random(step_seed)
        micro_batches: list[tuple[Any, Any, Any]] = []
        sep_silence = np.zeros(int(0.35 * 16000), dtype=np.float32) if pack_audio_prob > 0.0 else None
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
                cur_toks = train_tok_ids[idx]
                if pack_audio_prob > 0.0 and sep_silence is not None and (len(w) / 16000.0) < 12.0 and step_rng.random() < pack_audio_prob:
                    pack_wavs = [w]
                    pack_texts = [it["text"]]
                    total_dur_s = len(w) / 16000.0
                    total_tok_n = len(cur_toks)
                    for _pk in range(2):
                        if args.source_balanced and active_sources:
                            pk_src = step_rng.choices(active_sources, weights=active_src_weights, k=1)[0]
                            idx2 = source_buckets[pk_src][step_rng.randrange(len(source_buckets[pk_src]))]
                        else:
                            idx2 = step_rng.randrange(len(train_items))
                        it2 = train_items[idx2]
                        w2 = _load_pcm16(Path(it2["path"]))
                        dur2 = len(w2) / 16000.0
                        toks2 = train_tok_ids[idx2]
                        if total_dur_s + 0.35 + dur2 <= 27.5 and total_tok_n + 2 + len(toks2) <= 425:
                            pack_wavs.extend([sep_silence, w2])
                            pack_texts.append(it2["text"])
                            total_dur_s += 0.35 + dur2
                            total_tok_n += 2 + len(toks2)
                        else:
                            break
                    if len(pack_texts) > 1:
                        w = np.concatenate(pack_wavs).astype(np.float32)
                        cur_toks = processor.tokenizer(" ".join(pack_texts), add_special_tokens=False).input_ids[:435]
                r_aug = step_rng.random()
                if r_aug < noise_prob:
                    w = _apply_telephony_noise(w, step_rng, snr_db=step_rng.uniform(3.0, 18.0))
                elif r_aug < min(1.0, noise_prob + 0.15):
                    w = _apply_mild_mic_aug(w, step_rng)
                wavs.append(w)
                if is_tpu:
                    tpu_max_tok = max(1, 256 - len(prefix_tokens) - 1)
                    cur_toks = cur_toks[:tpu_max_tok]
                seq = prefix_tokens + cur_toks + [eos_id]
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
            max_l = 256 if is_tpu else max(len(s) for s in tok_seqs)
            dec_in = torch.full((bs, max_l - 1), pad_id, dtype=torch.long)
            labels = torch.full((bs, max_l - 1), -100, dtype=torch.long)
            plen = len(prefix_tokens) - 1
            for bi, s in enumerate(tok_seqs):
                s_use = s[:max_l]
                dec_in[bi, : len(s_use) - 1] = torch.tensor(s_use[:-1], dtype=torch.long)
                labels[bi, plen : len(s_use) - 1] = torch.tensor(s_use[plen + 1 :], dtype=torch.long)
            if is_cuda:
                try:
                    feats = feats.pin_memory()
                    dec_in = dec_in.pin_memory()
                    labels = labels.pin_memory()
                except Exception:
                    pass
            micro_batches.append((feats, dec_in, labels))
        return micro_batches

    model.train()
    step = resumed_step
    running_loss = 0.0
    loss_steps = 0
    consecutive_oom_steps = 0
    weights_uploaded = resumed_from_hf
    optimizer.zero_grad(set_to_none=True)

    prefetch_ahead = 2
    with ThreadPoolExecutor(max_workers=4) as prefetch_pool:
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
                train_feat_dtype = (torch.float32 if (args.full_finetune and not is_tpu) else dtype)
                for micro, (feats_cpu, dec_in_cpu, labels_cpu) in enumerate(step_micros):
                    feats = dec_in = labels = out = logits = ce = loss = flat_labels = flat_logits = valid_mask = None
                    try:
                        feats = feats_cpu.to(device=device, dtype=train_feat_dtype, non_blocking=is_cuda)
                        dec_in = dec_in_cpu.to(device=device, non_blocking=is_cuda)
                        labels = labels_cpu.to(device=device, non_blocking=is_cuda)

                        ac_ctx = (
                            torch.amp.autocast("cuda", dtype=dtype, enabled=True)
                            if use_cuda_amp
                            else (torch.amp.autocast("tpu", dtype=dtype, enabled=True) if is_tpu else contextlib.nullcontext())
                        )
                        with ac_ctx:
                            if label_smoothing > 0.0:
                                out = model(input_features=feats, decoder_input_ids=dec_in)
                                if is_tpu:
                                    logits = out.logits.float()
                                    ce = torch.nn.functional.cross_entropy(
                                        logits.view(-1, logits.size(-1)),
                                        labels.view(-1),
                                        ignore_index=-100,
                                        label_smoothing=label_smoothing,
                                    )
                                else:
                                    flat_labels = labels.view(-1)
                                    valid_mask = flat_labels != -100
                                    if not bool(valid_mask.any()):
                                        continue
                                    flat_logits = out.logits.view(-1, out.logits.size(-1))
                                    ce = torch.nn.functional.cross_entropy(
                                        flat_logits[valid_mask].float(),
                                        flat_labels[valid_mask],
                                        label_smoothing=label_smoothing,
                                    )
                                loss = ce / grad_accum
                            else:
                                out = model(input_features=feats, decoder_input_ids=dec_in, labels=labels)
                                loss = out.loss / grad_accum
                        if not torch.isfinite(loss):
                            print(f"[asr-v3] Non-finite loss at step={step} micro={micro}; skipping microbatch", flush=True)
                            continue
                        if scaler.is_enabled():
                            scaler.scale(loss).backward()
                        else:
                            loss.backward()
                        micro_ok += 1
                        running_loss += float(loss.item())
                    except RuntimeError as oom_exc:
                        feats = dec_in = labels = out = logits = ce = loss = flat_labels = flat_logits = valid_mask = None
                        err_l = str(oom_exc).lower()
                        if is_tpu and "failed state" in err_l:
                            raise RuntimeError(
                                f"TPU fatal failed state at step={step} micro={micro} (bs={bs}, grad_ckpt={use_grad_ckpt}): {oom_exc}"
                            ) from oom_exc
                        oom_cls = getattr(torch.cuda, "OutOfMemoryError", ())
                        if isinstance(oom_exc, oom_cls) or "out of memory" in err_l:
                            if is_cuda:
                                gc.collect()
                                torch.cuda.empty_cache()
                            print(f"[asr-v3] OOM at step={step} micro={micro}; skipping microbatch", flush=True)
                            continue
                        raise
                    finally:
                        feats = dec_in = labels = out = logits = ce = loss = flat_labels = flat_logits = valid_mask = None

                if micro_ok == 0:
                    consecutive_oom_steps += 1
                    optimizer.zero_grad(set_to_none=True)
                    if is_cuda:
                        gc.collect()
                        torch.cuda.empty_cache()
                        if consecutive_oom_steps == 1 and not use_grad_ckpt:
                            try:
                                model.gradient_checkpointing_enable()
                                use_grad_ckpt = True
                                print("[asr-v3] Auto-enabled gradient checkpointing after OOM step", flush=True)
                            except Exception:
                                pass
                    if (is_tpu and (step - resumed_step) <= 3) or consecutive_oom_steps >= 5:
                        raise RuntimeError(
                            f"Fatal: {consecutive_oom_steps} consecutive all-OOM steps at step={step} "
                            f"(bs={bs}, grad_ckpt={use_grad_ckpt}, backend={backend})"
                        )
                    continue

                consecutive_oom_steps = 0
                loss_steps += 1
                if scaler.is_enabled():
                    prev_scale = scaler.get_scale()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= prev_scale:
                        sched.step()
                else:
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    optimizer.step()
                    sched.step()
                optimizer.zero_grad(set_to_none=True)
                if is_tpu:
                    _sync_device(torch, backend)
                if ema_shadow is not None:
                    eff_ema_decay = _ema_step_decay(ema_decay, step, resumed_step=resumed_step)
                    with torch.no_grad():
                        for nm, p_ in model.named_parameters():
                            if nm in ema_shadow:
                                ema_shadow[nm].mul_(eff_ema_decay).add_(p_.detach().float().cpu(), alpha=1.0 - eff_ema_decay)

                if step % 25 == 0:
                    avg_l = running_loss / float(max(1, loss_steps))
                    running_loss = 0.0
                    loss_steps = 0
                    print(f"[asr-v3] step={step}/{args.max_steps} loss={avg_l:.4f} lr={sched.get_last_lr()[0]:.2e} elapsed={time.monotonic()-t_start:.0f}s", flush=True)

                is_final_eval = step >= args.max_steps or ((time.monotonic() - t_start) / 60.0) >= args.max_minutes
                if step % args.eval_every == 0 or is_final_eval:
                    cur_eval_beams = _effective_eval_beams(
                        args.eval_beams,
                        backend=backend,
                        is_final_eval=is_final_eval,
                        decoder_layers=_model_decoder_layers(model),
                    )
                    t_raw_eval0 = time.monotonic()
                    ev = evaluate_model(
                        model,
                        processor,
                        eval_sets,
                        device=device,
                        dtype=dtype,
                        batch_size=eval_bs,
                        eval_beams=cur_eval_beams,
                        chunk_eval_sec=effective_chunk_eval_sec,
                        length_penalty=float(args.length_penalty),
                        repetition_penalty=float(args.repetition_penalty),
                    )
                    raw_eval_s = time.monotonic() - t_raw_eval0
                    over_budget = ((time.monotonic() - t_start) / 60.0) >= args.max_minutes
                    used_ema = False
                    raw_backup: dict[str, Any] | None = None
                    if _should_eval_ema(
                        ema_shadow is not None,
                        step,
                        is_final_eval=is_final_eval,
                        raw_eval_s=raw_eval_s,
                        over_budget=over_budget,
                    ):
                        raw_backup = {nm: p_.detach().cpu().clone() for nm, p_ in model.named_parameters() if nm in ema_shadow}
                        with torch.no_grad():
                            for nm, p_ in model.named_parameters():
                                if nm in ema_shadow:
                                    p_.data.copy_(ema_shadow[nm].to(device=p_.device, dtype=p_.dtype))
                        _ensure_tied_weights(model)
                        ev_ema = evaluate_model(
                            model,
                            processor,
                            eval_sets,
                            device=device,
                            dtype=dtype,
                            batch_size=eval_bs,
                            eval_beams=cur_eval_beams,
                            chunk_eval_sec=effective_chunk_eval_sec,
                            length_penalty=float(args.length_penalty),
                            repetition_penalty=float(args.repetition_penalty),
                        )
                        if _asr_weighted_wer(ev_ema) < _asr_weighted_wer(ev):
                            print(f"[asr-v3] EMA BEAT RAW at step={step}: ema={_asr_weighted_wer(ev_ema):.2f}% < raw={_asr_weighted_wer(ev):.2f}%", flush=True)
                            ev = ev_ema
                            used_ema = True
                        else:
                            with torch.no_grad():
                                for nm, p_ in model.named_parameters():
                                    if nm in raw_backup:
                                        p_.data.copy_(raw_backup[nm].to(device=p_.device, dtype=p_.dtype))
                            _ensure_tied_weights(model)
                            raw_backup = None
                    elif ema_shadow is not None:
                        reason = f"step={step} < 400 warmup" if step < 400 else f"raw_eval={raw_eval_s:.0f}s > 1500s final headroom"
                        print(f"[asr-v3] Skipping EMA eval at step={step} ({reason})", flush=True)
                    print(f"[asr-v3] EVAL step={step}{' (EMA)' if used_ema else ''}: {json.dumps(ev, allow_nan=False)}", flush=True)
                    history.append({"step": step, "elapsed_s": round(time.monotonic() - t_start, 1), "metrics": ev, "ema": used_ema})
                    cur_wer = ev["fleurs_bn_test"]["wer_pct"]
                    cur_comp_wer = _asr_weighted_wer(ev)
                    improved = (cur_comp_wer <= best_comp_wer) or (cur_wer <= best_wer)
                    best_wer = min(best_wer, cur_wer)
                    best_comp_wer = min(best_comp_wer, cur_comp_wer)
                    if improved:
                        best_dir = ckpt_dir / "best"
                        _save_model_safely(model, processor, best_dir, backend, torch)
                    should_upload_weights = improved or (not weights_uploaded)
                    if _should_upload_asr_checkpoint(
                        cur_comp_wer=cur_comp_wer,
                        remote_best_comp_wer=remote_best_comp_wer,
                        resumed_from_hf=resumed_from_hf,
                        fresh=bool(args.fresh),
                    ):
                        _upload_state(step, history, best_wer, best_comp_wer, upload_weights=should_upload_weights)
                        if should_upload_weights and not args.no_hf_upload:
                            weights_uploaded = True
                    else:
                        print(
                            f"[asr-v3] Preserving better remote checkpoint (cur={cur_comp_wer:.2f}% >= remote_best={remote_best_comp_wer:.2f}%)",
                            flush=True,
                        )
                        _upload_state(step, history, best_wer, best_comp_wer, upload_weights=False, skip_remote=True)
                    if raw_backup is not None and not is_final_eval:
                        with torch.no_grad():
                            for nm, p_ in model.named_parameters():
                                if nm in raw_backup:
                                    p_.data.copy_(raw_backup[nm].to(device=p_.device, dtype=p_.dtype))
                        raw_backup = None
        finally:
            while prefetch_q:
                prefetch_q.popleft().cancel()

    print("[asr-v3] DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
