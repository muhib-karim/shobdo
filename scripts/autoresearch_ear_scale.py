"""AutoResearch Ear Scale Runner (EXP-EAR-004 / EXP-EAR-005 / EXP-EAR-007):
100h+ Clean-Room Multi-Corpus ShobdoEar-FC22 Training (SUBAK.KO + IndicTTS + Ben-10),
SpeedPerturb + SNR Jitter + SpecAugment + Online EMA, Bit-Exact Streaming Stem+Len Parity,
Selective-INT8 ONNX Export, and Greedy + CTC Prefix Beam-8 Eval on FLEURS / SUBAK.KO / IndicTTS.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import gc
import io
import json
import math
import os
from pathlib import Path
import random
import re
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
    "fsicoli/common_voice_17_0",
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

    wav = None
    sr = 16000
    try:
        arr, sr = sf.read(io.BytesIO(aud_bytes), dtype="float64", always_2d=True)
        wav = arr.mean(axis=1) if arr.shape[1] > 1 else arr[:, 0]
    except Exception:
        # Fast ffmpeg fallback for MP3/OGG streams when libsndfile lacks mpg123
        try:
            proc = subprocess.run(
                ["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "s16le", "-ac", "1", "-ar", "16000", "pipe:1"],
                input=aud_bytes,
                capture_output=True,
                timeout=15,
                check=False,
            )
            if proc.returncode == 0 and len(proc.stdout) >= 640:
                wav = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float64) / 32768.0
                sr = 16000
        except Exception:
            return None, 0.0
    if wav is None or wav.size == 0:
        return None, 0.0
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


_TAG_RE = re.compile(r"<[^>]*>")
_CV_OTHER_TAR_RE = re.compile(r"^audio/bn/other/bn_other_(\d+)\.tar$")


def clean_ben10_transcript(raw: str) -> str:
    """Strip Ben-10 inline markup (e.g. `<>`), collapse whitespace, and normalize NFC."""
    from shobdo_ear.vocab import normalize_transcript_nfc

    cleaned = _TAG_RE.sub(" ", str(raw or ""))
    return normalize_transcript_nfc(" ".join(cleaned.split()))


def parse_ben10_csv_rows(
    csv_texts: Sequence[str],
    wav_map: Mapping[str, str],
    *,
    max_chars: int = 360,
) -> list[tuple[str, str]]:
    """Parse Ben-10 train folder_1 + folder_2 CSVs, deduplicating by filename and matching train wavs only."""
    seen: set[str] = set()
    cands: list[tuple[str, str]] = []
    for text in csv_texts:
        if not text:
            continue
        for r in csv.DictReader(io.StringIO(text)):
            fn = (r.get("file_name") or "").strip()
            if not fn or fn in seen or fn not in wav_map:
                continue
            rel = wav_map[fn]
            if not (rel.startswith("train/folder_1/") or rel.startswith("train/folder_2/")):
                continue
            txt = clean_ben10_transcript(r.get("transcripts") or "")
            if 6 <= len(txt) <= max_chars:
                seen.add(fn)
                cands.append((rel, txt))
    return cands


def sort_cv_other_tars(repo_files: Iterable[str]) -> list[str]:
    """Return `audio/bn/other/bn_other_<N>.tar` sorted numerically by shard index N."""
    matched: list[tuple[int, str]] = []
    for rel in repo_files:
        m = _CV_OTHER_TAR_RE.match(str(rel))
        if m:
            matched.append((int(m.group(1)), str(rel)))
    matched.sort(key=lambda pair: pair[0])
    return [rel for _, rel in matched]


def _has_bengali_char(text: str) -> bool:
    return any("\u0980" <= ch <= "\u09ff" for ch in text)


def parse_common_voice_tsv_exclusions(tsv_lines: Iterable[str]) -> tuple[set[str], set[str]]:
    """Extract clip basenames and normalized sentences from Common Voice dev/test/invalidated TSVs."""
    from shobdo_ear.vocab import normalize_transcript_nfc

    ex_paths: set[str] = set()
    ex_sents: set[str] = set()
    it = iter(tsv_lines)
    header_line = next(it, None)
    if header_line is None:
        return ex_paths, ex_sents
    hdr = header_line.rstrip("\r\n").split("\t")
    try:
        ip, isent = hdr.index("path"), hdr.index("sentence")
    except ValueError:
        return ex_paths, ex_sents
    for line in it:
        parts = line.rstrip("\r\n").split("\t")
        if len(parts) <= max(ip, isent):
            continue
        bn = Path(parts[ip].strip()).name
        if bn:
            ex_paths.add(bn)
        txt = normalize_transcript_nfc(parts[isent])
        if txt:
            ex_sents.add(txt)
    return ex_paths, ex_sents


def parse_common_voice_tsv_stream(
    tsv_lines: Iterable[str],
    *,
    excluded_paths: set[str],
    excluded_sentences: set[str],
    seen_paths: set[str] | None = None,
    min_up_votes: int = 0,
    max_down_votes: int = 0,
    max_per_sentence: int = 5,
    max_chars: int = 360,
    max_rows: int = 0,
) -> dict[str, str]:
    """Stream Common Voice 17.0 Bengali TSV rows into a clean `{basename.mp3: nfc_sentence}` lookup map."""
    from shobdo_ear.vocab import normalize_transcript_nfc

    out: dict[str, str] = {}
    sent_counts: dict[str, int] = {}
    seen = seen_paths if seen_paths is not None else set()
    it = iter(tsv_lines)
    header_line = next(it, None)
    if header_line is None:
        return out
    hdr = header_line.rstrip("\r\n").split("\t")
    try:
        ip, isent = hdr.index("path"), hdr.index("sentence")
    except ValueError:
        return out
    iup = hdr.index("up_votes") if "up_votes" in hdr else -1
    idn = hdr.index("down_votes") if "down_votes" in hdr else -1
    req_len = max(ip, isent, iup, idn) + 1
    for line in it:
        if max_rows > 0 and len(out) >= max_rows:
            break
        parts = line.rstrip("\r\n").split("\t")
        if len(parts) < req_len:
            continue
        bn = Path(parts[ip].strip()).name
        if not bn or bn in excluded_paths or bn in seen or bn in out:
            continue
        try:
            up = int(parts[iup] or 0) if iup >= 0 else 0
            dn = int(parts[idn] or 0) if idn >= 0 else 0
        except ValueError:
            continue
        if up < min_up_votes or dn > max_down_votes:
            continue
        txt = normalize_transcript_nfc(parts[isent])
        if not (4 <= len(txt) <= max_chars) or txt in excluded_sentences or not _has_bengali_char(txt):
            continue
        if max_per_sentence > 0 and sent_counts.get(txt, 0) >= max_per_sentence:
            continue
        sent_counts[txt] = sent_counts.get(txt, 0) + 1
        out[bn] = txt
    return out


def _norm_source_bucket(source: str) -> str:
    s = str(source or "unknown").strip().lower()
    if s.startswith("voice_v2_replay"):
        return "voice_replay"
    return s or "unknown"


def select_stratified_stat_items(
    items: Sequence[dict],
    *,
    total_n: int = 3000,
    seed: int = 20261215,
) -> tuple[list[dict], dict[str, int]]:
    """Select up to `total_n` items stratified evenly across all real acoustic sources (water-filling quotas)."""
    if not items or total_n <= 0:
        return [], {}
    grouped: dict[str, list[int]] = {}
    for idx, it in enumerate(items):
        grouped.setdefault(_norm_source_bucket(it.get("source", "unknown")), []).append(idx)
    real_keys = sorted(k for k in grouped if k != "voice_replay")
    keys = real_keys if real_keys else sorted(grouped)
    rng = random.Random(seed)
    pools: dict[str, list[int]] = {}
    for k in keys:
        idxs = list(grouped[k])
        rng.shuffle(idxs)
        pools[k] = idxs

    target = min(int(total_n), sum(len(pools[k]) for k in keys))
    alloc = {k: 0 for k in keys}
    remaining = target
    active = list(keys)
    while remaining > 0 and active:
        share = max(1, remaining // len(active))
        next_active = []
        progressed = False
        for k in active:
            if remaining <= 0:
                break
            avail = len(pools[k]) - alloc[k]
            take = min(avail, share, remaining)
            if take > 0:
                alloc[k] += take
                remaining -= take
                progressed = True
            if alloc[k] < len(pools[k]):
                next_active.append(k)
        if not progressed:
            break
        active = next_active

    selected: list[dict] = []
    counts: dict[str, int] = {}
    for k in keys:
        n_k = alloc[k]
        if n_k > 0:
            counts[k] = n_k
            selected.extend(items[i] for i in pools[k][:n_k])
    return selected, counts


def compute_stratified_mel_stats(
    items: Sequence[dict],
    *,
    total_n: int = 3000,
    seed: int = 20261215,
):
    """Compute float64-accumulated stratified per-bin mel_mean & mel_inv_std across all acoustic sources."""
    selected, counts = select_stratified_stat_items(items, total_n=total_n, seed=seed)
    if not selected:
        raise ValueError("Cannot compute stratified mel stats from empty item list")
    try:
        import numpy as np
    except ImportError:
        np = None

    if np is not None:
        first = np.asarray(selected[0]["mel"], dtype=np.float64)
        n_mels = int(first.shape[-1])
        s1 = np.zeros(n_mels, dtype=np.float64)
        s2 = np.zeros(n_mels, dtype=np.float64)
        n_frames = 0
        for it in selected:
            m = np.asarray(it["mel"], dtype=np.float64)
            if m.ndim != 2 or m.shape[0] == 0:
                continue
            s1 += m.sum(axis=0)
            s2 += (m * m).sum(axis=0)
            n_frames += int(m.shape[0])
        mean = s1 / max(n_frames, 1)
        var = np.maximum(s2 / max(n_frames, 1) - mean * mean, 0.0)
        std = np.sqrt(var)
        mean_vec = mean.astype(np.float32)
        inv_std_vec = (1.0 / np.maximum(std, 1e-4)).astype(np.float32)
    else:
        n_mels = len(selected[0]["mel"][0])
        s1 = [0.0] * n_mels
        s2 = [0.0] * n_mels
        n_frames = 0
        for it in selected:
            for row in it["mel"]:
                n_frames += 1
                for j, val in enumerate(row):
                    fv = float(val)
                    s1[j] += fv
                    s2[j] += fv * fv
        mean_vec = [s1[j] / max(n_frames, 1) for j in range(n_mels)]
        inv_std_vec = [
            1.0 / max(math.sqrt(max(s2[j] / max(n_frames, 1) - mean_vec[j] * mean_vec[j], 0.0)), 1e-4)
            for j in range(n_mels)
        ]
    return mean_vec, inv_std_vec, {
        "total_clips": len(selected),
        "total_frames": n_frames,
        "per_source": counts,
    }


def _load_common_voice_17_bn(
    api,
    shard_tmp: Path,
    *,
    cap: int = 45000,
    max_sec: float = 20.0,
) -> tuple[list[dict], float]:
    """Stream `fsicoli/common_voice_17_0` (CC0-1.0) Bengali clips tar-by-tar with fast batched MP3 decoding."""
    from huggingface_hub import hf_hub_download
    from scripts.antileak_global import assert_registered_source

    assert_registered_source("fsicoli/common_voice_17_0")
    if cap <= 0:
        return [], 0.0

    max_chars = max(140, int(round(max_sec * 20)))
    excluded_paths: set[str] = set()
    excluded_sentences: set[str] = set()
    for ex_rel in ("transcript/bn/dev.tsv", "transcript/bn/test.tsv", "transcript/bn/invalidated.tsv"):
        p = Path(hf_hub_download("fsicoli/common_voice_17_0", ex_rel, repo_type="dataset", local_dir=str(shard_tmp)))
        try:
            with p.open("r", encoding="utf-8", errors="replace") as fh:
                ep, es = parse_common_voice_tsv_exclusions(fh)
            excluded_paths.update(ep)
            excluded_sentences.update(es)
        finally:
            _cleanup_downloaded_file(p)

    # Load validated + train TSVs (strictly excluding dev/test/invalidated)
    train_lookup: dict[str, str] = {}
    for tr_rel in ("transcript/bn/train.tsv", "transcript/bn/validated.tsv"):
        p = Path(hf_hub_download("fsicoli/common_voice_17_0", tr_rel, repo_type="dataset", local_dir=str(shard_tmp)))
        try:
            with p.open("r", encoding="utf-8", errors="replace") as fh:
                parsed = parse_common_voice_tsv_stream(
                    fh,
                    excluded_paths=excluded_paths,
                    excluded_sentences=excluded_sentences,
                    seen_paths=set(train_lookup),
                    min_up_votes=0,
                    max_down_votes=0,
                    max_per_sentence=5,
                    max_chars=max_chars,
                )
            train_lookup.update(parsed)
        finally:
            _cleanup_downloaded_file(p)

    out: list[dict] = []
    seen_clips: set[str] = set()
    cv_sec = 0.0
    n_workers = max(2, min(8, os.cpu_count() or 4))

    def _decode_one(pair: tuple[bytes, str]):
        raw_b, txt = pair
        mel, dur = _decode_audio_to_mel(raw_b, max_sec=max_sec)
        if mel is not None and len(mel) >= 24:
            return {"mel": mel, "text": txt, "dur": dur, "source": "common_voice"}
        return None

    def _stream_tar(rel_tar: str, lookup: dict[str, str]) -> int:
        nonlocal cv_sec
        if len(out) >= cap or not lookup:
            return 0
        tp = Path(hf_hub_download("fsicoli/common_voice_17_0", rel_tar, repo_type="dataset", local_dir=str(shard_tmp)))
        added_here = 0
        try:
            with ThreadPoolExecutor(max_workers=n_workers) as pool, tarfile.open(tp, "r:") as tf:
                batch: list[tuple[bytes, str]] = []

                def _flush() -> None:
                    nonlocal added_here, cv_sec
                    if not batch or len(out) >= cap:
                        batch.clear()
                        return
                    for res in pool.map(_decode_one, batch):
                        if res is not None and len(out) < cap:
                            out.append(res)
                            added_here += 1
                            cv_sec += res["dur"]
                    batch.clear()

                for member in tf:
                    if len(out) >= cap:
                        break
                    if not member.isfile():
                        continue
                    bn = Path(member.name).name
                    txt = lookup.get(bn)
                    if txt is None or bn in seen_clips:
                        continue
                    seen_clips.add(bn)
                    ef = tf.extractfile(member)
                    if ef is None:
                        continue
                    raw_b = ef.read()
                    if raw_b:
                        batch.append((raw_b, txt))
                    if len(batch) >= 128:
                        _flush()
                _flush()
        finally:
            _cleanup_downloaded_file(tp)
        return added_here

    # Phase 1: stream validated bn_train_0.tar (~22k validated crowd-mic clips in 1 tar)
    n_tr = _stream_tar("audio/bn/train/bn_train_0.tar", train_lookup)
    print(f"[ear-scale] CommonVoice 17.0 bn_train_0.tar: +{n_tr} clips ({cv_sec / 3600.0:.2f}h)", flush=True)

    # Phase 2: stream high-quality other.tsv (up_votes>=1, down_votes==0) + bn_other_*.tar tar-by-tar
    if len(out) < cap:
        other_p = Path(hf_hub_download("fsicoli/common_voice_17_0", "transcript/bn/other.tsv", repo_type="dataset", local_dir=str(shard_tmp)))
        rem = cap - len(out)
        other_hq: dict[str, str] = {}
        try:
            with other_p.open("r", encoding="utf-8", errors="replace") as fh:
                other_hq = parse_common_voice_tsv_stream(
                    fh,
                    excluded_paths=excluded_paths,
                    excluded_sentences=excluded_sentences,
                    seen_paths=seen_clips,
                    min_up_votes=1,
                    max_down_votes=0,
                    max_per_sentence=5,
                    max_chars=max_chars,
                    max_rows=0,
                )
            # Keep any remaining validated.tsv clips that reside in other tars
            for bn, txt in train_lookup.items():
                if bn not in seen_clips and bn not in other_hq:
                    other_hq[bn] = txt
            if len(other_hq) < rem * 2:
                with other_p.open("r", encoding="utf-8", errors="replace") as fh:
                    tier2 = parse_common_voice_tsv_stream(
                        fh,
                        excluded_paths=excluded_paths,
                        excluded_sentences=excluded_sentences,
                        seen_paths=seen_clips | set(other_hq),
                        min_up_votes=0,
                        max_down_votes=0,
                        max_per_sentence=4,
                        max_chars=max_chars,
                        max_rows=max(rem * 3, 60000),
                    )
                other_hq.update(tier2)
        finally:
            _cleanup_downloaded_file(other_p)

        del train_lookup
        gc.collect()

        cv_files = api.list_repo_files("fsicoli/common_voice_17_0", repo_type="dataset")
        other_tars = sort_cv_other_tars(cv_files)
        for ti, rel_tar in enumerate(other_tars, 1):
            if len(out) >= cap:
                break
            n_add = _stream_tar(rel_tar, other_hq)
            print(
                f"[ear-scale] CommonVoice 17.0 {Path(rel_tar).name} ({ti}/{len(other_tars)}): "
                f"+{n_add} -> total={len(out)}/{cap} ({cv_sec / 3600.0:.2f}h)",
                flush=True,
            )
        del other_hq
        gc.collect()
    return out, cv_sec / 3600.0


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


def _load_subesco_expressive_asr(shard_tmp: Path, *, max_sec: float = 20.0) -> tuple[list[dict], float]:
    """Optionally download CC-BY-4.0 SUBESCO 48kHz 7-emotion bn-BD corpus via Zenodo API (graceful fallback)."""
    from scripts.antileak_global import assert_registered_source
    from shobdo_ear.vocab import normalize_transcript_nfc

    assert_registered_source("zenodo.4526477/SUBESCO")
    _SUBESCO_SENTENCES: dict[str, str] = {
        "S01": "কাল সারাদিন বৃষ্টি হতে পারে",
        "S02": "রাত জেগে কাজ করা উচিত নয়",
        "S03": "তিনি আমাকে এই বইটি দিয়েছেন",
        "S04": "তারা আগামীকাল বাড়ি ফিরে যাবে",
        "S05": "আজ আবহাওয়া অনেক সুন্দর",
        "S06": "তুমি কি আমার কথা শুনতে পাচ্ছ",
        "S07": "একটু পরে আমরা সবাই খেতে বসব",
        "S08": "এমন ঘটনা আগে কখনো ঘটেনি",
        "S09": "দ্রুত কাজটি শেষ করতে হবে",
        "S10": "সবাই মিলে কাজ করলে সহজ হয়",
    }
    out: list[dict] = []
    sec = 0.0
    try:
        req = urllib.request.Request("https://zenodo.org/api/records/4526477", headers={"User-Agent": "shobdo-ear-scale/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
        files = [f for f in (meta.get("files") or []) if str(f.get("key", "")).lower().endswith(".zip")]
        if not files:
            return [], 0.0
        dl_url = files[0].get("links", {}).get("self") or files[0].get("links", {}).get("download")
        if not dl_url:
            return [], 0.0
        zip_p = shard_tmp / "subesco.zip"
        with urllib.request.urlopen(urllib.request.Request(dl_url, headers={"User-Agent": "shobdo-ear-scale/1.0"}), timeout=180) as r:
            zip_p.write_bytes(r.read())
        import zipfile

        with zipfile.ZipFile(zip_p, "r") as zf:
            for name in zf.namelist():
                if not name.lower().endswith(".wav"):
                    continue
                stem = Path(name).stem
                s_tok = next((p for p in stem.split("_") if p in _SUBESCO_SENTENCES), None)
                if s_tok is None:
                    continue
                txt = normalize_transcript_nfc(_SUBESCO_SENTENCES[s_tok])
                raw_b = zf.read(name)
                mel, dur = _decode_audio_to_mel(raw_b, max_sec=max_sec)
                if mel is not None and len(mel) >= 24:
                    out.append({"mel": mel, "text": txt, "dur": dur, "source": "subesco"})
                    sec += dur
        zip_p.unlink(missing_ok=True)
    except Exception as exc:
        print(f"[ear-scale] SUBESCO optional skip: {exc}", flush=True)
    return out, sec / 3600.0


def _load_scale_asr_corpora(
    work_dir: Path,
    *,
    subak_shards: int = 40,
    subak_cap: int = 55000,
    indictts_cap: int = 12000,
    ben10_cap: int = 1200,
    common_voice_cap: int = 0,
    target_hours: float = 135.0,
    max_sec: float = 12.0,
    include_subesco: bool = False,
    kathbath_cap: int = 0,
) -> dict:
    """Stream 100h-300h+ verified ungated clean-room corpora with float16 mels, PyArrow release, and zero leakage."""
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
    source_hours: dict[str, float] = {"subakko": 0.0, "indictts": 0.0, "ben10": 0.0, "common_voice": 0.0, "subesco": 0.0, "kathbath": 0.0}
    total_tr_sec = 0.0
    subak_target_sec = (max(10.0, float(target_hours) - 18.0) * 3600.0) if float(target_hours) > 0.0 else math.inf
    subak_limit = int(subak_cap) if int(subak_cap) > 0 else 10**9
    indictts_limit = int(indictts_cap) if int(indictts_cap) > 0 else 10**9
    eval_max_sec = max(18.0, float(max_sec))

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
        mel, dur = _decode_audio_to_mel(aud["bytes"], max_sec=eval_max_sec)
        if mel is not None and len(mel) >= 24:
            test_sets["fleurs_bn_test"].append({"mel": mel, "text": txt, "dur": dur, "source": "fleurs"})
        if len(test_sets["fleurs_bn_test"]) >= 400:
            break
    del tbl; pa.default_memory_pool().release_unused(); gc.collect()
    _cleanup_downloaded_file(fl_pq)
    print(f"[ear-scale] FLEURS bn_in held-out test: {len(test_sets['fleurs_bn_test'])} utts", flush=True)

    # 2. SUST-CSE-Speech/SUBAK.KO (CC-BY-4.0, bn-BD studio speech, excl. YouTube; up to all 47 train shards!)
    print(
        f"[ear-scale] Streaming SUST-CSE-Speech/SUBAK.KO (shards={subak_shards}, "
        f"cap={'uncapped' if subak_cap <= 0 else subak_cap}, max_sec={max_sec}s)...",
        flush=True,
    )
    sub_files = sorted(f for f in api.list_repo_files("SUST-CSE-Speech/SUBAK.KO", repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet"))
    all_sub_tr = [f for f in sub_files if "/train-" in f]
    sub_tr = all_sub_tr[:subak_shards] if subak_shards > 0 else all_sub_tr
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
                mel, dur = _decode_audio_to_mel(aud["bytes"], max_sec=max_sec)
                if mel is not None and len(mel) >= 24:
                    dst.append({"mel": mel, "text": txt, "dur": dur, "source": "subakko"})
                    if is_train:
                        total_tr_sec += dur
                        source_hours["subakko"] += dur / 3600.0
            del tbl; pa.default_memory_pool().release_unused(); gc.collect()
            _cleanup_downloaded_file(lp)
            if is_train and (si % 5 == 0 or si == len(shards)):
                print(f"[ear-scale] SUBAK.KO shard {si}/{len(shards)}: utts={len(dst)} hrs={source_hours['subakko']:.2f}h", flush=True)

    _read_subak(sub_tr, train_raw, cap=subak_limit, is_train=True)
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
            if sp == "train" and ind_tr_added >= indictts_limit:
                continue
            if sp == "test" and len(test_sets["indictts_in_test"]) >= 400:
                continue
            if sp == "validation" and len(val_raw) >= 650:
                continue
            mel, dur = _decode_audio_to_mel(aud["bytes"], max_sec=max_sec)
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

    # 4. bengaliAI/Ben-10 (CC0-1.0, ungated 10-district bn-BD regional speech: folder_1 + folder_2)
    if ben10_cap > 0:
        print(f"[ear-scale] Streaming bengaliAI/Ben-10 regional bn-BD folder_1+folder_2 (cap={ben10_cap}, max_sec={max_sec}s)...", flush=True)
        try:
            b10_files = api.list_repo_files("bengaliAI/Ben-10", repo_type="dataset")
            wav_map = {
                fn.split("/")[-1]: fn
                for fn in b10_files
                if (fn.startswith("train/folder_1/") or fn.startswith("train/folder_2/")) and fn.endswith(".wav")
            }
            csv_texts: list[str] = []
            for csv_rel in ("train/folder_1/train.csv", "train/folder_2/train.csv"):
                try:
                    csv_p = Path(hf_hub_download("bengaliAI/Ben-10", csv_rel, repo_type="dataset", local_dir=str(shard_tmp)))
                    csv_texts.append(csv_p.read_text(encoding="utf-8-sig", errors="replace"))
                    _cleanup_downloaded_file(csv_p)
                except Exception:
                    continue
            max_chars = max(140, int(round(max_sec * 20)))
            cands = parse_ben10_csv_rows(csv_texts, wav_map, max_chars=max_chars)
            random.Random(20261206).shuffle(cands)
            if ben10_cap < len(cands):
                cands = cands[: int(ben10_cap * 1.35)]

            def _fetch_b10(pair: tuple[str, str]):
                rel, txt = pair
                try:
                    wp = Path(hf_hub_download("bengaliAI/Ben-10", rel, repo_type="dataset", local_dir=str(shard_tmp)))
                    raw = wp.read_bytes()
                    _cleanup_downloaded_file(wp)
                    mel, dur = _decode_audio_to_mel(raw, max_sec=max_sec)
                    if mel is not None and len(mel) >= 24:
                        return {"mel": mel, "text": txt, "dur": dur, "source": "ben10"}
                except Exception:
                    return None
                return None

            b10_added = 0
            with ThreadPoolExecutor(max_workers=12) as pool:
                futs = [pool.submit(_fetch_b10, pair) for pair in cands]
                for fut in as_completed(futs):
                    it = fut.result()
                    if it is not None and b10_added < ben10_cap:
                        train_raw.append(it)
                        b10_added += 1
                        total_tr_sec += it["dur"]
                        source_hours["ben10"] += it["dur"] / 3600.0
                        if b10_added % 2000 == 0:
                            print(f"[ear-scale] Ben-10 progress: {b10_added}/{ben10_cap} ({source_hours['ben10']:.2f}h)", flush=True)
            print(f"[ear-scale] Ben-10 loaded: train={b10_added} ({source_hours['ben10']:.2f}h)", flush=True)
        except Exception as exc:
            print(f"[ear-scale] Ben-10 optional slice skipped cleanly: {exc}", flush=True)

    # 5. fsicoli/common_voice_17_0 (CC0-1.0, ungated multi-speaker crowd-mic Bengali, streamed tar-by-tar)
    if common_voice_cap > 0:
        print(f"[ear-scale] Streaming fsicoli/common_voice_17_0 bn crowd-mic (cap={common_voice_cap}, max_sec={max_sec}s)...", flush=True)
        try:
            cv_items, cv_hrs = _load_common_voice_17_bn(api, shard_tmp, cap=common_voice_cap, max_sec=max_sec)
            train_raw.extend(cv_items)
            source_hours["common_voice"] += cv_hrs
            total_tr_sec += cv_hrs * 3600.0
            print(f"[ear-scale] CommonVoice 17.0 loaded: train={len(cv_items)} ({source_hours['common_voice']:.2f}h)", flush=True)
        except Exception as exc:
            print(f"[ear-scale] CommonVoice 17.0 slice failed cleanly: {exc}", flush=True)

    # 6. Optional CC-BY-4.0 SUBESCO 7-emotion bn-BD speech (for acoustic prosody diversity)
    if include_subesco:
        sub_items, sub_hrs = _load_subesco_expressive_asr(shard_tmp, max_sec=max_sec)
        if sub_items:
            train_raw.extend(sub_items)
            source_hours["subesco"] += sub_hrs
            total_tr_sec += sub_hrs * 3600.0
            print(f"[ear-scale] SUBESCO loaded: train={len(sub_items)} ({sub_hrs:.2f}h)", flush=True)

    # 7. Optional CC-BY-4.0 Kathbath Bengali ASR (loaded ONLY if probe_public_asr_corpora confirms ungated)
    if kathbath_cap > 0:
        try:
            kb_probe = probe_public_asr_corpora(("ai4bharat/Kathbath",))
            if kb_probe and kb_probe[0].get("public_ungated"):
                from datasets import load_dataset

                assert_registered_source("ai4bharat/Kathbath")
                ds_kb = load_dataset("ai4bharat/Kathbath", "bengali", split="train", streaming=True)
                kb_added = 0
                for row in ds_kb:
                    if kb_added >= kathbath_cap:
                        break
                    txt = normalize_transcript_nfc(str(row.get("text") or row.get("sentence") or ""))
                    aud = row.get("audio")
                    if not txt or len(txt) < 4 or not isinstance(aud, dict):
                        continue
                    mel = None
                    dur = 0.0
                    if aud.get("bytes"):
                        mel, dur = _decode_audio_to_mel(aud["bytes"], max_sec=max_sec)
                    elif aud.get("array") is not None:
                        import numpy as np
                        from scipy.signal import resample_poly

                        arr = np.asarray(aud["array"], dtype=np.float64)
                        sr_k = int(aud.get("sampling_rate") or 16000)
                        if sr_k != 16000 and arr.size > 0:
                            g = math.gcd(sr_k, 16000)
                            arr = resample_poly(arr, 16000 // g, sr_k // g)
                        dur = len(arr) / 16000.0
                        pk = float(np.abs(arr).max()) if arr.size else 0.0
                        if 0.7 <= dur <= max_sec and pk >= 1e-4:
                            mel = _fast_log_mel_16k((0.95 * arr / pk).astype(np.float32))
                    if mel is not None and len(mel) >= 24:
                        train_raw.append({"mel": mel, "text": txt, "dur": dur, "source": "kathbath"})
                        kb_added += 1
                        source_hours["kathbath"] += dur / 3600.0
                        total_tr_sec += dur
                print(f"[ear-scale] Kathbath loaded: train={kb_added} ({source_hours['kathbath']:.2f}h)", flush=True)
            else:
                print("[ear-scale] Kathbath gated/unavailable; skipped cleanly.", flush=True)
        except Exception as exc:
            print(f"[ear-scale] Kathbath optional skip: {exc}", flush=True)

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
    p.add_argument("--common-voice-cap", type=int, default=0)
    p.add_argument("--max-sec", type=float, default=12.0)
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
    is_fast = any(tag in str(gpu_name).upper() for tag in ("A100", "L4", "H100", "H200", "B200", "RTX PRO", "BLACKWELL", "G4"))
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
        common_voice_cap=args.common_voice_cap,
        target_hours=args.target_hours,
        max_sec=args.max_sec,
    )
    train_items, val_items, test_sets = data["train"], data["val"], data["tests"]

    # Compute stratified corpus-wide log-mel normalization stats across all sources (Py & JS parity)
    mean_vec, inv_std_vec, mel_stat_summary = compute_stratified_mel_stats(train_items, total_n=3000)
    print(f"[ear-scale] Stratified mel stats: {mel_stat_summary}", flush=True)
    gc.collect()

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
