"""AutoResearch Ear Scale Runner (EXP-EAR-004 / 005 / 007 / 010 / 012): 100h-300h+ Clean-Room ShobdoEar-FC22."""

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
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts._train_core import (  # noqa: E402
    ensure_pkgs,
    fast_log_mel_16k as _core_fast_log_mel_16k,
    ort_cpu_session as _core_ort_session,
    write_strict_json,
    write_tar_gz_from_dir,
)

# Live-verified ungated/public clean-room Bangla ASR corpora (gated corpora excluded to prevent 401 failures).
VERIFIED_PUBLIC_CORPORA = (
    "SUST-CSE-Speech/SUBAK.KO", "SPRINGLab/IndicTTS_Bengali", "bengaliAI/Ben-10", "fsicoli/common_voice_17_0", "google/fleurs",
)
PROBED_GATED_CORPORA = ("ai4bharat/Kathbath", "ARTPARK-IISc/Vaani", "psdn-ai/bangla-10k")
_TAG_RE = re.compile(r"<[^>]*>")
_CV_OTHER_TAR_RE = re.compile(r"^audio/bn/other/bn_other_(\d+)\.tar$")


def _system_ram_gb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"): return int(line.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    return 16.0


def probe_public_asr_corpora(candidates: tuple[str, ...] = VERIFIED_PUBLIC_CORPORA + PROBED_GATED_CORPORA) -> list[dict]:
    """Live-probe HF metadata API to confirm public ungated availability without triggering 401 downloads."""
    results = []
    for repo in candidates:
        try:
            with urllib.request.urlopen(urllib.request.Request(f"https://huggingface.co/api/datasets/{repo}", headers={"User-Agent": "shobdo-ear-scale/1.0"}), timeout=15) as resp:
                info = json.loads(resp.read().decode("utf-8"))
            siblings = [s.get("rfilename", "") for s in info.get("siblings", [])]
            results.append({"id": repo, "public_ungated": not any(bool(info.get(k, False)) for k in ("gated", "private", "disabled")), "gated": info.get("gated", False), "total_files": len(siblings), "parquet_files": sum(1 for f in siblings if f.endswith(".parquet"))})
        except (urllib.error.URLError, OSError, ValueError) as exc:
            results.append({"id": repo, "public_ungated": False, "error": f"{type(exc).__name__}: {exc}"})
    return results


def _ensure_pkgs() -> None:
    ensure_pkgs(("onnx", "onnxruntime", "sentencepiece", "soundfile", "scipy", "huggingface_hub", "pyarrow"), tag="ear-scale")


def _fast_log_mel_16k(pcm16_np):
    """Vectorized float16 log-mel matching shobdo_ear.frontend.extract_log_mel."""
    import numpy as np
    return _core_fast_log_mel_16k(pcm16_np).astype(np.float16)


def _wav_to_mel(wav, sr: int, max_sec: float):
    import numpy as np
    from scipy.signal import resample_poly
    if wav is None or wav.size == 0: return None, 0.0
    if int(sr) != 16000:
        g = math.gcd(int(sr), 16000); wav = resample_poly(wav, 16000 // g, int(sr) // g)
    dur, peak = len(wav) / 16000.0, float(np.abs(wav).max()) if wav.size else 0.0
    return (_fast_log_mel_16k((0.95 * wav / peak).astype(np.float32)), dur) if (0.7 <= dur <= max_sec and peak >= 1e-4) else (None, 0.0)


def _decode_audio_to_mel(aud_bytes: bytes, max_sec: float = 12.0):
    import numpy as np, soundfile as sf
    try:
        arr, sr = sf.read(io.BytesIO(aud_bytes), dtype="float64", always_2d=True)
        wav = arr.mean(axis=1) if arr.shape[1] > 1 else arr[:, 0]
    except Exception:
        try:
            proc = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "s16le", "-ac", "1", "-ar", "16000", "pipe:1"], input=aud_bytes, capture_output=True, timeout=15, check=False)
            if proc.returncode != 0 or len(proc.stdout) < 640: return None, 0.0
            wav, sr = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float64) / 32768.0, 16000
        except Exception:
            return None, 0.0
    return _wav_to_mel(wav, sr, max_sec)


def clean_ben10_transcript(raw: str) -> str:
    """Strip Ben-10 inline markup (e.g. `<>`), collapse whitespace, and normalize NFC."""
    from shobdo_ear.vocab import normalize_transcript_nfc
    return normalize_transcript_nfc(" ".join(_TAG_RE.sub(" ", str(raw or "")).split()))


def parse_ben10_csv_rows(csv_texts: Sequence[str], wav_map: Mapping[str, str], *, max_chars: int = 360) -> list[tuple[str, str]]:
    """Parse Ben-10 train folder_1 + folder_2 CSVs, deduplicating by filename and matching train wavs only."""
    seen: set[str] = set(); cands: list[tuple[str, str]] = []
    for text in csv_texts:
        if not text: continue
        for r in csv.DictReader(io.StringIO(text)):
            fn = (r.get("file_name") or "").strip()
            if not fn or fn in seen or fn not in wav_map: continue
            rel = wav_map[fn]
            if not (rel.startswith("train/folder_1/") or rel.startswith("train/folder_2/")): continue
            txt = clean_ben10_transcript(r.get("transcripts") or "")
            if 6 <= len(txt) <= max_chars: seen.add(fn); cands.append((rel, txt))
    return cands


def sort_cv_other_tars(repo_files: Iterable[str]) -> list[str]:
    """Return `audio/bn/other/bn_other_<N>.tar` sorted numerically by shard index N."""
    matched = [(int(m.group(1)), str(rel)) for rel in repo_files if (m := _CV_OTHER_TAR_RE.match(str(rel)))]
    return [rel for _, rel in sorted(matched, key=lambda p: p[0])]


def _has_bengali_char(text: str) -> bool:
    return any("\u0980" <= ch <= "\u09ff" for ch in text)


def parse_common_voice_tsv_exclusions(tsv_lines: Iterable[str]) -> tuple[set[str], set[str]]:
    """Extract clip basenames and normalized sentences from Common Voice dev/test/invalidated TSVs."""
    from shobdo_ear.vocab import normalize_transcript_nfc
    ex_paths: set[str] = set(); ex_sents: set[str] = set(); it = iter(tsv_lines)
    if (hdr_line := next(it, None)) is None: return ex_paths, ex_sents
    hdr = hdr_line.rstrip("\r\n").split("\t")
    try: ip, isent = hdr.index("path"), hdr.index("sentence")
    except ValueError: return ex_paths, ex_sents
    for line in it:
        parts = line.rstrip("\r\n").split("\t")
        if len(parts) <= max(ip, isent): continue
        if bn := Path(parts[ip].strip()).name: ex_paths.add(bn)
        if txt := normalize_transcript_nfc(parts[isent]): ex_sents.add(txt)
    return ex_paths, ex_sents


def parse_common_voice_tsv_stream(
    tsv_lines: Iterable[str], *, excluded_paths: set[str], excluded_sentences: set[str],
    seen_paths: set[str] | None = None, min_up_votes: int = 0, max_down_votes: int = 0,
    max_per_sentence: int = 5, max_chars: int = 360, max_rows: int = 0,
) -> dict[str, str]:
    """Stream Common Voice 17.0 Bengali TSV rows into a clean `{basename.mp3: nfc_sentence}` lookup map."""
    from shobdo_ear.vocab import normalize_transcript_nfc
    out: dict[str, str] = {}; sent_counts: dict[str, int] = {}; seen = seen_paths if seen_paths is not None else set(); it = iter(tsv_lines)
    if (hdr_line := next(it, None)) is None: return out
    hdr = hdr_line.rstrip("\r\n").split("\t")
    try: ip, isent = hdr.index("path"), hdr.index("sentence")
    except ValueError: return out
    iup, idn = (hdr.index("up_votes") if "up_votes" in hdr else -1), (hdr.index("down_votes") if "down_votes" in hdr else -1)
    req_len = max(ip, isent, iup, idn) + 1
    for line in it:
        if max_rows > 0 and len(out) >= max_rows: break
        parts = line.rstrip("\r\n").split("\t")
        if len(parts) < req_len: continue
        bn = Path(parts[ip].strip()).name
        if not bn or bn in excluded_paths or bn in seen or bn in out: continue
        try: up, dn = (int(parts[iup] or 0) if iup >= 0 else 0), (int(parts[idn] or 0) if idn >= 0 else 0)
        except ValueError: continue
        if up < min_up_votes or dn > max_down_votes: continue
        txt = normalize_transcript_nfc(parts[isent])
        if not (4 <= len(txt) <= max_chars) or txt in excluded_sentences or not _has_bengali_char(txt): continue
        if max_per_sentence > 0 and sent_counts.get(txt, 0) >= max_per_sentence: continue
        sent_counts[txt] = sent_counts.get(txt, 0) + 1; out[bn] = txt
    return out


def _norm_source_bucket(source: str) -> str:
    s = str(source or "unknown").strip().lower()
    return "voice_replay" if s.startswith("voice_v2_replay") else (s or "unknown")


def select_stratified_stat_items(items: Sequence[dict], *, total_n: int = 3000, seed: int = 20261215) -> tuple[list[dict], dict[str, int]]:
    """Select up to `total_n` items stratified evenly across all real acoustic sources (water-filling quotas)."""
    if not items or total_n <= 0: return [], {}
    grouped: dict[str, list[int]] = {}
    for idx, it in enumerate(items):
        grouped.setdefault(_norm_source_bucket(it.get("source", "unknown")), []).append(idx)
    keys, rng = sorted(k for k in grouped if k != "voice_replay") or sorted(grouped), random.Random(seed)
    pools = {k: (rng.shuffle(lst := list(grouped[k])), lst)[1] for k in keys}
    remaining, alloc, active = min(int(total_n), sum(len(pools[k]) for k in keys)), {k: 0 for k in keys}, list(keys)
    while remaining > 0 and active:
        share, next_active, progressed = max(1, remaining // len(active)), [], False
        for k in active:
            if remaining <= 0: break
            if (take := min(len(pools[k]) - alloc[k], share, remaining)) > 0:
                alloc[k] += take; remaining -= take; progressed = True
            if alloc[k] < len(pools[k]): next_active.append(k)
        if not progressed: break
        active = next_active
    counts = {k: alloc[k] for k in keys if alloc[k] > 0}
    return [items[i] for k in counts for i in pools[k][: alloc[k]]], counts


def compute_stratified_mel_stats(items: Sequence[dict], *, total_n: int = 3000, seed: int = 20261215):
    """Compute float64-accumulated stratified per-bin mel_mean & mel_inv_std across all acoustic sources."""
    selected, counts = select_stratified_stat_items(items, total_n=total_n, seed=seed)
    if not selected: raise ValueError("Cannot compute stratified mel stats from empty item list")
    try: import numpy as np
    except ImportError: np = None
    if np is not None:
        n_mels = int(np.asarray(selected[0]["mel"], dtype=np.float64).shape[-1])
        s1, s2, n_frames = np.zeros(n_mels, dtype=np.float64), np.zeros(n_mels, dtype=np.float64), 0
        for it in selected:
            m = np.asarray(it["mel"], dtype=np.float64)
            if m.ndim == 2 and m.shape[0] > 0: s1 += m.sum(axis=0); s2 += (m * m).sum(axis=0); n_frames += int(m.shape[0])
        mean = s1 / max(n_frames, 1)
        mean_vec, inv_std_vec = mean.astype(np.float32), (1.0 / np.maximum(np.sqrt(np.maximum(s2 / max(n_frames, 1) - mean * mean, 0.0)), 1e-4)).astype(np.float32)
    else:
        n_mels = len(selected[0]["mel"][0]); s1, s2, n_frames = [0.0] * n_mels, [0.0] * n_mels, 0
        for it in selected:
            for row in it["mel"]:
                n_frames += 1
                for j, val in enumerate(row): fv = float(val); s1[j] += fv; s2[j] += fv * fv
        mean_vec = [s1[j] / max(n_frames, 1) for j in range(n_mels)]
        inv_std_vec = [1.0 / max(math.sqrt(max(s2[j] / max(n_frames, 1) - mean_vec[j] ** 2, 0.0)), 1e-4) for j in range(n_mels)]
    return mean_vec, inv_std_vec, {"total_clips": len(selected), "total_frames": n_frames, "per_source": counts}


def _cleanup_downloaded_file(path: Path) -> None:
    try:
        if path.is_symlink(): target = path.resolve(); path.unlink(missing_ok=True); target.unlink(missing_ok=True)
        else: path.unlink(missing_ok=True)
    except OSError:
        pass


def _load_common_voice_17_bn(api, shard_tmp: Path, *, cap: int = 45000, max_sec: float = 20.0) -> tuple[list[dict], float]:
    from huggingface_hub import hf_hub_download
    from scripts.antileak_global import assert_registered_source
    assert_registered_source("fsicoli/common_voice_17_0")
    if cap <= 0: return [], 0.0
    max_chars, excluded_paths, excluded_sentences = max(140, int(round(max_sec * 20))), set(), set()
    for ex_rel in ("transcript/bn/dev.tsv", "transcript/bn/test.tsv", "transcript/bn/invalidated.tsv"):
        p = Path(hf_hub_download("fsicoli/common_voice_17_0", ex_rel, repo_type="dataset", local_dir=str(shard_tmp)))
        try:
            with p.open("r", encoding="utf-8", errors="replace") as fh: ep, es = parse_common_voice_tsv_exclusions(fh)
            excluded_paths.update(ep); excluded_sentences.update(es)
        finally: _cleanup_downloaded_file(p)
    train_lookup: dict[str, str] = {}
    for tr_rel in ("transcript/bn/train.tsv", "transcript/bn/validated.tsv"):
        p = Path(hf_hub_download("fsicoli/common_voice_17_0", tr_rel, repo_type="dataset", local_dir=str(shard_tmp)))
        try:
            with p.open("r", encoding="utf-8", errors="replace") as fh:
                train_lookup.update(parse_common_voice_tsv_stream(fh, excluded_paths=excluded_paths, excluded_sentences=excluded_sentences, seen_paths=set(train_lookup), max_chars=max_chars))
        finally: _cleanup_downloaded_file(p)

    out, seen_clips, cv_sec, n_workers = [], set(), 0.0, max(2, min(8, os.cpu_count() or 4))

    def _decode_one(pair: tuple[bytes, str]):
        mel, dur = _decode_audio_to_mel(pair[0], max_sec=max_sec)
        return {"mel": mel, "text": pair[1], "dur": dur, "source": "common_voice"} if (mel is not None and len(mel) >= 24) else None

    def _stream_tar(rel_tar: str, lookup: dict[str, str]) -> int:
        nonlocal cv_sec
        if len(out) >= cap or not lookup: return 0
        tp = Path(hf_hub_download("fsicoli/common_voice_17_0", rel_tar, repo_type="dataset", local_dir=str(shard_tmp))); added = 0
        try:
            with ThreadPoolExecutor(max_workers=n_workers) as pool, tarfile.open(tp, "r:") as tf:
                batch: list[tuple[bytes, str]] = []
                def _flush() -> None:
                    nonlocal added, cv_sec
                    for res in pool.map(_decode_one, batch) if (batch and len(out) < cap) else ():
                        if res is not None and len(out) < cap: out.append(res); added += 1; cv_sec += res["dur"]
                    batch.clear()
                for m in tf:
                    if len(out) >= cap: break
                    bn = Path(m.name).name if m.isfile() else ""
                    if not (txt := lookup.get(bn) if bn else None) or bn in seen_clips: continue
                    seen_clips.add(bn); ef = tf.extractfile(m)
                    if ef is not None and (raw_b := ef.read()): batch.append((raw_b, txt))
                    if len(batch) >= 128: _flush()
                _flush()
        finally: _cleanup_downloaded_file(tp)
        return added

    n_tr = _stream_tar("audio/bn/train/bn_train_0.tar", train_lookup)
    print(f"[ear-scale] CommonVoice 17.0 bn_train_0.tar: +{n_tr} clips ({cv_sec / 3600.0:.2f}h)", flush=True)
    if len(out) < cap:
        other_p, rem = Path(hf_hub_download("fsicoli/common_voice_17_0", "transcript/bn/other.tsv", repo_type="dataset", local_dir=str(shard_tmp))), cap - len(out)
        try:
            with other_p.open("r", encoding="utf-8", errors="replace") as fh:
                other_hq = parse_common_voice_tsv_stream(fh, excluded_paths=excluded_paths, excluded_sentences=excluded_sentences, seen_paths=seen_clips, min_up_votes=1, max_chars=max_chars)
            for bn, txt in train_lookup.items():
                if bn not in seen_clips and bn not in other_hq: other_hq[bn] = txt
            if len(other_hq) < rem * 2:
                with other_p.open("r", encoding="utf-8", errors="replace") as fh:
                    other_hq.update(parse_common_voice_tsv_stream(fh, excluded_paths=excluded_paths, excluded_sentences=excluded_sentences, seen_paths=seen_clips | set(other_hq), max_per_sentence=4, max_chars=max_chars, max_rows=max(rem * 3, 60000)))
        finally: _cleanup_downloaded_file(other_p)
        del train_lookup; gc.collect()
        other_tars = sort_cv_other_tars(api.list_repo_files("fsicoli/common_voice_17_0", repo_type="dataset"))
        for ti, rel_tar in enumerate(other_tars, 1):
            if len(out) >= cap: break
            n_add = _stream_tar(rel_tar, other_hq)
            print(f"[ear-scale] CommonVoice 17.0 {Path(rel_tar).name} ({ti}/{len(other_tars)}): +{n_add} -> total={len(out)}/{cap} ({cv_sec / 3600.0:.2f}h)", flush=True)
        del other_hq; gc.collect()
    return out, cv_sec / 3600.0


def _load_subesco_expressive_asr(shard_tmp: Path, *, max_sec: float = 20.0) -> tuple[list[dict], float]:
    from scripts.antileak_global import assert_registered_source
    from shobdo_ear.vocab import normalize_transcript_nfc
    assert_registered_source("zenodo.4526477/SUBESCO")
    sents = {"S01": "কাল সারাদিন বৃষ্টি হতে পারে", "S02": "রাত জেগে কাজ করা উচিত নয়", "S03": "তিনি আমাকে এই বইটি দিয়েছেন", "S04": "তারা আগামীকাল বাড়ি ফিরে যাবে", "S05": "আজ আবহাওয়া অনেক সুন্দর", "S06": "তুমি কি আমার কথা শুনতে পাচ্ছ", "S07": "একটু পরে আমরা সবাই খেতে বসব", "S08": "এমন ঘটনা আগে কখনো ঘটেনি", "S09": "দ্রুত কাজটি শেষ করতে হবে", "S10": "সবাই মিলে কাজ করলে সহজ হয়"}
    out, sec = [], 0.0
    try:
        with urllib.request.urlopen(urllib.request.Request("https://zenodo.org/api/records/4526477", headers={"User-Agent": "shobdo-ear-scale/1.0"}), timeout=20) as resp:
            files = [f for f in (json.loads(resp.read().decode("utf-8")).get("files") or []) if str(f.get("key", "")).lower().endswith(".zip")]
        if not (dl_url := (files[0].get("links", {}).get("self") or files[0].get("links", {}).get("download")) if files else None):
            return [], 0.0
        zip_p = shard_tmp / "subesco.zip"
        with urllib.request.urlopen(urllib.request.Request(dl_url, headers={"User-Agent": "shobdo-ear-scale/1.0"}), timeout=180) as r:
            zip_p.write_bytes(r.read())
        with zipfile.ZipFile(zip_p, "r") as zf:
            for name in zf.namelist():
                if not name.lower().endswith(".wav") or (s_tok := next((p for p in Path(name).stem.split("_") if p in sents), None)) is None:
                    continue
                mel, dur = _decode_audio_to_mel(zf.read(name), max_sec=max_sec)
                if mel is not None and len(mel) >= 24: out.append({"mel": mel, "text": normalize_transcript_nfc(sents[s_tok]), "dur": dur, "source": "subesco"}); sec += dur
        zip_p.unlink(missing_ok=True)
    except Exception as exc:
        print(f"[ear-scale] SUBESCO optional skip: {exc}", flush=True)
    return out, sec / 3600.0


def _load_scale_asr_corpora(
    work_dir: Path, *, subak_shards: int = 40, subak_cap: int = 55000, indictts_cap: int = 12000,
    ben10_cap: int = 1200, common_voice_cap: int = 0, target_hours: float = 135.0, max_sec: float = 12.0,
    include_subesco: bool = False, kathbath_cap: int = 0,
) -> dict:
    """Stream 100h-300h+ verified ungated clean-room corpora with float16 mels, PyArrow release, and zero leakage."""
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow as pa, pyarrow.parquet as pq
    from scripts.antileak_global import assert_registered_source, assert_zero_leakage, filter_leaked_train_rows
    from shobdo_ear.vocab import normalize_transcript_nfc
    from shobdo_voice.indictts import split_of
    from shobdo_voice.ingest import is_allowed_subak_row
    from shobdo_voice.text import normalize_bangla

    for cid in VERIFIED_PUBLIC_CORPORA: assert_registered_source(cid)
    api, shard_tmp = HfApi(), work_dir / "_shard_tmp"; shard_tmp.mkdir(parents=True, exist_ok=True)
    train_raw, val_raw = [], []
    test_sets: dict[str, list[dict]] = {"fleurs_bn_test": [], "subakko_bd_test": [], "indictts_in_test": []}
    source_hours = {k: 0.0 for k in ("subakko", "indictts", "ben10", "common_voice", "subesco", "kathbath")}
    total_tr_sec = 0.0
    subak_target_sec = (max(10.0, float(target_hours) - 18.0) * 3600.0) if float(target_hours) > 0.0 else math.inf
    subak_limit, indictts_limit, eval_max_sec = (int(subak_cap) if int(subak_cap) > 0 else 10**9), (int(indictts_cap) if int(indictts_cap) > 0 else 10**9), max(18.0, float(max_sec))

    print("[ear-scale] Downloading google/fleurs bn_in test (strict held-out)...", flush=True)
    try: fl_pq = Path(hf_hub_download("google/fleurs", "bn_in/test/0000.parquet", repo_type="dataset", revision="refs/convert/parquet"))
    except Exception: fl_pq = Path(hf_hub_download("google/fleurs", "parquet-data/bn_in/test-00000-of-00001.parquet", repo_type="dataset"))
    tbl = pq.read_table(fl_pq); txt_col = next((c for c in ("transcription", "raw_transcription", "text") if c in set(tbl.column_names)), "text")
    for row in tbl.to_pylist():
        txt, aud = normalize_transcript_nfc(str(row.get(txt_col) or "")), row.get("audio")
        if txt and isinstance(aud, dict) and aud.get("bytes"):
            mel, dur = _decode_audio_to_mel(aud["bytes"], max_sec=eval_max_sec)
            if mel is not None and len(mel) >= 24: test_sets["fleurs_bn_test"].append({"mel": mel, "text": txt, "dur": dur, "source": "fleurs"})
        if len(test_sets["fleurs_bn_test"]) >= 400: break
    del tbl; pa.default_memory_pool().release_unused(); gc.collect(); _cleanup_downloaded_file(fl_pq)
    print(f"[ear-scale] FLEURS bn_in held-out test: {len(test_sets['fleurs_bn_test'])} utts", flush=True)

    print(f"[ear-scale] Streaming SUST-CSE-Speech/SUBAK.KO (shards={subak_shards}, cap={'uncapped' if subak_cap <= 0 else subak_cap}, max_sec={max_sec}s)...", flush=True)
    sub_files = sorted(f for f in api.list_repo_files("SUST-CSE-Speech/SUBAK.KO", repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet"))
    all_sub_tr = [f for f in sub_files if "/train-" in f]
    sub_tr = all_sub_tr[:subak_shards] if subak_shards > 0 else all_sub_tr

    def _read_subak(shards: list[str], dst: list[dict], cap: int, *, is_train: bool = False) -> None:
        nonlocal total_tr_sec
        for si, rel in enumerate(shards, 1):
            if len(dst) >= cap or (is_train and total_tr_sec >= subak_target_sec): break
            lp = Path(hf_hub_download("SUST-CSE-Speech/SUBAK.KO", rel, repo_type="dataset", local_dir=str(shard_tmp))); tbl = pq.read_table(lp)
            for idx, row in enumerate(tbl.to_pylist()):
                if len(dst) >= cap or (is_train and total_tr_sec >= subak_target_sec): break
                if not is_allowed_subak_row({"path": row.get("file_path", ""), "id": str(idx)}): continue
                txt, aud = normalize_transcript_nfc(str(row.get("transcription") or row.get("text") or "")), row.get("audio")
                if len(txt) < 4 or not isinstance(aud, dict) or not aud.get("bytes"): continue
                mel, dur = _decode_audio_to_mel(aud["bytes"], max_sec=max_sec)
                if mel is not None and len(mel) >= 24:
                    dst.append({"mel": mel, "text": txt, "dur": dur, "source": "subakko"})
                    if is_train: total_tr_sec += dur; source_hours["subakko"] += dur / 3600.0
            del tbl; pa.default_memory_pool().release_unused(); gc.collect(); _cleanup_downloaded_file(lp)
            if is_train and (si % 5 == 0 or si == len(shards)): print(f"[ear-scale] SUBAK.KO shard {si}/{len(shards)}: utts={len(dst)} hrs={source_hours['subakko']:.2f}h", flush=True)

    _read_subak(sub_tr, train_raw, cap=subak_limit, is_train=True)
    _read_subak([f for f in sub_files if "/validation-" in f][:1], val_raw, cap=400)
    _read_subak([f for f in sub_files if "/test-" in f][:1], test_sets["subakko_bd_test"], cap=450)
    print(f"[ear-scale] SUBAK.KO loaded: train={len(train_raw)} ({source_hours['subakko']:.2f}h) val={len(val_raw)} test={len(test_sets['subakko_bd_test'])}", flush=True)

    print("[ear-scale] Streaming SPRINGLab/IndicTTS_Bengali (bn-IN, all 16 shards)...", flush=True)
    ind_tr_added = 0
    for rel in sorted(f for f in api.list_repo_files("SPRINGLab/IndicTTS_Bengali", repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet")):
        lp = Path(hf_hub_download("SPRINGLab/IndicTTS_Bengali", rel, repo_type="dataset", local_dir=str(shard_tmp))); tbl = pq.read_table(lp, columns=["text", "audio"])
        for txt_raw, aud in zip(tbl.column("text").to_pylist(), tbl.column("audio").to_pylist()):
            txt = normalize_transcript_nfc(str(txt_raw or ""))
            if len(txt) < 4 or not isinstance(aud, dict) or not aud.get("bytes"): continue
            sp = split_of(normalize_bangla(txt), 40, 40)
            if (sp == "train" and ind_tr_added >= indictts_limit) or (sp == "test" and len(test_sets["indictts_in_test"]) >= 400) or (sp == "validation" and len(val_raw) >= 650): continue
            mel, dur = _decode_audio_to_mel(aud["bytes"], max_sec=max_sec)
            if mel is None or len(mel) < 24: continue
            item = {"mel": mel, "text": txt, "dur": dur, "source": "indictts"}
            if sp == "train": train_raw.append(item); ind_tr_added += 1; total_tr_sec += dur; source_hours["indictts"] += dur / 3600.0
            elif sp == "validation": val_raw.append(item)
            else: test_sets["indictts_in_test"].append(item)
        del tbl; pa.default_memory_pool().release_unused(); gc.collect(); _cleanup_downloaded_file(lp)
    print(f"[ear-scale] IndicTTS loaded: train={ind_tr_added} ({source_hours['indictts']:.2f}h) test={len(test_sets['indictts_in_test'])}", flush=True)

    if ben10_cap > 0:
        print(f"[ear-scale] Streaming bengaliAI/Ben-10 regional bn-BD folder_1+folder_2 (cap={ben10_cap}, max_sec={max_sec}s)...", flush=True)
        try:
            wav_map = {fn.split("/")[-1]: fn for fn in api.list_repo_files("bengaliAI/Ben-10", repo_type="dataset") if (fn.startswith("train/folder_1/") or fn.startswith("train/folder_2/")) and fn.endswith(".wav")}
            csv_texts = []
            for csv_rel in ("train/folder_1/train.csv", "train/folder_2/train.csv"):
                try: cp = Path(hf_hub_download("bengaliAI/Ben-10", csv_rel, repo_type="dataset", local_dir=str(shard_tmp))); csv_texts.append(cp.read_text(encoding="utf-8-sig", errors="replace")); _cleanup_downloaded_file(cp)
                except Exception: continue
            cands = parse_ben10_csv_rows(csv_texts, wav_map, max_chars=max(140, int(round(max_sec * 20)))); random.Random(20261206).shuffle(cands)
            cands = cands[: int(ben10_cap * 1.35)] if ben10_cap < len(cands) else cands

            def _fetch_b10(pair: tuple[str, str]):
                try:
                    wp = Path(hf_hub_download("bengaliAI/Ben-10", pair[0], repo_type="dataset", local_dir=str(shard_tmp))); raw = wp.read_bytes(); _cleanup_downloaded_file(wp)
                    mel, dur = _decode_audio_to_mel(raw, max_sec=max_sec)
                    return {"mel": mel, "text": pair[1], "dur": dur, "source": "ben10"} if (mel is not None and len(mel) >= 24) else None
                except Exception: return None

            b10_added = 0
            with ThreadPoolExecutor(max_workers=12) as pool:
                for fut in as_completed([pool.submit(_fetch_b10, pair) for pair in cands]):
                    if (it := fut.result()) is not None and b10_added < ben10_cap:
                        train_raw.append(it); b10_added += 1; total_tr_sec += it["dur"]; source_hours["ben10"] += it["dur"] / 3600.0
                        if b10_added % 2000 == 0: print(f"[ear-scale] Ben-10 progress: {b10_added}/{ben10_cap} ({source_hours['ben10']:.2f}h)", flush=True)
            print(f"[ear-scale] Ben-10 loaded: train={b10_added} ({source_hours['ben10']:.2f}h)", flush=True)
        except Exception as exc:
            print(f"[ear-scale] Ben-10 optional slice skipped cleanly: {exc}", flush=True)

    if common_voice_cap > 0:
        print(f"[ear-scale] Streaming fsicoli/common_voice_17_0 bn crowd-mic (cap={common_voice_cap}, max_sec={max_sec}s)...", flush=True)
        try:
            cv_items, cv_hrs = _load_common_voice_17_bn(api, shard_tmp, cap=common_voice_cap, max_sec=max_sec)
            train_raw.extend(cv_items); source_hours["common_voice"] += cv_hrs; total_tr_sec += cv_hrs * 3600.0
            print(f"[ear-scale] CommonVoice 17.0 loaded: train={len(cv_items)} ({source_hours['common_voice']:.2f}h)", flush=True)
        except Exception as exc:
            print(f"[ear-scale] CommonVoice 17.0 slice failed cleanly: {exc}", flush=True)

    if include_subesco:
        sub_items, sub_hrs = _load_subesco_expressive_asr(shard_tmp, max_sec=max_sec)
        if sub_items: train_raw.extend(sub_items); source_hours["subesco"] += sub_hrs; total_tr_sec += sub_hrs * 3600.0

    if kathbath_cap > 0:
        try:
            if (kb_p := probe_public_asr_corpora(("ai4bharat/Kathbath",))) and kb_p[0].get("public_ungated"):
                from datasets import load_dataset
                import numpy as np
                assert_registered_source("ai4bharat/Kathbath"); kb_added = 0
                for row in load_dataset("ai4bharat/Kathbath", "bengali", split="train", streaming=True):
                    if kb_added >= kathbath_cap: break
                    txt, aud = normalize_transcript_nfc(str(row.get("text") or row.get("sentence") or "")), row.get("audio")
                    if len(txt) < 4 or not isinstance(aud, dict): continue
                    mel, dur = (_decode_audio_to_mel(aud["bytes"], max_sec=max_sec) if aud.get("bytes") else (_wav_to_mel(np.asarray(aud["array"], dtype=np.float64), int(aud.get("sampling_rate") or 16000), max_sec) if aud.get("array") is not None else (None, 0.0)))
                    if mel is not None and len(mel) >= 24: train_raw.append({"mel": mel, "text": txt, "dur": dur, "source": "kathbath"}); kb_added += 1; source_hours["kathbath"] += dur / 3600.0; total_tr_sec += dur
        except Exception as exc:
            print(f"[ear-scale] Kathbath optional skip: {exc}", flush=True)

    shutil.rmtree(shard_tmp, ignore_errors=True); gc.collect()
    held_rows = [{"src": x["text"], "tgt": x["text"]} for x in val_raw] + [{"src": x["text"], "tgt": x["text"]} for items in test_sets.values() for x in items]
    tr_tagged = [{"src": x["text"], "tgt": x["text"], "_idx": i} for i, x in enumerate(train_raw)]
    tr_clean_tags, scrub = filter_leaked_train_rows(tr_tagged, held_rows, blocklist_path=REPO_ROOT / "eval" / "frozen_blocklist.json")
    keep_idxs = {r["_idx"] for r in tr_clean_tags}
    train_clean = [train_raw[i] for i in range(len(train_raw)) if i in keep_idxs]; del train_raw
    leak = assert_zero_leakage(tr_clean_tags, held_rows, blocklist_path=REPO_ROOT / "eval" / "frozen_blocklist.json")
    if leak["violations"] != 0: raise RuntimeError(f"Anti-leakage check failed: violations={leak['violations']}")
    del tr_tagged, tr_clean_tags, held_rows; gc.collect()
    return {"train": train_clean, "val": val_raw, "tests": test_sets, "scrub": scrub, "leakage_violations": leak["violations"], "source_hours": {k: round(v, 2) for k, v in source_hours.items()}}


def verify_ear_streaming_parity(model, cfg, *, max_err: float = 1e-3, strict_lt: bool = True) -> float:
    """Assert streaming-vs-offline max log-prob divergence stays strictly bounded."""
    import torch
    model.cpu().eval()
    with torch.inference_mode():
        probe_mel, sh = torch.randn(1, cfg.chunk_mel_frames * 6, cfg.n_mels), cfg.cache_shapes()
        full_lp = model(probe_mel)
        ck, cv, cc, cl, cs1, cs2, cs3 = (torch.zeros(*sh[k]) for k in ("cache_k", "cache_v", "cache_conv", "cache_len", "cache_s1", "cache_s2", "cache_s3"))
        chunks_lp = []
        for s in range(0, probe_mel.shape[1], cfg.chunk_mel_frames):
            lp_c, ck, cv, cc, cl, cs1, cs2, cs3 = model(probe_mel[:, s : s + cfg.chunk_mel_frames, :], ck, cv, cc, cl, cs1, cs2, cs3)
            chunks_lp.append(lp_c)
        err = float((full_lp - torch.cat(chunks_lp, dim=1)).abs().max().item())
        if (err >= max_err) if strict_lt else (err > max_err):
            raise RuntimeError(f"Ear streaming parity violated: {err} vs {max_err}")
    return err


def eval_onnx_ear_streaming(
    onnx_path: Path, samples: list[dict], pieces: list[str], cfg, mean_vec, inv_std_vec,
    *, beam_size: int = 8, lm=None, lm_weight: float = 0.25, word_bonus: float = 0.15, already_normalized: bool = True, with_lm: bool = False,
) -> tuple:
    """Evaluate 320 ms streaming INT8 ONNX on 1 CPU thread across Greedy, Beam-K, and optional CompactBigramLM."""
    import numpy as np
    from shobdo_ear.frontend import LOG_FLOOR, ctc_greedy_decode, ctc_prefix_beam_decode
    from shobdo_ear.train import _edit_dist
    from shobdo_ear.vocab import normalize_transcript_nfc

    sess = _core_ort_session(onnx_path, num_threads=1)
    cache_names = [inp.name for inp in sess.get_inputs() if inp.name != "mel"]
    acc_g, acc_b, acc_l = [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]
    total_audio_s = total_wall_s = beam_dec_s = lm_dec_s = 0.0
    total_chunks = n_eval = 0
    g_ex, b_ex, l_ex, utt_lps, utt_accs = [], [], [], [], []
    chunk_f, sh = cfg.chunk_mel_frames, cfg.cache_shapes()
    pad_vec = ((math.log(LOG_FLOOR) - mean_vec) * inv_std_vec).astype(np.float32)
    lm_fn = None
    if with_lm:
        from shobdo_ear.lm_rescore import ctc_prefix_beam_with_lm
        lm_fn = ctc_prefix_beam_with_lm

    for item in samples:
        raw_mel = np.asarray(item["mel"], dtype=np.float32)
        if not already_normalized: raw_mel = (raw_mel - mean_vec[None, :]) * inv_std_vec[None, :]
        if (raw_len := len(raw_mel)) < 16: continue
        mel = np.concatenate((raw_mel, np.broadcast_to(pad_vec[None, :], (rem, raw_mel.shape[1]))), axis=0) if (rem := (-raw_len) % chunk_f) else raw_mel
        caches, lp_chunks, t0 = {k: np.zeros(sh[k], dtype=np.float32) for k in cache_names}, [], time.perf_counter()
        for off in range(0, len(mel), chunk_f):
            outs = sess.run(None, {"mel": mel[off : off + chunk_f][None, :, :].astype(np.float32), **caches})
            lp_chunks.append(outs[0][0]); caches = {k: outs[i + 1] for i, k in enumerate(cache_names)}; total_chunks += 1
        total_wall_s += time.perf_counter() - t0; total_audio_s += float(item.get("dur", raw_len * 0.01))
        lp_all = np.concatenate(lp_chunks, axis=0)[: max(raw_len // 8, 1)]; lp_list = lp_all.tolist()
        hyp_g = ctc_greedy_decode(lp_all.argmax(axis=-1).tolist(), pieces)
        tb0 = time.perf_counter(); hyp_b = ctc_prefix_beam_decode(lp_list, pieces, beam_size=beam_size); beam_dec_s += time.perf_counter() - tb0
        hyps = ((acc_g, hyp_g), (acc_b, hyp_b))
        hyp_l = hyp_b
        if with_lm and lm_fn is not None:
            tl0 = time.perf_counter(); hyp_l = str(lm_fn(lp_list, pieces, beam_size=beam_size, lm=lm, lm_weight=lm_weight, word_bonus=word_bonus)); lm_dec_s += time.perf_counter() - tl0
            hyps = (*hyps, (acc_l, hyp_l))
        ref = normalize_transcript_nfc(item["text"]); rw = ref.split()
        for acc, hyp in hyps:
            acc[0] += _edit_dist(list(ref), list(hyp)); acc[1] += max(len(ref), 1)
            acc[2] += _edit_dist(rw, hyp.split()); acc[3] += max(len(rw), 1)
        if with_lm:
            utt_lps.append(lp_list); utt_accs.append(max(0.0, 1.0 - min(1.0, _edit_dist(list(ref), list(hyp_l)) / float(max(len(ref), 1)))))
        n_eval += 1
        if len(g_ex) < 6:
            g_ex.append({"ref": ref, "hyp": hyp_g}); b_ex.append({"ref": ref, "hyp": hyp_b})
            if with_lm: l_ex.append({"ref": ref, "hyp": hyp_l})

    chunk_ms, rtf = round(1000.0 * total_wall_s / max(total_chunks, 1), 2), round(total_wall_s / max(total_audio_s, 1e-6), 4)
    beam_ms, lm_ms = round(1000.0 * beam_dec_s / max(n_eval, 1), 3), round(1000.0 * lm_dec_s / max(n_eval, 1), 3)
    greedy_res = {"n": n_eval, "cer_pct": round(100.0 * acc_g[0] / max(acc_g[1], 1), 2), "wer_pct": round(100.0 * acc_g[2] / max(acc_g[3], 1), 2), "beam8_cer_pct": round(100.0 * acc_b[0] / max(acc_b[1], 1), 2), "beam8_wer_pct": round(100.0 * acc_b[2] / max(acc_b[3], 1), 2), "beam8_decode_ms_per_utt": beam_ms, "cpu_1t_chunk_320ms_ms": chunk_ms, "cpu_1t_rtf": rtf, "examples": g_ex}
    beam_res = {"n": n_eval, "beam_size": int(beam_size), "cer_pct": greedy_res["beam8_cer_pct"], "wer_pct": greedy_res["beam8_wer_pct"], "decode_ms_per_utt": beam_ms, "cpu_1t_chunk_320ms_ms": chunk_ms, "cpu_1t_rtf": rtf, "examples": b_ex}
    if not with_lm: return greedy_res, beam_res
    greedy_res.update(beam8_lm_cer_pct=round(100.0 * acc_l[0] / max(acc_l[1], 1), 2), beam8_lm_wer_pct=round(100.0 * acc_l[2] / max(acc_l[3], 1), 2), beam8_lm_decode_ms_per_utt=lm_ms)
    lm_res = {"n": n_eval, "beam_size": int(beam_size), "lm_weight": float(lm_weight), "word_bonus": float(word_bonus), "cer_pct": greedy_res["beam8_lm_cer_pct"], "wer_pct": greedy_res["beam8_lm_wer_pct"], "decode_ms_per_utt": lm_ms, "cpu_1t_chunk_320ms_ms": chunk_ms, "cpu_1t_rtf": rtf, "examples": l_ex}
    return greedy_res, beam_res, lm_res, utt_lps, utt_accs


def _eval_onnx_ear_streaming_both(onnx_path: Path, samples: list[dict], pieces: list[str], cfg, mean_vec, inv_std_vec, *, beam_size: int = 8, already_normalized: bool = True) -> tuple[dict, dict]:
    return eval_onnx_ear_streaming(onnx_path, samples, pieces, cfg, mean_vec, inv_std_vec, beam_size=beam_size, already_normalized=already_normalized, with_lm=False)


def _prep_ear_items(items: list[dict], sp, pieces: list[str], mean_vec, inv_std_vec, *, require_ids: bool = True) -> list[dict]:
    import numpy as np
    out, seen_ids = [], set()
    while items:
        it = items.pop()
        if len(it["mel"]) < 24: continue
        if (obj_id := id(it)) not in seen_ids:
            ids = [i for i in sp.encode(it["text"], out_type=int) if 0 < i < len(pieces)]
            if require_ids and not ids: continue
            it["mel"] = ((it["mel"].astype(np.float32) - mean_vec[None, :]) * inv_std_vec[None, :]).astype(np.float16)
            it["ids"] = ids; seen_ids.add(obj_id)
        elif require_ids and not it.get("ids"):
            continue
        out.append(it)
    out.reverse(); return out


def parse_args() -> argparse.Namespace:
    colab_root, ram_gb = Path("/content/shobdo"), _system_ram_gb()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-dir", type=Path, default=(colab_root / "ear_scale_work") if colab_root.is_dir() else (REPO_ROOT / "work" / "ear_scale"))
    p.add_argument("--out-dir", type=Path, default=(colab_root / "out") if colab_root.is_dir() else (REPO_ROOT / "out" / "ear_scale"))
    p.add_argument("--subak-shards", type=int, default=(40 if ram_gb >= 24.0 else 28))
    p.add_argument("--subak-cap", type=int, default=(55000 if ram_gb >= 24.0 else 36000))
    p.add_argument("--indictts-cap", type=int, default=12000); p.add_argument("--ben10-cap", type=int, default=1200)
    p.add_argument("--common-voice-cap", type=int, default=0); p.add_argument("--max-sec", type=float, default=12.0)
    p.add_argument("--target-hours", type=float, default=(135.0 if ram_gb >= 24.0 else 105.0))
    p.add_argument("--steps", type=int, default=0, help="0 = auto (30000 on A100/L4, 18000 on T4)")
    p.add_argument("--batch-size", type=int, default=0, help="0 = auto (28 on A100/L4, 16 on T4)")
    p.add_argument("--lr", type=float, default=1.2e-3); p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--beam-size", type=int, default=8); p.add_argument("--max-minutes", type=float, default=115.0)
    p.add_argument("--init-from", type=Path, default=None); p.add_argument("--probe-only", action="store_true", help="Probe live HF availability and exit.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.probe_only: print(json.dumps(probe_public_asr_corpora(), indent=2), flush=True); return
    t0 = time.time(); _ensure_pkgs()
    import sentencepiece as spm, torch
    from shobdo_ear import EarConfig
    from shobdo_ear.export import export_ear_streaming_onnx
    from shobdo_ear.train import evaluate_ear_samples, train_ear_fc22
    from shobdo_ear.vocab import train_ear_bpe_vocab
    from shobdo_interp.ear import ear_ctc_spike_summary

    args.work_dir.mkdir(parents=True, exist_ok=True); args.out_dir.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    is_fast = any(tag in str(gpu_name).upper() for tag in ("A100", "L4", "H100", "H200", "B200", "RTX PRO", "BLACKWELL", "G4"))
    data = _load_scale_asr_corpora(args.work_dir, subak_shards=args.subak_shards, subak_cap=args.subak_cap, indictts_cap=args.indictts_cap, ben10_cap=args.ben10_cap, common_voice_cap=args.common_voice_cap, target_hours=args.target_hours, max_sec=args.max_sec)
    train_items, val_items, test_sets = data["train"], data["val"], data["tests"]
    mean_vec, inv_std_vec, _ = compute_stratified_mel_stats(train_items, total_n=3000); gc.collect()
    vocab_dir = args.work_dir / "vocab"; vocab_dir.mkdir(parents=True, exist_ok=True); corpus_txt = vocab_dir / "train_transcripts.txt"
    corpus_txt.write_text("\n".join(x["text"] for x in train_items) + "\n", encoding="utf-8")
    pieces = json.loads(train_ear_bpe_vocab(corpus_txt, vocab_dir, vocab_size=1025).read_text(encoding="utf-8"))["pieces"]
    sp = spm.SentencePieceProcessor(model_file=str(vocab_dir / "shobdo_ear_bpe1024.model"))
    tr_prep = _prep_ear_items(train_items, sp, pieces, mean_vec, inv_std_vec, require_ids=True)
    va_prep = _prep_ear_items(val_items, sp, pieces, mean_vec, inv_std_vec, require_ids=True)
    te_prep = {k: _prep_ear_items(v, sp, pieces, mean_vec, inv_std_vec, require_ids=False) for k, v in test_sets.items()}
    del train_items, val_items, test_sets; gc.collect()

    cfg = EarConfig(vocab_size=len(pieces))
    model, tr_info = train_ear_fc22(tr_prep, va_prep, pieces, args.work_dir / "ear_run", cfg=cfg, steps=args.steps if args.steps > 0 else (28000 if is_fast else 18000), batch_size=args.batch_size if args.batch_size > 0 else (28 if is_fast else 16), lr=args.lr, max_minutes=args.max_minutes, init_from=args.init_from, ema_decay=args.ema_decay, speed_perturb=True, snr_jitter=True, spec_aug_start_step=400)
    if not all(torch.isfinite(p).all() for p in model.parameters()): raise RuntimeError("Non-finite weights detected in ShobdoEarFC22 before ONNX export")
    parity_max_err = verify_ear_streaming_parity(model, cfg, max_err=1e-3, strict_lt=True)

    exp_dir = args.out_dir / "ear_v1_models"; exp_dir.mkdir(parents=True, exist_ok=True); ear_int8 = exp_dir / "shobdo-ear-fc22-int8.onnx"
    qres = export_ear_streaming_onnx(model, ear_int8)
    write_strict_json(exp_dir / "shobdo-ear-meta.json", {"model": "shobdo-ear-fc22", "version": "1.2", "onnx_file": ear_int8.name, "vocab_size": len(pieces), "blank_id": 0, "beam_size_default": int(args.beam_size), "pieces": pieces, "cache_shapes": {k: list(v) for k, v in cfg.cache_shapes().items()}, "streaming_parity_max_err": parity_max_err, "mel_mean": [round(float(v), 6) for v in mean_vec.tolist()], "mel_inv_std": [round(float(v), 6) for v in inv_std_vec.tolist()], **cfg.to_dict()}, indent=1)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); model_gpu = model.to(dev).eval()
    bench_fp32, bench_fp32_b8, bench_int8, bench_int8_b8 = {}, {}, {}, {}
    for name, items in te_prep.items():
        if not items: continue
        fp_g, fp_b = evaluate_ear_samples(model_gpu, items, pieces, dev, beam_size=1), evaluate_ear_samples(model_gpu, items, pieces, dev, beam_size=args.beam_size)
        fp_g.update(beam8_cer_pct=fp_b["cer_pct"], beam8_wer_pct=fp_b["wer_pct"], beam8_decode_ms_per_utt=fp_b["decode_ms_per_utt"])
        bench_fp32[name], bench_fp32_b8[name] = fp_g, fp_b
        bench_int8[name], bench_int8_b8[name] = _eval_onnx_ear_streaming_both(ear_int8, items[:200], pieces, cfg, mean_vec, inv_std_vec, beam_size=args.beam_size, already_normalized=True)

    sample_lp = []
    if te_prep.get("fleurs_bn_test"):
        with torch.inference_mode(): sample_lp = model_gpu(torch.as_tensor(te_prep["fleurs_bn_test"][0]["mel"], dtype=torch.float32, device=dev)[None])[0].cpu().float().tolist()
    write_tar_gz_from_dir(args.out_dir / "ear_v1_bundle.tar.gz", exp_dir)
    ref_int8 = bench_int8.get("fleurs_bn_test") or bench_int8.get("subakko_bd_test") or {}
    payload = {
        "family": "ear_v1", "experiment_ids": ["EXP-EAR-004", "EXP-EAR-005", "EXP-EAR-007"],
        "training_mode": "scale_100h_subakko_indictts_ben10_speedperturb_snr_ema_beam8", "gpu": gpu_name,
        "elapsed_s": round(time.time() - t0, 1), "train_utterances": len(tr_prep), "train_hours": round(sum(x["dur"] for x in tr_prep) / 3600.0, 2),
        "source_hours": data["source_hours"], "leakage_violations": data["leakage_violations"], "streaming_parity_max_err": parity_max_err,
        "params": tr_info["ear_params"], "cache_ram_mb": round(cfg.cache_ram_bytes(dtype_bytes=2) / 1e6, 2),
        "training": tr_info, "canary_sc_ctc_loss_start_end": tr_info["loss_start_end"], "onnx_export": qres,
        "cpu_1t_chunk_320ms_latency_ms": ref_int8.get("cpu_1t_chunk_320ms_ms", 0.0), "cpu_1t_rtf": ref_int8.get("cpu_1t_rtf", 0.0),
        "benchmarks_fp32": bench_fp32, "benchmarks_fp32_beam8": bench_fp32_b8,
        "benchmarks_streaming_int8": bench_int8, "benchmarks_streaming_int8_beam8": bench_int8_b8,
        "interpretability": ear_ctc_spike_summary(sample_lp) if sample_lp else {},
    }
    write_strict_json(args.out_dir / "ear_v1.json", payload)
    print(f"[ear-scale] DONE in {payload['elapsed_s']}s | train={payload['train_hours']}h | size={qres['size_mb']}MB | SUBAK INT8 CER Greedy={bench_int8.get('subakko_bd_test', {}).get('cer_pct')}% Beam8={bench_int8_b8.get('subakko_bd_test', {}).get('cer_pct')}%", flush=True)


if __name__ == "__main__":
    main()
