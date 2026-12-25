#!/usr/bin/env python3
"""Pre-pack clean-room 16kHz FLAC Parquet ASR corpus shards to Hugging Face Hub for fast Colab runs."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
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
    headers = {"User-Agent": "shobdo-v3-packer/1.0"}
    tok = _hf_write_token()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    return headers


try:
    from scripts.v3.train_asr_v3 import _fetch_hf_audio_bytes, _hf_uri_to_resolve_url, _iter_parquet_audio_rows
except ModuleNotFoundError:
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from scripts.v3.train_asr_v3 import _fetch_hf_audio_bytes, _hf_uri_to_resolve_url, _iter_parquet_audio_rows


def _ensure_deps() -> None:
    pkgs = ["soundfile", "librosa", "pyarrow", "huggingface_hub", "scipy", "numpy"]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


def _encode_flac_bytes(wav, sr: int = 16000) -> bytes:
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


_YODAS_BN_RE = re.compile(r"[\u0980-\u09ff]")


def extract_yodas31_bn_segments(
    transcript_raw: Any,
    *,
    locale_lang: str,
    transcript_lang: str,
    estimated_bandwidth_hz: float | None = None,
    min_sec: float = 1.5,
    max_sec: float = 25.0,
    min_bn_ratio: float = 0.72,
) -> list[tuple[float, float, str]]:
    """Parse and strictly filter YODAS 3.1 Bengali segments (drops Assamese/non-bn, low-BW, and overlaps)."""
    if str(transcript_lang or "").strip().lower() != "bn":
        return []
    if str(locale_lang or "").strip().lower() != "bn":
        return []
    if estimated_bandwidth_hz is not None:
        try:
            if float(estimated_bandwidth_hz) < 15000.0:
                return []
        except (TypeError, ValueError):
            pass

    if isinstance(transcript_raw, str):
        try:
            entries = json.loads(transcript_raw)
        except Exception:
            return []
    elif isinstance(transcript_raw, (list, tuple)):
        entries = list(transcript_raw)
    else:
        return []
    if not isinstance(entries, list):
        return []

    parsed: list[tuple[float, float, str]] = []
    prev_end_s = -1.0
    for item in entries:
        if not isinstance(item, dict):
            continue
        txt = str(item.get("text") or "").strip()
        if not txt:
            continue
        try:
            start_ms = float(item.get("start"))
            dur_ms = float(item.get("duration"))
        except (TypeError, ValueError):
            continue
        start_s = start_ms / 1000.0
        dur_s = dur_ms / 1000.0
        if start_s < 0.0 or dur_s < float(min_sec) or dur_s > float(max_sec):
            continue
        if start_s < prev_end_s - 0.05:
            continue
        non_ws = re.sub(r"\s+", "", txt)
        if not non_ws:
            continue
        bn_chars = len(_YODAS_BN_RE.findall(non_ws))
        if (bn_chars / float(len(non_ws))) < float(min_bn_ratio):
            continue
        end_s = start_s + dur_s
        parsed.append((start_s, end_s, txt))
        prev_end_s = end_s
    return parsed


def _decode_audio_bytes_ffmpeg_fallback(raw_bytes: bytes, *, sr: int = 16000):
    """Decode WAV/FLAC/OGG/Opus/M4A/MP3 bytes to mono float32 waveform at target sample rate."""
    import numpy as np

    try:
        import soundfile as sf

        wav, src_sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
        if getattr(wav, "ndim", 1) > 1:
            wav = np.mean(wav, axis=1)
        wav = np.asarray(wav, dtype=np.float32)
        if src_sr != sr and wav.size > 0:
            import librosa

            wav = librosa.resample(wav, orig_sr=int(src_sr), target_sr=int(sr)).astype(np.float32, copy=False)
        if wav.size > 0:
            return wav, float(wav.size) / float(sr)
    except Exception:
        pass

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        return None, 0.0
    try:
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                "pipe:0",
                "-f",
                "wav",
                "-ac",
                "1",
                "-ar",
                str(int(sr)),
                "pipe:1",
            ],
            input=raw_bytes,
            capture_output=True,
            timeout=90,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            return None, 0.0
        import soundfile as sf

        wav, src_sr = sf.read(io.BytesIO(proc.stdout), dtype="float32", always_2d=False)
        if getattr(wav, "ndim", 1) > 1:
            wav = np.mean(wav, axis=1)
        wav = np.asarray(wav, dtype=np.float32)
        if wav.size == 0:
            return None, 0.0
        return wav, float(wav.size) / float(src_sr or sr)
    except Exception:
        return None, 0.0


def _load_asr_helpers():
    from scripts.v3.train_asr_v3 import (
        _apply_telephony_noise,
        _decode_wav_bytes,
        _hf_call_retry,
        _hf_download_retry,
        _is_retryable_hf_exc,
        canonicalize_bangla_target,
        normalize_eval_text,
    )
    return (
        _apply_telephony_noise,
        _decode_wav_bytes,
        _hf_call_retry,
        _hf_download_retry,
        _is_retryable_hf_exc,
        canonicalize_bangla_target,
        normalize_eval_text,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target-repo", default="muhib-karim/shobdo-v3-asr-corpus")
    p.add_argument("--out-dir", type=Path, default=Path("/content/v3_out"))
    p.add_argument("--work-dir", type=Path, default=Path("/content/v3_corpus_pack"))
    p.add_argument("--shard-size", type=int, default=5000)
    p.add_argument("--eval-n", type=int, default=100)
    p.add_argument("--max-subak-shards", type=int, default=47)
    p.add_argument("--max-shrutilipi", type=int, default=120000)
    p.add_argument("--max-cv", type=int, default=44000)
    p.add_argument("--max-ben10", type=int, default=12000)
    p.add_argument("--max-telecom", type=int, default=17000)
    p.add_argument("--max-banglish", type=int, default=5500)
    p.add_argument("--max-indictts", type=int, default=10000)
    p.add_argument("--include-fleurs-train", action="store_true")
    p.add_argument("--include-fleurs-r", action="store_true", help="Include google/fleurs-r bn_in train+dev audio (leak-guarded vs held_texts).")
    p.add_argument("--reuse-existing-eval", action="store_true", help="Preserve locked eval/*.parquet verbatim from target_repo while expanding train shards.")
    p.add_argument("--append-existing", action="store_true", help="Preserve existing corpus_manifest.json, eval/*.parquet, and train/shard_*.parquet while appending named ext_<source>_XXXX.parquet shards.")
    p.add_argument("--max-kathbath", type=int, default=0)
    p.add_argument("--max-indicvoices-r", type=int, default=0)
    p.add_argument("--max-rasa", type=int, default=0)
    p.add_argument("--max-vaani", type=int, default=0)
    p.add_argument("--max-vaani-shards", type=int, default=180)
    p.add_argument("--vaani-max-minutes", type=float, default=110.0)
    p.add_argument("--max-bangla10k", type=int, default=0)
    p.add_argument("--max-yodas31", type=int, default=0)
    p.add_argument("--max-yodas31-shards", type=int, default=14)
    p.add_argument("--yodas31-start-shard", type=int, default=0, help="Offset into the deterministic shuffled YODAS 3.1 bn metadata shard list (for append continuations).")
    p.add_argument("--yodas31-max-minutes", type=float, default=135.0)
    p.add_argument("--max-vaani-ext", type=int, default=0)
    p.add_argument("--vaani-ext-start-shard", type=int, default=180)
    p.add_argument("--max-vaani-ext-shards", type=int, default=300)
    p.add_argument("--vaani-ext-max-minutes", type=float, default=90.0)
    p.add_argument("--max-indicvoices", type=int, default=0)
    p.add_argument("--upload-batch-shards", type=int, default=16, help="In full-pack mode, upload and delete local train/shard_*.parquet every N shards to cap disk usage (0 disables).")
    p.add_argument("--force", action="store_true", help="Rebuild and overwrite even if corpus_manifest.json exists.")
    p.add_argument("--dry-run", action="store_true")
    return p


def _write_parquet_shard(rows: list[dict[str, Any]], out_path: Path) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq

    out_path.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema([
        ("id", pa.string()),
        ("text", pa.string()),
        ("norm", pa.string()),
        ("dur", pa.float32()),
        ("source", pa.string()),
        ("audio_bytes", pa.binary()),
    ])
    table = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(table, str(out_path), compression="snappy")
    del table
    return out_path


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        summary = {
            "track": "asr_corpus",
            "dry_run": True,
            "target_repo": args.target_repo,
            "total_utts": 0,
            "total_hours": 0.0,
            "shard_count": 0,
            "eval_counts": {
                "fleurs_bn_test": args.eval_n,
                "subakko_bd_test": args.eval_n,
                "subakko_noisy_5db": args.eval_n,
                "ben10_dialect_test": args.eval_n,
                "commonvoice_bn_test": args.eval_n,
            },
            "source_counts": {},
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        (out_dir / "eval_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        print(f"[corpus-pack] Dry-run OK -> {out_dir / 'eval_metrics.json'}", flush=True)
        return 0

    _ensure_deps()
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi

    (
        _apply_telephony_noise,
        _decode_wav_bytes,
        _hf_call_retry,
        _hf_download_retry,
        _is_retryable_hf_exc,
        canonicalize_bangla_target,
        normalize_eval_text,
    ) = _load_asr_helpers()

    hf_tok = _hf_write_token()
    api = HfApi(token=hf_tok)
    api.create_repo(args.target_repo, repo_type="dataset", private=False, exist_ok=True)

    if not args.force and not args.reuse_existing_eval and not args.append_existing:
        try:
            rfiles = set(_hf_call_retry(api.list_repo_files, args.target_repo, repo_type="dataset", label=f"list {args.target_repo}"))
            if "corpus_manifest.json" in rfiles and any(f.startswith("train/shard_") for f in rfiles):
                mp = _hf_download_retry(args.target_repo, "corpus_manifest.json", repo_type="dataset", local_dir=str(args.work_dir / "_existing"))
                existing = json.loads(mp.read_text(encoding="utf-8"))
                if int(existing.get("total_utts") or 0) >= 50000:
                    (out_dir / "eval_metrics.json").write_text(json.dumps(existing, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
                    print(f"[corpus-pack] Existing packed corpus found ({existing.get('total_utts')} utts, {existing.get('total_hours')}h); skipping rebuild.", flush=True)
                    return 0
        except Exception:
            pass

    work_dir = Path(args.work_dir)
    raw_tmp = work_dir / "_raw"
    pack_dir = work_dir / "repo_upload"
    raw_tmp.mkdir(parents=True, exist_ok=True)
    pack_dir.mkdir(parents=True, exist_ok=True)

    reuse_eval_mode = bool(args.reuse_existing_eval or args.append_existing)
    base_manifest: dict[str, Any] = {}
    base_source_counts: dict[str, int] = {}
    base_source_hours: dict[str, float] = {}
    base_utts = 0
    base_hours = 0.0
    if args.append_existing:
        try:
            mp_base = _hf_download_retry(
                args.target_repo,
                "corpus_manifest.json",
                repo_type="dataset",
                local_dir=str(raw_tmp / "_existing_manifest"),
            )
            base_manifest = json.loads(Path(mp_base).read_text(encoding="utf-8"))
            base_source_counts = {str(k): int(v) for k, v in (base_manifest.get("source_counts") or {}).items()}
            base_source_hours = {str(k): float(v) for k, v in (base_manifest.get("source_hours") or {}).items()}
            base_utts = int(base_manifest.get("total_utts") or sum(base_source_counts.values()))
            base_hours = float(base_manifest.get("total_hours") or 0.0)
            print(
                f"[corpus-pack] Append mode seeded from {args.target_repo}: "
                f"base_utts={base_utts}, base_hours={base_hours:.2f}h, sources={sorted(base_source_counts.keys())}",
                flush=True,
            )
        except Exception as exc_bm:
            print(f"[corpus-pack] append-existing base manifest warning: {exc_bm}", flush=True)

    eval_rows: dict[str, list[dict[str, Any]]] = {
        "fleurs_bn_test": [],
        "subakko_bd_test": [],
        "subakko_noisy_5db": [],
        "ben10_dialect_test": [],
        "commonvoice_bn_test": [],
    }
    eval_counts_override: dict[str, int] = {}
    reused_eval = False
    held_texts: set[str] = set()
    uid = 0

    if reuse_eval_mode:
        try:
            rfiles_ev = sorted(
                f for f in _hf_call_retry(api.list_repo_files, args.target_repo, repo_type="dataset", label=f"list eval {args.target_repo}")
                if f.startswith("eval/") and f.endswith(".parquet")
            )
            if len(rfiles_ev) >= 5:
                (pack_dir / "eval").mkdir(parents=True, exist_ok=True)
                for rel_ev in rfiles_ev:
                    ep = _hf_download_retry(args.target_repo, rel_ev, repo_type="dataset", local_dir=str(raw_tmp / "_reused_eval"))
                    dst_ev = pack_dir / "eval" / Path(rel_ev).name
                    shutil.copy2(ep, dst_ev)
                    sp_name = Path(rel_ev).stem
                    etbl = pq.read_table(dst_ev, columns=["text", "norm"])
                    eval_counts_override[sp_name] = int(etbl.num_rows)
                    for row_ev in etbl.to_pylist():
                        txt_ev = unicodedata.normalize("NFC", str(row_ev.get("text") or "").strip())
                        norm_ev = normalize_eval_text(str(row_ev.get("norm") or txt_ev))
                        if norm_ev:
                            held_texts.add(norm_ev)
                        if txt_ev:
                            held_texts.add(normalize_eval_text(canonicalize_bangla_target(txt_ev)))
                    del etbl
                reused_eval = True
                print(
                    f"[corpus-pack] Reused {len(rfiles_ev)} locked eval splits verbatim "
                    f"(counts={eval_counts_override}, held_texts={len(held_texts)})",
                    flush=True,
                )
        except Exception as exc_ev:
            print(f"[corpus-pack] reuse_existing_eval warning ({exc_ev}); falling back to fresh eval build", flush=True)

    def _add_eval(split: str, wav, text: str, dur: float) -> None:
        nonlocal uid
        clean = unicodedata.normalize("NFC", str(text or "").strip())
        norm = normalize_eval_text(clean)
        if not norm or len(norm) < 2:
            return
        eval_rows[split].append({
            "id": f"eval_{split}_{uid:06d}",
            "text": clean,
            "norm": norm,
            "dur": float(round(dur, 2)),
            "source": split,
            "audio_bytes": _encode_flac_bytes(wav),
        })
        uid += 1
        held_texts.add(norm)
        held_texts.add(normalize_eval_text(canonicalize_bangla_target(clean)))

    # 1. Held-out FLEURS bn_in test
    if not reused_eval:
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
                    _add_eval("fleurs_bn_test", wav, txt, dur)
            if len(eval_rows["fleurs_bn_test"]) >= args.eval_n:
                break
        del tbl
        fl_pq.unlink(missing_ok=True)
        print(f"[corpus-pack] fleurs_bn_test: {len(eval_rows['fleurs_bn_test'])}", flush=True)

    # 2. SUBAK.KO test + noisy 5 dB (and train file list when needed)
    sub_files: list[str] = []
    if (not reused_eval) or args.max_subak_shards > 0:
        sub_files = sorted(f for f in _hf_call_retry(api.list_repo_files, "SUST-CSE-Speech/SUBAK.KO", repo_type="dataset", label="list SUBAK.KO") if f.startswith("data/") and f.endswith(".parquet"))
    if not reused_eval:
        noisy_rng = random.Random(20261217)
        for rel in [f for f in sub_files if "/test-" in f][:1]:
            lp = _hf_download_retry("SUST-CSE-Speech/SUBAK.KO", rel, repo_type="dataset", local_dir=str(raw_tmp))
            tbl = pq.read_table(lp)
            for row in tbl.to_pylist():
                if "yt" in str(row.get("file_path") or "").lower():
                    continue
                txt, aud = str(row.get("transcription") or row.get("text") or ""), row.get("audio")
                if txt and isinstance(aud, dict) and aud.get("bytes"):
                    wav, dur = _decode_wav_bytes(aud["bytes"], max_sec=60.0, drop_over_max=False)
                    if wav is not None:
                        _add_eval("subakko_bd_test", wav, txt, dur)
                        nwav = _apply_telephony_noise(wav, noisy_rng, snr_db=5.0)
                        _add_eval("subakko_noisy_5db", nwav, txt, dur)
                if len(eval_rows["subakko_bd_test"]) >= args.eval_n:
                    break
            del tbl
            lp.unlink(missing_ok=True)
        print(f"[corpus-pack] subakko_bd_test: {len(eval_rows['subakko_bd_test'])}", flush=True)

    # 3. CommonVoice 17.0 held-out test
    if not reused_eval:
        cv17_files = sorted(_hf_call_retry(api.list_repo_files, "fsicoli/common_voice_17_0", repo_type="dataset", label="list cv17"))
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
        for tar_rel in [f for f in cv17_files if f.startswith("audio/bn/test/") and f.endswith(".tar")]:
            if len(eval_rows["commonvoice_bn_test"]) >= min(args.eval_n, 100):
                break
            tp = _hf_download_retry("fsicoli/common_voice_17_0", tar_rel, repo_type="dataset", local_dir=str(raw_tmp))
            try:
                with tarfile.open(tp, "r:*") as tf:
                    for mem in tf:
                        if len(eval_rows["commonvoice_bn_test"]) >= min(args.eval_n, 100):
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
                                _add_eval("commonvoice_bn_test", wav, sent, dur)
            finally:
                tp.unlink(missing_ok=True)
        print(f"[corpus-pack] commonvoice_bn_test: {len(eval_rows['commonvoice_bn_test'])}", flush=True)

    # 4. Ben-10 held-out eval + train pool
    ben10_train_buf: list[tuple[Any, str, float]] = []
    ben10_valid_wavs: list[str] = []
    if (not reused_eval) or args.max_ben10 > 0:
        all_ben10_files = _hf_call_retry(api.list_repo_files, "bengaliAI/Ben-10", repo_type="dataset", label="list Ben-10")
        ben10_wavs = [fn for fn in all_ben10_files if (fn.startswith("train/folder_1/") or fn.startswith("train/folder_2/")) and fn.endswith(".wav")]
        ben10_valid_wavs = [fn for fn in all_ben10_files if fn.startswith("valid/") and fn.endswith(".wav")]
        wav_set = set(ben10_wavs)
        wav_map = {fn.split("/")[-1]: fn for fn in ben10_wavs}
        pairs: list[tuple[str, str]] = []
        for csv_rel in ("train/folder_1/train.csv", "train/folder_2/train.csv"):
            try:
                folder_dir = csv_rel.rsplit("/", 1)[0]
                csv_url = "https://huggingface.co/datasets/bengaliAI/Ben-10/resolve/main/" + urllib.parse.quote(csv_rel)
                with urllib.request.urlopen(urllib.request.Request(csv_url, headers=_hf_auth_headers()), timeout=30) as resp:
                    csv_txt = resp.read().decode("utf-8-sig", errors="replace")
                for row in csv.DictReader(io.StringIO(csv_txt)):
                    raw_fn = str(row.get("file_name") or row.get("filename") or row.get("file") or row.get("path") or "").strip()
                    base_fn = raw_fn.split("/")[-1]
                    repo_fn = next((c for c in (f"{folder_dir}/{raw_fn}", f"{folder_dir}/{base_fn}", f"{folder_dir}/{base_fn}.wav", wav_map.get(base_fn), wav_map.get(f"{base_fn}.wav")) if c and c in wav_set), None)
                    txt = canonicalize_bangla_target(str(row.get("transcripts") or row.get("sentence") or row.get("text") or row.get("transcript") or ""))
                    norm = normalize_eval_text(txt)
                    if repo_fn and len(norm) >= 3 and norm not in held_texts:
                        pairs.append((repo_fn, txt))
            except Exception:
                continue
        random.Random(20261217).shuffle(pairs)
        ben10_eval_n = 0 if reused_eval else min(args.eval_n, 100)
        pairs = pairs[: min(len(pairs), ben10_eval_n + args.max_ben10 + 160)]

        def _fetch_ben10(pair: tuple[str, str]):
            url = "https://huggingface.co/datasets/bengaliAI/Ben-10/resolve/main/" + urllib.parse.quote(pair[0])
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(urllib.request.Request(url, headers=_hf_auth_headers()), timeout=20) as resp:
                        raw = resp.read()
                    wav, dur = _decode_wav_bytes(raw, max_sec=60.0, drop_over_max=False)
                    return (wav, pair[1], dur) if wav is not None else None
                except Exception as exc:
                    if attempt >= 3:
                        break
                    is_429 = _is_retryable_hf_exc(exc) and ("429" in str(exc).lower() or getattr(exc, "code", None) == 429)
                    time.sleep(min(20.0, 1.5 * (2 ** attempt)) if is_429 else 0.35)
            return None

        # Lock ben10_dialect_test first, keep remaining decoded pairs for training
        with ThreadPoolExecutor(max_workers=12) as pool:
            for ci in range(0, len(pairs), 200):
                if len(eval_rows["ben10_dialect_test"]) >= ben10_eval_n and len(ben10_train_buf) >= args.max_ben10:
                    break
                futs = [pool.submit(_fetch_ben10, pr) for pr in pairs[ci : ci + 200]]
                for fut in futs:
                    res = fut.result()
                    if res is None:
                        continue
                    wav, txt, dur = res
                    norm = normalize_eval_text(txt)
                    if len(eval_rows["ben10_dialect_test"]) < ben10_eval_n and norm not in held_texts:
                        _add_eval("ben10_dialect_test", wav, txt, dur)
                    elif len(ben10_train_buf) < args.max_ben10 and dur <= 29.5 and norm not in held_texts:
                        ben10_train_buf.append((wav, txt, dur))
                print(
                    f"[corpus-pack] Ben-10 progress: eval={len(eval_rows['ben10_dialect_test'])}/{ben10_eval_n} "
                    f"train={len(ben10_train_buf)}/{args.max_ben10}",
                    flush=True,
                )

    # Write & upload eval shards FIRST (skipped when reusing locked eval verbatim)
    if not reused_eval:
        for sp, rows in eval_rows.items():
            _write_parquet_shard(rows, pack_dir / "eval" / f"{sp}.parquet")

    shard_buf: list[dict[str, Any]] = []
    shard_idx = 0
    src_shard_counts: dict[str, int] = {}
    total_utts = 0
    total_sec = 0.0
    source_counts: dict[str, int] = {}
    source_sec: dict[str, float] = {}
    shard_size = max(500, int(args.shard_size))
    upload_batch_shards = max(0, int(args.upload_batch_shards))
    batch_uploaded_any = False

    def _upload_and_prune_full_batch(*, final: bool = False) -> None:
        nonlocal batch_uploaded_any
        if args.append_existing:
            return
        train_dir = pack_dir / "train"
        local_shards = sorted(train_dir.glob("shard_*.parquet")) if train_dir.is_dir() else []
        if not local_shards and not final:
            return
        if local_shards:
            print(
                f"[corpus-pack] Batched upload: {len(local_shards)} shard(s) through "
                f"shard_{max(0, shard_idx - 1):04d} (total_utts={total_utts}, hours={total_sec/3600.0:.1f}h)",
                flush=True,
            )
            _hf_call_retry(
                api.upload_folder,
                folder_path=str(train_dir),
                path_in_repo="train",
                repo_id=args.target_repo,
                repo_type="dataset",
                allow_patterns=["shard_*.parquet"],
                commit_message=f"Upload corpus shards batch through shard_{max(0, shard_idx - 1):04d} ({total_utts} utts, {total_sec/3600.0:.1f}h)",
                label=f"upload shard batch {shard_idx}",
            )
            batch_uploaded_any = True
            for lp_rm in local_shards:
                lp_rm.unlink(missing_ok=True)
            gc.collect()
            try:
                free_gb = shutil.disk_usage(work_dir).free / (1024 ** 3)
                print(
                    f"[corpus-pack] Pruned {len(local_shards)} local shard(s) | free_disk={free_gb:.1f} GB",
                    flush=True,
                )
            except Exception:
                print(f"[corpus-pack] Pruned {len(local_shards)} local shard(s)", flush=True)

    def _flush_shard(prefix: str = "shard") -> None:
        nonlocal shard_buf, shard_idx
        if not shard_buf:
            return
        if args.append_existing and prefix != "shard":
            s_idx = src_shard_counts.get(prefix, 0)
            sp_path = pack_dir / "train" / f"{prefix}_{s_idx:04d}.parquet"
            src_shard_counts[prefix] = s_idx + 1
        else:
            sp_path = pack_dir / "train" / f"{prefix}_{shard_idx:04d}.parquet"
        _write_parquet_shard(shard_buf, sp_path)
        print(f"[corpus-pack] Wrote {sp_path.name} ({len(shard_buf)} rows, total_utts={total_utts}, hours={total_sec/3600.0:.1f}h)", flush=True)
        shard_buf = []
        shard_idx += 1
        gc.collect()
        if not args.append_existing and prefix == "shard" and upload_batch_shards > 0:
            train_dir = pack_dir / "train"
            if train_dir.is_dir() and len(list(train_dir.glob("shard_*.parquet"))) >= upload_batch_shards:
                _upload_and_prune_full_batch(final=False)

    def _push_train(wav, text: str, source: str, dur: float, *, shard_prefix: str = "shard") -> bool:
        nonlocal uid, total_utts, total_sec
        clean = canonicalize_bangla_target(text)
        norm = normalize_eval_text(clean)
        if not norm or len(norm) < 3 or len(norm) > 420 or norm in held_texts:
            return False
        rate = len(norm) / max(0.3, float(dur))
        if not (1.2 <= rate <= 38.0) or not (0.8 <= float(dur) <= 29.5):
            return False
        shard_buf.append({
            "id": f"tr_{source}_{uid:07d}" if args.append_existing else f"tr_{uid:07d}",
            "text": clean,
            "norm": norm,
            "dur": float(round(dur, 2)),
            "source": source,
            "audio_bytes": _encode_flac_bytes(wav),
        })
        uid += 1
        total_utts += 1
        total_sec += float(dur)
        source_counts[source] = source_counts.get(source, 0) + 1
        source_sec[source] = source_sec.get(source, 0.0) + float(dur)
        if len(shard_buf) >= shard_size:
            _flush_shard(shard_prefix)
        return True

    def _build_merged_manifest(*, remote_shard_count: int | None = None) -> dict[str, Any]:
        if args.append_existing:
            merged_counts = dict(base_source_counts)
            merged_hours = dict(base_source_hours)
            delta_utts = 0
            delta_hours = 0.0
            for src_k, cnt_v in source_counts.items():
                prev_cnt = base_source_counts.get(src_k, 0)
                if prev_cnt > 0 and src_k not in merged_hours:
                    delta_utts += cnt_v - prev_cnt
                else:
                    delta_utts += cnt_v - prev_cnt
                merged_counts[src_k] = cnt_v
                cur_h = round(source_sec.get(src_k, 0.0) / 3600.0, 2)
                prev_h = base_source_hours.get(src_k, 0.0)
                merged_hours[src_k] = cur_h
                delta_hours += cur_h - prev_h
            tot_u = max(0, base_utts + delta_utts)
            tot_h = round(max(0.0, base_hours + delta_hours), 2)
            sh_cnt = int(remote_shard_count) if remote_shard_count is not None else int(base_manifest.get("shard_count") or 0) + shard_idx
            return {
                "track": "asr_corpus",
                "dry_run": False,
                "target_repo": args.target_repo,
                "total_utts": tot_u,
                "total_hours": tot_h,
                "shard_count": sh_cnt,
                "eval_counts": (eval_counts_override if reused_eval else dict(base_manifest.get("eval_counts") or {})),
                "source_counts": merged_counts,
                "source_hours": merged_hours,
                "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        return {
            "track": "asr_corpus",
            "dry_run": False,
            "target_repo": args.target_repo,
            "total_utts": total_utts,
            "total_hours": round(total_sec / 3600.0, 2),
            "shard_count": shard_idx,
            "eval_counts": (eval_counts_override if reused_eval else {sp: len(rows) for sp, rows in eval_rows.items()}),
            "source_counts": source_counts,
            "source_hours": {k: round(v / 3600.0, 2) for k, v in source_sec.items()},
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }

    def _upload_and_prune_source(src_name: str) -> None:
        if not args.append_existing:
            return
        prefix = f"ext_{src_name}"
        _flush_shard(prefix)
        train_dir = pack_dir / "train"
        local_shards = sorted(train_dir.glob(f"{prefix}_*.parquet")) if train_dir.is_dir() else []
        if not local_shards:
            print(f"[corpus-pack] No new shards written for source={src_name}; skipping upload.", flush=True)
            return
        written_names = {p.name for p in local_shards}
        try:
            rfiles_now = _hf_call_retry(api.list_repo_files, args.target_repo, repo_type="dataset", label=f"list {src_name} shards")
            stale_remote = [
                f for f in rfiles_now
                if f.startswith(f"train/{prefix}_") and f.endswith(".parquet") and Path(f).name not in written_names
            ]
            for stale_f in stale_remote:
                _hf_call_retry(
                    api.delete_file,
                    path_in_repo=stale_f,
                    repo_id=args.target_repo,
                    repo_type="dataset",
                    commit_message=f"Prune stale {stale_f}",
                    label=f"delete {stale_f}",
                )
        except Exception as exc_del:
            print(f"[corpus-pack] Stale remote cleanup note ({src_name}): {exc_del}", flush=True)

        print(
            f"[corpus-pack] Incremental upload source={src_name}: {len(local_shards)} shard(s), "
            f"utts={source_counts.get(src_name, 0)}, hours={source_sec.get(src_name, 0.0)/3600.0:.2f}h",
            flush=True,
        )
        _hf_call_retry(
            api.upload_folder,
            folder_path=str(train_dir),
            path_in_repo="train",
            repo_id=args.target_repo,
            repo_type="dataset",
            allow_patterns=[f"{prefix}_*.parquet"],
            commit_message=f"Append {src_name} shards ({source_counts.get(src_name, 0)} utts, {source_sec.get(src_name, 0.0)/3600.0:.1f}h)",
            label=f"upload {src_name} shards",
        )
        try:
            rfiles_after = _hf_call_retry(api.list_repo_files, args.target_repo, repo_type="dataset", label=f"count shards after {src_name}")
            remote_sh_n = sum(1 for f in rfiles_after if f.startswith("train/") and f.endswith(".parquet"))
        except Exception:
            remote_sh_n = None
        merged = _build_merged_manifest(remote_shard_count=remote_sh_n)
        merged_txt = json.dumps(merged, indent=2, ensure_ascii=False, allow_nan=False)
        mp_local = pack_dir / "corpus_manifest.json"
        mp_local.write_text(merged_txt, encoding="utf-8")
        (out_dir / "eval_metrics.json").write_text(merged_txt, encoding="utf-8")
        _hf_call_retry(
            api.upload_file,
            path_or_fileobj=str(mp_local),
            path_in_repo="corpus_manifest.json",
            repo_id=args.target_repo,
            repo_type="dataset",
            commit_message=f"Update corpus_manifest.json after {src_name} ({merged['total_utts']} utts, {merged['total_hours']}h)",
            label=f"upload manifest {src_name}",
        )
        for lp_rm in local_shards:
            lp_rm.unlink(missing_ok=True)
        gc.collect()
        print(
            f"[corpus-pack] Pruned local {prefix}_*.parquet | merged total_utts={merged['total_utts']} total_hours={merged['total_hours']}h",
            flush=True,
        )

    for wav, txt, dur in ben10_train_buf:
        _push_train(wav, txt, "ben10", dur)
    del ben10_train_buf

    # Ben-10 valid split to training
    if source_counts.get("ben10", 0) < args.max_ben10 and ben10_valid_wavs:
        v_set = set(ben10_valid_wavs)
        v_map = {fn.split("/")[-1]: fn for fn in ben10_valid_wavs}
        v_pairs: list[tuple[str, str]] = []
        try:
            v_url = "https://huggingface.co/datasets/bengaliAI/Ben-10/resolve/main/" + urllib.parse.quote("valid/valid.csv")
            with urllib.request.urlopen(urllib.request.Request(v_url, headers=_hf_auth_headers()), timeout=30) as resp:
                v_txt = resp.read().decode("utf-8-sig", errors="replace")
            for row in csv.DictReader(io.StringIO(v_txt)):
                raw_fn = str(row.get("file_name") or row.get("filename") or row.get("file") or row.get("path") or "").strip()
                base_fn = raw_fn.split("/")[-1]
                repo_fn = next((c for c in (f"valid/{raw_fn}", f"valid/{base_fn}", f"valid/{base_fn}.wav", v_map.get(base_fn), v_map.get(f"{base_fn}.wav")) if c and c in v_set), None)
                txt = canonicalize_bangla_target(str(row.get("transcripts") or row.get("sentence") or row.get("text") or row.get("transcript") or ""))
                norm = normalize_eval_text(txt)
                if repo_fn and len(norm) >= 3 and norm not in held_texts:
                    v_pairs.append((repo_fn, txt))
        except Exception:
            v_pairs = []
        random.Random(20261217).shuffle(v_pairs)
        v_pairs = v_pairs[: max(0, args.max_ben10 - source_counts.get("ben10", 0) + 60)]
        with ThreadPoolExecutor(max_workers=12) as pool:
            for ci in range(0, len(v_pairs), 200):
                if source_counts.get("ben10", 0) >= args.max_ben10:
                    break
                for res in [f.result() for f in [pool.submit(_fetch_ben10, pr) for pr in v_pairs[ci : ci + 200]]]:
                    if res is not None and source_counts.get("ben10", 0) < args.max_ben10:
                        _push_train(res[0], res[1], "ben10", res[2])
                print(
                    f"[corpus-pack] Ben-10 valid progress: train={source_counts.get('ben10', 0)}/{args.max_ben10}",
                    flush=True,
                )

    # 5. SUBAK.KO train shards
    if args.max_subak_shards > 0:
        sub_train_files = [f for f in sub_files if "/train-" in f][: args.max_subak_shards]
        for idx_sub, rel in enumerate(sub_train_files, 1):
            lp = _hf_download_retry("SUST-CSE-Speech/SUBAK.KO", rel, repo_type="dataset", local_dir=str(raw_tmp))
            try:
                tbl = pq.read_table(lp)
                for row in tbl.to_pylist():
                    if "yt" in str(row.get("file_path") or "").lower():
                        continue
                    txt, aud = str(row.get("transcription") or row.get("text") or ""), row.get("audio")
                    if txt and isinstance(aud, dict) and aud.get("bytes"):
                        wav, dur = _decode_wav_bytes(aud["bytes"], max_sec=29.5, drop_over_max=True)
                        if wav is not None:
                            _push_train(wav, txt, "subakko", dur)
                del tbl
                pa.default_memory_pool().release_unused()
            finally:
                lp.unlink(missing_ok=True)
            if idx_sub % 4 == 0 or idx_sub == len(sub_train_files):
                print(f"[corpus-pack] SUBAK.KO shard {idx_sub}/{len(sub_train_files)}: total_utts={total_utts}", flush=True)

    # 6. IndicTTS_Bengali
    if args.max_indictts > 0:
        ind_files = sorted(f for f in _hf_call_retry(api.list_repo_files, "SPRINGLab/IndicTTS_Bengali", repo_type="dataset", label="list IndicTTS") if f.startswith("data/") and f.endswith(".parquet"))
        for rel in ind_files:
            if source_counts.get("indictts", 0) >= args.max_indictts:
                break
            lp = _hf_download_retry("SPRINGLab/IndicTTS_Bengali", rel, repo_type="dataset", local_dir=str(raw_tmp))
            try:
                tbl = pq.read_table(lp, columns=["text", "audio"])
                for txt_raw, aud in zip(tbl.column("text").to_pylist(), tbl.column("audio").to_pylist()):
                    if source_counts.get("indictts", 0) >= args.max_indictts:
                        break
                    if txt_raw and isinstance(aud, dict) and aud.get("bytes"):
                        wav, dur = _decode_wav_bytes(aud["bytes"], max_sec=29.5, drop_over_max=True)
                        if wav is not None:
                            _push_train(wav, str(txt_raw), "indictts", dur)
                del tbl
            finally:
                lp.unlink(missing_ok=True)
        print(f"[corpus-pack] IndicTTS added={source_counts.get('indictts', 0)} (total_utts={total_utts})", flush=True)

    # 7. CommonVoice 22.0 bn train + dev + validated other
    if args.max_cv > 0:
        try:
            cv22_files = sorted(_hf_call_retry(api.list_repo_files, "fsicoli/common_voice_22_0", repo_type="dataset", label="list cv22"))
            for audio_split, tsv_name in (("train", "train"), ("dev", "dev"), ("other", "validated")):
                if source_counts.get("common_voice", 0) >= args.max_cv:
                    break
                tsv_p = _hf_download_retry("fsicoli/common_voice_22_0", f"transcript/bn/{tsv_name}.tsv", repo_type="dataset", local_dir=str(raw_tmp))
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
                cv_tars = [f for f in cv22_files if f.startswith(f"audio/bn/{audio_split}/") and f.endswith(".tar")]
                if audio_split == "other":
                    cv_tars = cv_tars[:30]
                for tar_rel in cv_tars:
                    if source_counts.get("common_voice", 0) >= args.max_cv:
                        break
                    tp = _hf_download_retry("fsicoli/common_voice_22_0", tar_rel, repo_type="dataset", local_dir=str(raw_tmp))
                    try:
                        with tarfile.open(tp, "r:*") as tf:
                            for mem in tf:
                                if source_counts.get("common_voice", 0) >= args.max_cv:
                                    break
                                if not mem.isfile():
                                    continue
                                bn = mem.name.split("/")[-1]
                                if bn in cv_map:
                                    fobj = tf.extractfile(mem)
                                    if fobj is not None:
                                        wav, dur = _decode_wav_bytes(fobj.read(), max_sec=29.5, drop_over_max=True)
                                        if wav is not None:
                                            _push_train(wav, cv_map[bn], "common_voice", dur)
                    finally:
                        tp.unlink(missing_ok=True)
                print(
                    f"[corpus-pack] CV22 split={audio_split}: cv={source_counts.get('common_voice', 0)}/{args.max_cv} "
                    f"(total_utts={total_utts})",
                    flush=True,
                )
        except Exception as e:
            print(f"[corpus-pack] CV22 warning: {e}", flush=True)

    # 8. Optional FLEURS train + val
    if args.include_fleurs_train:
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
                        if wav is not None:
                            _push_train(wav, txt, "fleurs_train", dur)
                del tbl
            except Exception:
                pass
            finally:
                if fl_pq is not None:
                    fl_pq.unlink(missing_ok=True)
        print(f"[corpus-pack] FLEURS train+val added={source_counts.get('fleurs_train', 0)} (total_utts={total_utts})", flush=True)

    # 8b. Optional google/fleurs-r restored bn_in train + dev
    if args.include_fleurs_r:
        for split_fr in ("train", "dev"):
            tsv_fr: Path | None = None
            tar_fr: Path | None = None
            try:
                tsv_fr = _hf_download_retry("google/fleurs-r", f"data/bn_in/{split_fr}.tsv", repo_type="dataset", local_dir=str(raw_tmp))
                tar_fr = _hf_download_retry("google/fleurs-r", f"data/bn_in/audio/{split_fr}.tar.gz", repo_type="dataset", local_dir=str(raw_tmp))
                fr_map: dict[str, str] = {}
                for line in tsv_fr.read_text(encoding="utf-8", errors="replace").splitlines():
                    parts = line.split("\t")
                    if len(parts) >= 3:
                        fn_k = Path(parts[1]).name
                        txt_k = parts[2].strip()
                        if fn_k and txt_k and normalize_eval_text(txt_k) not in held_texts:
                            fr_map[fn_k] = txt_k
                with tarfile.open(tar_fr, "r:*") as tf:
                    for mem in tf:
                        if not mem.isfile():
                            continue
                        bn_fr = Path(mem.name).name
                        txt_fr = fr_map.get(bn_fr)
                        if not txt_fr:
                            continue
                        fobj = tf.extractfile(mem)
                        if fobj is not None:
                            wav, dur = _decode_wav_bytes(fobj.read(), max_sec=29.5, drop_over_max=True)
                            if wav is not None:
                                _push_train(wav, txt_fr, "fleurs_r", dur)
            except Exception as exc_fr:
                print(f"[corpus-pack] fleurs-r {split_fr} warning: {exc_fr}", flush=True)
            finally:
                if tsv_fr is not None:
                    tsv_fr.unlink(missing_ok=True)
                if tar_fr is not None:
                    tar_fr.unlink(missing_ok=True)
        print(f"[corpus-pack] FLEURS-R added={source_counts.get('fleurs_r', 0)} (total_utts={total_utts})", flush=True)

    # 9. Telecom Speech v1 + v2
    if args.max_telecom > 0:
        tel_seen: set[tuple[str, int]] = set()
        for tel_repo in (
            "kawshikbuet17/bengali-telecom-customer-care-speech",
            "kawshikbuet17/bengali-telecom-customer-care-speech-v2",
        ):
            if source_counts.get("telecom", 0) >= args.max_telecom:
                break
            for split_pq in ("default/train/0000.parquet", "default/validation/0000.parquet"):
                if source_counts.get("telecom", 0) >= args.max_telecom:
                    break
                tpq: Path | None = None
                try:
                    tpq = _hf_download_retry(tel_repo, split_pq, repo_type="dataset", revision="refs/convert/parquet", local_dir=str(raw_tmp))
                    tbl = pq.read_table(tpq)
                    for wav, txt, dur in _iter_parquet_audio_rows(
                        tbl,
                        text_cols=("text", "transcription", "sentence"),
                        max_needed=(args.max_telecom - source_counts.get("telecom", 0)) + 64,
                        seed=20261217,
                        normalize_fn=normalize_eval_text,
                        seen_sigs=tel_seen,
                        max_sec=29.5,
                    ):
                        if source_counts.get("telecom", 0) >= args.max_telecom:
                            break
                        _push_train(wav, txt, "telecom", dur)
                    del tbl
                except Exception as e:
                    print(f"[corpus-pack] Telecom {tel_repo} warning: {e}", flush=True)
                finally:
                    if tpq is not None:
                        tpq.unlink(missing_ok=True)
        print(f"[corpus-pack] Telecom added={source_counts.get('telecom', 0)} (total_utts={total_utts})", flush=True)

    # 10. Banglish speech
    if args.max_banglish > 0:
        bpq: Path | None = None
        try:
            bpq = _hf_download_retry("akhikhan123/BanglaEnglishMixedAsrDataset", "default/train/0000.parquet", repo_type="dataset", revision="refs/convert/parquet", local_dir=str(raw_tmp))
            tbl = pq.read_table(bpq)
            for wav, txt, dur in _iter_parquet_audio_rows(
                tbl,
                text_cols=("transcription", "text", "sentence"),
                max_needed=args.max_banglish + 64,
                seed=20261218,
                normalize_fn=normalize_eval_text,
                max_sec=29.5,
            ):
                if source_counts.get("banglish", 0) >= args.max_banglish:
                    break
                _push_train(wav, txt, "banglish", dur)
            del tbl
        except Exception as e:
            print(f"[corpus-pack] Banglish warning: {e}", flush=True)
        finally:
            if bpq is not None:
                bpq.unlink(missing_ok=True)
        print(f"[corpus-pack] Banglish added={source_counts.get('banglish', 0)} (total_utts={total_utts})", flush=True)

    # 11. amithm3/shrutilipi (~441h Bengali)
    if args.max_shrutilipi > 0:
        try:
            shr_files = sorted(
                f for f in _hf_call_retry(api.list_repo_files, "amithm3/shrutilipi", repo_type="dataset", label="list shrutilipi")
                if f.startswith("data/bn/") and f.endswith(".parquet") and ("/train-" in f or "/validation-" in f)
            )
            for idx_shr, rel in enumerate(shr_files, 1):
                if source_counts.get("shrutilipi", 0) >= args.max_shrutilipi:
                    break
                spq = _hf_download_retry("amithm3/shrutilipi", rel, repo_type="dataset", local_dir=str(raw_tmp))
                try:
                    tbl = pq.read_table(spq)
                    tcol = next((c for c in ("transcription", "text", "sentence") if c in tbl.column_names), "transcription")
                    for row in tbl.to_pylist():
                        if source_counts.get("shrutilipi", 0) >= args.max_shrutilipi:
                            break
                        txt = str(row.get(tcol) or "").strip()
                        aud = row.get("audio")
                        raw_b = aud.get("bytes") if isinstance(aud, dict) else None
                        if txt and raw_b:
                            wav, dur = _decode_wav_bytes(raw_b, max_sec=29.5, drop_over_max=True)
                            if wav is not None:
                                _push_train(wav, txt, "shrutilipi", dur)
                    del tbl
                    pa.default_memory_pool().release_unused()
                finally:
                    spq.unlink(missing_ok=True)
                if idx_shr % 10 == 0 or source_counts.get("shrutilipi", 0) >= args.max_shrutilipi:
                    print(
                        f"[corpus-pack] Shrutilipi shard {idx_shr}/{len(shr_files)}: "
                        f"shrutilipi={source_counts.get('shrutilipi', 0)}/{args.max_shrutilipi} (total_utts={total_utts})",
                        flush=True,
                    )
        except Exception as e:
            print(f"[corpus-pack] Shrutilipi warning: {e}", flush=True)

    # Flush any base-source shards before starting gated append-mode sources
    if args.append_existing and shard_buf:
        _flush_shard("shard")

    def _is_gated_exc(exc: Exception) -> bool:
        msg = f"{type(exc).__name__} {exc}".lower()
        code = getattr(exc, "code", None)
        return code in (401, 403) or "401" in msg or "403" in msg or "unauthorized" in msg or "forbidden" in msg or "gatedrepo" in msg

    # 12. ai4bharat/Kathbath (~116h bn-IN clean read speech, audio col = audio_filepath)
    if args.max_kathbath > 0:
        try:
            kb_all = sorted(
                f for f in _hf_call_retry(api.list_repo_files, "ai4bharat/Kathbath", repo_type="dataset", label="list Kathbath")
                if f.startswith("bengali/") and f.endswith(".parquet")
            )
            kb_files = [f for f in kb_all if "/train-" in f] + [f for f in kb_all if "/valid-" in f]
            kb_prefix = "ext_kathbath" if args.append_existing else "shard"
            for idx_kb, rel in enumerate(kb_files, 1):
                if source_counts.get("kathbath", 0) >= args.max_kathbath:
                    break
                kpq = _hf_download_retry("ai4bharat/Kathbath", rel, repo_type="dataset", local_dir=str(raw_tmp))
                try:
                    try:
                        tbl = pq.read_table(kpq, columns=["text", "audio_filepath"])
                    except Exception:
                        tbl = pq.read_table(kpq)
                    tcol = next((c for c in ("text", "transcription", "sentence") if c in tbl.column_names), "text")
                    acol = next((c for c in ("audio_filepath", "audio") if c in tbl.column_names), "audio_filepath")
                    for txt_raw, aud in zip(tbl.column(tcol).to_pylist(), tbl.column(acol).to_pylist()):
                        if source_counts.get("kathbath", 0) >= args.max_kathbath:
                            break
                        raw_b = aud.get("bytes") if isinstance(aud, dict) else (aud if isinstance(aud, (bytes, bytearray)) else None)
                        if txt_raw and raw_b:
                            wav, dur = _decode_wav_bytes(bytes(raw_b), max_sec=29.5, drop_over_max=True)
                            if wav is not None:
                                _push_train(wav, str(txt_raw), "kathbath", dur, shard_prefix=kb_prefix)
                    del tbl
                    pa.default_memory_pool().release_unused()
                finally:
                    kpq.unlink(missing_ok=True)
                if idx_kb % 4 == 0 or source_counts.get("kathbath", 0) >= args.max_kathbath:
                    print(
                        f"[corpus-pack] Kathbath shard {idx_kb}/{len(kb_files)}: "
                        f"kathbath={source_counts.get('kathbath', 0)}/{args.max_kathbath} (total_utts={total_utts})",
                        flush=True,
                    )
            _upload_and_prune_source("kathbath")
        except Exception as e:
            print(f"[corpus-pack] Kathbath warning: {e}", flush=True)

    # 13. ai4bharat/Rasa (~57h expressive bn-IN studio speech)
    if args.max_rasa > 0:
        try:
            rs_all = sorted(
                f for f in _hf_call_retry(api.list_repo_files, "ai4bharat/Rasa", repo_type="dataset", label="list Rasa")
                if f.startswith("Bengali/") and f.endswith(".parquet")
            )
            rs_files = [f for f in rs_all if "/train-" in f] + [f for f in rs_all if "/test-" in f]
            rs_prefix = "ext_rasa" if args.append_existing else "shard"
            for idx_rs, rel in enumerate(rs_files, 1):
                if source_counts.get("rasa", 0) >= args.max_rasa:
                    break
                rpq = _hf_download_retry("ai4bharat/Rasa", rel, repo_type="dataset", local_dir=str(raw_tmp))
                try:
                    try:
                        tbl = pq.read_table(rpq, columns=["text", "audio"])
                    except Exception:
                        tbl = pq.read_table(rpq)
                    tcol = next((c for c in ("text", "transcription", "sentence") if c in tbl.column_names), "text")
                    for txt_raw, aud in zip(tbl.column(tcol).to_pylist(), tbl.column("audio").to_pylist()):
                        if source_counts.get("rasa", 0) >= args.max_rasa:
                            break
                        raw_b = aud.get("bytes") if isinstance(aud, dict) else (aud if isinstance(aud, (bytes, bytearray)) else None)
                        if txt_raw and raw_b:
                            wav, dur = _decode_wav_bytes(bytes(raw_b), max_sec=29.5, drop_over_max=True)
                            if wav is not None:
                                _push_train(wav, str(txt_raw), "rasa", dur, shard_prefix=rs_prefix)
                    del tbl
                    pa.default_memory_pool().release_unused()
                finally:
                    rpq.unlink(missing_ok=True)
                if idx_rs % 10 == 0 or source_counts.get("rasa", 0) >= args.max_rasa:
                    print(
                        f"[corpus-pack] Rasa shard {idx_rs}/{len(rs_files)}: "
                        f"rasa={source_counts.get('rasa', 0)}/{args.max_rasa} (total_utts={total_utts})",
                        flush=True,
                    )
            _upload_and_prune_source("rasa")
        except Exception as e:
            print(f"[corpus-pack] Rasa warning: {e}", flush=True)

    # 14. ai4bharat/indicvoices_r (~112h 617-speaker bn-IN restored speech)
    if args.max_indicvoices_r > 0:
        try:
            iv_all = sorted(
                f for f in _hf_call_retry(api.list_repo_files, "ai4bharat/indicvoices_r", repo_type="dataset", label="list indicvoices_r")
                if f.startswith("Bengali/") and f.endswith(".parquet")
            )
            iv_files = [f for f in iv_all if "/train-" in f] + [f for f in iv_all if "/test-" in f]
            iv_prefix = "ext_indicvoices_r" if args.append_existing else "shard"
            for idx_iv, rel in enumerate(iv_files, 1):
                if source_counts.get("indicvoices_r", 0) >= args.max_indicvoices_r:
                    break
                ipq = _hf_download_retry("ai4bharat/indicvoices_r", rel, repo_type="dataset", local_dir=str(raw_tmp))
                try:
                    try:
                        tbl = pq.read_table(ipq, columns=["text", "audio"])
                    except Exception:
                        tbl = pq.read_table(ipq)
                    tcol = next((c for c in ("text", "normalized", "transcription") if c in tbl.column_names), "text")
                    for txt_raw, aud in zip(tbl.column(tcol).to_pylist(), tbl.column("audio").to_pylist()):
                        if source_counts.get("indicvoices_r", 0) >= args.max_indicvoices_r:
                            break
                        raw_b = aud.get("bytes") if isinstance(aud, dict) else (aud if isinstance(aud, (bytes, bytearray)) else None)
                        if txt_raw and raw_b:
                            wav, dur = _decode_wav_bytes(bytes(raw_b), max_sec=29.5, drop_over_max=True)
                            if wav is not None:
                                _push_train(wav, str(txt_raw), "indicvoices_r", dur, shard_prefix=iv_prefix)
                    del tbl
                    pa.default_memory_pool().release_unused()
                finally:
                    ipq.unlink(missing_ok=True)
                if idx_iv % 15 == 0 or source_counts.get("indicvoices_r", 0) >= args.max_indicvoices_r:
                    print(
                        f"[corpus-pack] IndicVoices-R shard {idx_iv}/{len(iv_files)}: "
                        f"indicvoices_r={source_counts.get('indicvoices_r', 0)}/{args.max_indicvoices_r} (total_utts={total_utts})",
                        flush=True,
                    )
            _upload_and_prune_source("indicvoices_r")
        except Exception as e:
            print(f"[corpus-pack] IndicVoices-R warning: {e}", flush=True)

    # 15. ARTPARK-IISc/Vaani (Bengali spontaneous speech, isTranscriptionAvailable is string "Yes"/"No")
    if args.max_vaani > 0:
        try:
            bn_re = re.compile(r"[\u0980-\u09ff]")
            vn_files = sorted(
                f for f in _hf_call_retry(api.list_repo_files, "ARTPARK-IISc/Vaani", repo_type="dataset", label="list Vaani")
                if f.startswith("audio/Bengali/") and f.endswith(".parquet")
            )
            random.Random(20261219).shuffle(vn_files)
            vn_files = vn_files[: max(1, int(args.max_vaani_shards))]
            vn_prefix = "ext_vaani" if args.append_existing else "shard"
            t_vaani_start = time.monotonic()
            for idx_vn, rel in enumerate(vn_files, 1):
                if source_counts.get("vaani", 0) >= args.max_vaani:
                    break
                if (time.monotonic() - t_vaani_start) / 60.0 >= float(args.vaani_max_minutes):
                    print(
                        f"[corpus-pack] Vaani time budget reached ({args.vaani_max_minutes:.1f}m) at shard {idx_vn - 1}/{len(vn_files)}",
                        flush=True,
                    )
                    break
                vpq = _hf_download_retry("ARTPARK-IISc/Vaani", rel, repo_type="dataset", local_dir=str(raw_tmp))
                try:
                    meta_tbl = pq.read_table(vpq, columns=["isTranscriptionAvailable", "transcript"])
                    avail_col = meta_tbl.column("isTranscriptionAvailable").to_pylist()
                    tx_col = meta_tbl.column("transcript").to_pylist()
                    match_idxs = [
                        ri for ri, (is_t, tx_v) in enumerate(zip(avail_col, tx_col))
                        if str(is_t or "").strip().lower() in ("yes", "true", "1")
                        and tx_v is not None
                        and bn_re.search(str(tx_v)) is not None
                    ]
                    del meta_tbl
                    if match_idxs:
                        sub_tbl = pq.read_table(vpq, columns=["audio", "transcript"]).take(match_idxs)
                        for aud, txt_raw in zip(sub_tbl.column("audio").to_pylist(), sub_tbl.column("transcript").to_pylist()):
                            if source_counts.get("vaani", 0) >= args.max_vaani:
                                break
                            raw_b = aud.get("bytes") if isinstance(aud, dict) else (aud if isinstance(aud, (bytes, bytearray)) else None)
                            if txt_raw and raw_b:
                                wav, dur = _decode_wav_bytes(bytes(raw_b), max_sec=29.5, drop_over_max=True)
                                if wav is not None:
                                    _push_train(wav, str(txt_raw), "vaani", dur, shard_prefix=vn_prefix)
                        del sub_tbl
                    pa.default_memory_pool().release_unused()
                finally:
                    vpq.unlink(missing_ok=True)
                if idx_vn % 15 == 0 or source_counts.get("vaani", 0) >= args.max_vaani:
                    print(
                        f"[corpus-pack] Vaani shard {idx_vn}/{len(vn_files)}: "
                        f"vaani={source_counts.get('vaani', 0)}/{args.max_vaani} (total_utts={total_utts})",
                        flush=True,
                    )
            _upload_and_prune_source("vaani")
        except Exception as e:
            print(f"[corpus-pack] Vaani warning: {e}", flush=True)

    # 16. psdn-ai/bangla-10k (STRICTLY data/preview/ ONLY; gracefully skips on HTTP 403)
    if args.max_bangla10k > 0:
        try:
            b10k_files = sorted(
                f for f in _hf_call_retry(api.list_repo_files, "psdn-ai/bangla-10k", repo_type="dataset", label="list bangla-10k")
                if f.startswith("data/preview/") and f.endswith(".parquet")
            )
            b10k_prefix = "ext_bangla10k" if args.append_existing else "shard"
            for idx_b10k, rel in enumerate(b10k_files, 1):
                if source_counts.get("bangla10k", 0) >= args.max_bangla10k:
                    break
                bpq10 = _hf_download_retry("psdn-ai/bangla-10k", rel, repo_type="dataset", local_dir=str(raw_tmp))
                try:
                    tbl = pq.read_table(bpq10)
                    for wav, txt, dur in _iter_parquet_audio_rows(
                        tbl,
                        text_cols=("transcription", "text", "sentence"),
                        max_needed=(args.max_bangla10k - source_counts.get("bangla10k", 0)) + 64,
                        seed=20261219,
                        normalize_fn=normalize_eval_text,
                        max_sec=29.5,
                    ):
                        if source_counts.get("bangla10k", 0) >= args.max_bangla10k:
                            break
                        _push_train(wav, txt, "bangla10k", dur, shard_prefix=b10k_prefix)
                    del tbl
                    pa.default_memory_pool().release_unused()
                finally:
                    bpq10.unlink(missing_ok=True)
                if idx_b10k % 10 == 0 or source_counts.get("bangla10k", 0) >= args.max_bangla10k:
                    print(
                        f"[corpus-pack] bangla-10k preview shard {idx_b10k}/{len(b10k_files)}: "
                        f"bangla10k={source_counts.get('bangla10k', 0)}/{args.max_bangla10k}",
                        flush=True,
                    )
            _upload_and_prune_source("bangla10k")
        except Exception as e:
            if _is_gated_exc(e):
                print("[corpus-pack] psdn-ai/bangla-10k still gated (403); skipping cleanly", flush=True)
            else:
                print(f"[corpus-pack] psdn-ai/bangla-10k warning: {e}", flush=True)

    # 17. espnet/yodas3.1 (CC-BY-4.0 Bengali YouTube speech, strict transcript_lang=bn & locale_lang=bn)
    if args.max_yodas31 > 0:
        try:
            y3_all = sorted(
                f for f in _hf_call_retry(api.list_repo_files, "espnet/yodas3.1", repo_type="dataset", label="list yodas3.1")
                if f.startswith("data/bn/metadata/") and f.endswith(".parquet")
            )
            random.Random(20261220).shuffle(y3_all)
            y3_start = max(0, int(args.yodas31_start_shard))
            y3_selected = y3_all[y3_start : y3_start + max(1, int(args.max_yodas31_shards))]
            y3_prefix = "ext_yodas31" if args.append_existing else "shard"
            t_y3_start = time.monotonic()
            for idx_y3, meta_rel in enumerate(y3_selected, 1):
                if source_counts.get("yodas31", 0) >= args.max_yodas31:
                    break
                if (time.monotonic() - t_y3_start) / 60.0 >= float(args.yodas31_max_minutes):
                    print(
                        f"[corpus-pack] YODAS3.1 time budget reached ({args.yodas31_max_minutes:.1f}m) at shard {idx_y3 - 1}/{len(y3_selected)}",
                        flush=True,
                    )
                    break
                shard_stem = Path(meta_rel).stem
                tar_rel = f"data/bn/audio/{shard_stem}.tar"
                mpq: Path | None = None
                tar_p: Path | None = None
                try:
                    mpq = _hf_download_retry("espnet/yodas3.1", meta_rel, repo_type="dataset", local_dir=str(raw_tmp))
                    m_tbl = pq.read_table(mpq)
                    seg_index: dict[str, list[tuple[float, float, str]]] = {}
                    for row in m_tbl.to_pylist():
                        rid = str(row.get("id") or "").strip()
                        if not rid:
                            continue
                        segs = extract_yodas31_bn_segments(
                            row.get("transcript"),
                            locale_lang=str(row.get("locale_lang") or ""),
                            transcript_lang=str(row.get("transcript_lang") or ""),
                            estimated_bandwidth_hz=row.get("estimated_bandwidth_hz"),
                        )
                        if segs:
                            seg_index[rid] = segs
                    del m_tbl
                    pa.default_memory_pool().release_unused()
                    if not seg_index:
                        continue
                    tar_p = _hf_download_retry("espnet/yodas3.1", tar_rel, repo_type="dataset", local_dir=str(raw_tmp))
                    with tarfile.open(str(tar_p), "r:*") as tf:
                        for member in tf:
                            if source_counts.get("yodas31", 0) >= args.max_yodas31:
                                break
                            if not member.isfile():
                                continue
                            stem = Path(member.name).stem
                            segs = seg_index.get(stem)
                            if not segs:
                                continue
                            fobj = tf.extractfile(member)
                            if fobj is None:
                                continue
                            raw_audio = fobj.read()
                            if not raw_audio:
                                continue
                            wav_full, full_dur = _decode_audio_bytes_ffmpeg_fallback(raw_audio, sr=16000)
                            if wav_full is None or full_dur <= 0.0:
                                continue
                            total_samples = int(wav_full.shape[0])
                            for start_s, end_s, seg_txt in segs:
                                if source_counts.get("yodas31", 0) >= args.max_yodas31:
                                    break
                                s0 = max(0, int(start_s * 16000.0))
                                s1 = min(total_samples, int(end_s * 16000.0))
                                if s1 - s0 < int(0.8 * 16000.0):
                                    continue
                                seg_wav = wav_full[s0:s1]
                                seg_dur = float(s1 - s0) / 16000.0
                                _push_train(seg_wav, seg_txt, "yodas31", seg_dur, shard_prefix=y3_prefix)
                except Exception as exc_sh:
                    print(f"[corpus-pack] YODAS3.1 shard {shard_stem} warning: {exc_sh}", flush=True)
                finally:
                    if mpq is not None:
                        mpq.unlink(missing_ok=True)
                    if tar_p is not None:
                        tar_p.unlink(missing_ok=True)
                    gc.collect()
                print(
                    f"[corpus-pack] YODAS3.1 shard {idx_y3}/{len(y3_selected)} ({shard_stem}): "
                    f"yodas31={source_counts.get('yodas31', 0)}/{args.max_yodas31} (total_utts={total_utts})",
                    flush=True,
                )
                try:
                    if shutil.disk_usage(work_dir).free < 20 * (1024 ** 3):
                        _flush_shard(y3_prefix)
                except Exception:
                    pass
            _upload_and_prune_source("yodas31")
        except Exception as e:
            print(f"[corpus-pack] YODAS3.1 warning: {e}", flush=True)

    # 18. ARTPARK-IISc/Vaani extended slice (disjoint from first 180 shards packed in section 15)
    if args.max_vaani_ext > 0:
        try:
            bn_re_ext = re.compile(r"[\u0980-\u09ff]")
            vn_ext_files = sorted(
                f for f in _hf_call_retry(api.list_repo_files, "ARTPARK-IISc/Vaani", repo_type="dataset", label="list Vaani ext")
                if f.startswith("audio/Bengali/") and f.endswith(".parquet")
            )
            random.Random(20261219).shuffle(vn_ext_files)
            st_i = max(0, int(args.vaani_ext_start_shard))
            vn_ext_files = vn_ext_files[st_i : st_i + max(1, int(args.max_vaani_ext_shards))]
            vn_ext_prefix = "ext_vaani_ext" if args.append_existing else "shard"
            t_vne_start = time.monotonic()
            for idx_ve, rel in enumerate(vn_ext_files, 1):
                if source_counts.get("vaani_ext", 0) >= args.max_vaani_ext:
                    break
                if (time.monotonic() - t_vne_start) / 60.0 >= float(args.vaani_ext_max_minutes):
                    print(
                        f"[corpus-pack] Vaani-ext time budget reached ({args.vaani_ext_max_minutes:.1f}m) at shard {idx_ve - 1}/{len(vn_ext_files)}",
                        flush=True,
                    )
                    break
                vpq_e = _hf_download_retry("ARTPARK-IISc/Vaani", rel, repo_type="dataset", local_dir=str(raw_tmp))
                try:
                    meta_tbl = pq.read_table(vpq_e, columns=["isTranscriptionAvailable", "transcript"])
                    avail_col = meta_tbl.column("isTranscriptionAvailable").to_pylist()
                    tx_col = meta_tbl.column("transcript").to_pylist()
                    match_idxs = [
                        ri for ri, (is_t, tx_v) in enumerate(zip(avail_col, tx_col))
                        if str(is_t or "").strip().lower() in ("yes", "true", "1")
                        and tx_v is not None
                        and bn_re_ext.search(str(tx_v)) is not None
                    ]
                    del meta_tbl
                    if match_idxs:
                        sub_tbl = pq.read_table(vpq_e, columns=["audio", "transcript"]).take(match_idxs)
                        for aud, txt_raw in zip(sub_tbl.column("audio").to_pylist(), sub_tbl.column("transcript").to_pylist()):
                            if source_counts.get("vaani_ext", 0) >= args.max_vaani_ext:
                                break
                            raw_b = aud.get("bytes") if isinstance(aud, dict) else (aud if isinstance(aud, (bytes, bytearray)) else None)
                            if txt_raw and raw_b:
                                wav, dur = _decode_wav_bytes(bytes(raw_b), max_sec=29.5, drop_over_max=True)
                                if wav is not None:
                                    _push_train(wav, str(txt_raw), "vaani_ext", dur, shard_prefix=vn_ext_prefix)
                        del sub_tbl
                    pa.default_memory_pool().release_unused()
                finally:
                    vpq_e.unlink(missing_ok=True)
                if idx_ve % 15 == 0 or source_counts.get("vaani_ext", 0) >= args.max_vaani_ext:
                    print(
                        f"[corpus-pack] Vaani-ext shard {idx_ve}/{len(vn_ext_files)}: "
                        f"vaani_ext={source_counts.get('vaani_ext', 0)}/{args.max_vaani_ext} (total_utts={total_utts})",
                        flush=True,
                    )
            _upload_and_prune_source("vaani_ext")
        except Exception as e:
            print(f"[corpus-pack] Vaani-ext warning: {e}", flush=True)

    # 19. ai4bharat/IndicVoices (auto-gated CC-BY-4.0; gracefully skips on HTTP 401/403)
    if args.max_indicvoices > 0:
        try:
            ivf_all = sorted(
                f for f in _hf_call_retry(api.list_repo_files, "ai4bharat/IndicVoices", repo_type="dataset", label="list IndicVoices")
                if f.startswith("bengali/train-") and f.endswith(".parquet")
            )
            ivf_prefix = "ext_indicvoices" if args.append_existing else "shard"
            for idx_ivf, rel in enumerate(ivf_all, 1):
                if source_counts.get("indicvoices", 0) >= args.max_indicvoices:
                    break
                ipq_f = _hf_download_retry("ai4bharat/IndicVoices", rel, repo_type="dataset", local_dir=str(raw_tmp))
                try:
                    tbl = pq.read_table(ipq_f)
                    tcol = next((c for c in ("normalized", "text", "verbatim", "transcription") if c in tbl.column_names), "text")
                    acol = next((c for c in ("audio_filepath", "audio") if c in tbl.column_names), "audio_filepath")
                    for txt_raw, aud in zip(tbl.column(tcol).to_pylist(), tbl.column(acol).to_pylist()):
                        if source_counts.get("indicvoices", 0) >= args.max_indicvoices:
                            break
                        raw_b = aud.get("bytes") if isinstance(aud, dict) else (aud if isinstance(aud, (bytes, bytearray)) else None)
                        if txt_raw and raw_b:
                            wav, dur = _decode_wav_bytes(bytes(raw_b), max_sec=29.5, drop_over_max=True)
                            if wav is not None:
                                _push_train(wav, str(txt_raw), "indicvoices", dur, shard_prefix=ivf_prefix)
                    del tbl
                    pa.default_memory_pool().release_unused()
                finally:
                    ipq_f.unlink(missing_ok=True)
                if idx_ivf % 10 == 0 or source_counts.get("indicvoices", 0) >= args.max_indicvoices:
                    print(
                        f"[corpus-pack] IndicVoices shard {idx_ivf}/{len(ivf_all)}: "
                        f"indicvoices={source_counts.get('indicvoices', 0)}/{args.max_indicvoices} (total_utts={total_utts})",
                        flush=True,
                    )
            _upload_and_prune_source("indicvoices")
        except Exception as e:
            if _is_gated_exc(e):
                print("[corpus-pack] ai4bharat/IndicVoices still gated (401/403); skipping cleanly", flush=True)
            else:
                print(f"[corpus-pack] ai4bharat/IndicVoices warning: {e}", flush=True)

    if args.append_existing:
        try:
            rfiles_final = _hf_call_retry(api.list_repo_files, args.target_repo, repo_type="dataset", label="list final shards")
            remote_sh_n = sum(1 for f in rfiles_final if f.startswith("train/") and f.endswith(".parquet"))
        except Exception:
            remote_sh_n = None
        summary = _build_merged_manifest(remote_shard_count=remote_sh_n)
        manifest_json = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)
        (pack_dir / "corpus_manifest.json").write_text(manifest_json, encoding="utf-8")
        (out_dir / "eval_metrics.json").write_text(manifest_json, encoding="utf-8")
        print(f"[corpus-pack] APPEND DONE ({summary['total_utts']} utts, {summary['total_hours']}h, {summary['shard_count']} shards)", flush=True)
        return 0

    _flush_shard()

    summary = _build_merged_manifest()
    manifest_json = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)
    (pack_dir / "corpus_manifest.json").write_text(manifest_json, encoding="utf-8")
    (out_dir / "eval_metrics.json").write_text(manifest_json, encoding="utf-8")

    if upload_batch_shards > 0 or batch_uploaded_any:
        _upload_and_prune_full_batch(final=True)
        try:
            rfiles_end = _hf_call_retry(api.list_repo_files, args.target_repo, repo_type="dataset", label="list final full shards")
            for rf_end in rfiles_end:
                m_sh = re.fullmatch(r"train/shard_(\d+)\.parquet", rf_end)
                if m_sh and int(m_sh.group(1)) >= shard_idx:
                    _hf_call_retry(
                        api.delete_file,
                        path_in_repo=rf_end,
                        repo_id=args.target_repo,
                        repo_type="dataset",
                        commit_message=f"Prune stale {rf_end}",
                        label=f"delete {rf_end}",
                    )
        except Exception as exc_pr:
            print(f"[corpus-pack] Stale remote shard prune note: {exc_pr}", flush=True)
        if not reused_eval and (pack_dir / "eval").is_dir():
            print(f"[corpus-pack] Uploading eval splits to {args.target_repo}...", flush=True)
            _hf_call_retry(
                api.upload_folder,
                folder_path=str(pack_dir / "eval"),
                path_in_repo="eval",
                repo_id=args.target_repo,
                repo_type="dataset",
                allow_patterns=["*.parquet"],
                commit_message=f"Upload eval splits ({total_utts} train utts, {summary['total_hours']}h)",
                label=f"upload eval {args.target_repo}",
            )
        print(f"[corpus-pack] Uploading corpus_manifest.json ({shard_idx} shards, {total_utts} utts, {summary['total_hours']}h) to {args.target_repo}...", flush=True)
        _hf_call_retry(
            api.upload_file,
            path_or_fileobj=str(pack_dir / "corpus_manifest.json"),
            path_in_repo="corpus_manifest.json",
            repo_id=args.target_repo,
            repo_type="dataset",
            commit_message=f"Pack clean-room Bangla ASR corpus ({total_utts} utts, {summary['total_hours']}h)",
            label=f"upload manifest {args.target_repo}",
        )
    else:
        print(f"[corpus-pack] Uploading {shard_idx} shards ({total_utts} utts, {summary['total_hours']}h) to {args.target_repo}...", flush=True)
        _hf_call_retry(
            api.upload_folder,
            folder_path=str(pack_dir),
            repo_id=args.target_repo,
            repo_type="dataset",
            commit_message=f"Pack clean-room Bangla ASR corpus ({total_utts} utts, {summary['total_hours']}h)",
            label=f"upload corpus {args.target_repo}",
        )
    print("[corpus-pack] DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
