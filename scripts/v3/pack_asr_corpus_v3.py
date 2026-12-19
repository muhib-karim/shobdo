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

    if not args.force and not args.reuse_existing_eval:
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

    if args.reuse_existing_eval:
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

    # 2. SUBAK.KO test + noisy 5 dB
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
    ben10_train_buf: list[tuple[Any, str, float]] = []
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
    total_utts = 0
    total_sec = 0.0
    source_counts: dict[str, int] = {}
    shard_size = max(500, int(args.shard_size))

    def _flush_shard() -> None:
        nonlocal shard_buf, shard_idx
        if not shard_buf:
            return
        sp_path = pack_dir / "train" / f"shard_{shard_idx:04d}.parquet"
        _write_parquet_shard(shard_buf, sp_path)
        print(f"[corpus-pack] Wrote {sp_path.name} ({len(shard_buf)} rows, total_utts={total_utts}, hours={total_sec/3600.0:.1f}h)", flush=True)
        shard_buf = []
        shard_idx += 1
        gc.collect()

    def _push_train(wav, text: str, source: str, dur: float) -> bool:
        nonlocal uid, total_utts, total_sec
        clean = canonicalize_bangla_target(text)
        norm = normalize_eval_text(clean)
        if not norm or len(norm) < 3 or len(norm) > 420 or norm in held_texts:
            return False
        rate = len(norm) / max(0.3, float(dur))
        if not (1.2 <= rate <= 38.0) or not (0.8 <= float(dur) <= 29.5):
            return False
        shard_buf.append({
            "id": f"tr_{uid:07d}",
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
        if len(shard_buf) >= shard_size:
            _flush_shard()
        return True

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

    _flush_shard()

    summary = {
        "track": "asr_corpus",
        "dry_run": False,
        "target_repo": args.target_repo,
        "total_utts": total_utts,
        "total_hours": round(total_sec / 3600.0, 2),
        "shard_count": shard_idx,
        "eval_counts": (eval_counts_override if reused_eval else {sp: len(rows) for sp, rows in eval_rows.items()}),
        "source_counts": source_counts,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    manifest_json = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)
    (pack_dir / "corpus_manifest.json").write_text(manifest_json, encoding="utf-8")
    (out_dir / "eval_metrics.json").write_text(manifest_json, encoding="utf-8")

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
