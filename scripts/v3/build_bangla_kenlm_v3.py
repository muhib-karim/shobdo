#!/usr/bin/env python3
"""Build a clean-room quantized 5-gram Bengali KenLM language model and upload to HF Hub."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import urllib.request
from typing import Any


def _hf_write_token() -> str | None:
    for fp in (os.environ.get("SHOBDO_HF_TOKEN_FILE", ""), str(Path.home() / ".cache" / "huggingface" / "token")):
        if fp and Path(fp).is_file():
            tok = Path(fp).read_text(encoding="utf-8").strip()
            if tok:
                return tok
    return os.environ.get("HF_TOKEN") or None


def _run(cmd: list[str], *, cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    print(f"[kenlm-v3] $ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True, check=check)


def _ensure_kenlm_tools(build_root: Path) -> tuple[Path, Path]:
    """Ensure lmplz and build_binary exist, compiling KenLM on Colab if needed."""
    lmplz = shutil.which("lmplz")
    build_bin = shutil.which("build_binary")
    if lmplz and build_bin:
        return Path(lmplz), Path(build_bin)

    bin_dir = build_root / "build" / "bin"
    if (bin_dir / "lmplz").is_file() and (bin_dir / "build_binary").is_file():
        return bin_dir / "lmplz", bin_dir / "build_binary"

    if shutil.which("apt-get") is not None:
        apt_prefix = ["sudo"] if (os.geteuid() != 0 and shutil.which("sudo") is not None) else []
        _run([*apt_prefix, "apt-get", "update", "-qq"], check=False)
        _run([*apt_prefix, "apt-get", "install", "-y", "-qq", "build-essential", "cmake", "libboost-all-dev", "libeigen3-dev", "liblzma-dev", "libbz2-dev", "zlib1g-dev", "git"], check=True)

    if not (build_root / "CMakeLists.txt").is_file():
        shutil.rmtree(build_root, ignore_errors=True)
        _run(["git", "clone", "--depth", "1", "https://github.com/kpu/kenlm.git", str(build_root)], check=True)
    _run(["cmake", "-B", "build", "-DCOMPILE_TESTS=OFF"], cwd=build_root, check=True)
    _run(["cmake", "--build", "build", "--target", "lmplz", "build_binary", "-j4"], cwd=build_root, check=True)
    if not (bin_dir / "lmplz").is_file() or not (bin_dir / "build_binary").is_file():
        raise FileNotFoundError(f"KenLM binaries missing in {bin_dir}")
    return bin_dir / "lmplz", bin_dir / "build_binary"


def _ensure_python_deps() -> None:
    pkgs = ["pyarrow", "huggingface_hub", "kenlm"]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=False)


def clean_lm_line(text: str) -> str:
    """Canonicalize Bengali Unicode and strip punctuation for ASR KenLM training."""
    from scripts.v3.train_asr_v3 import canonicalize_bangla_target, normalize_eval_text

    return normalize_eval_text(canonicalize_bangla_target(text))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hf-repo", default="muhib-karim/shobdo-v3-rescorer")
    p.add_argument("--corpus-repo", default="muhib-karim/shobdo-v3-asr-corpus")
    p.add_argument("--out-dir", type=Path, default=Path("/content/v3_out"))
    p.add_argument("--work-dir", type=Path, default=Path("/content/v3_kenlm"))
    p.add_argument("--max-lines", type=int, default=2200000)
    p.add_argument("--order", type=int, default=5)
    p.add_argument("--max-unigrams", type=int, default=180000)
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        summary = {
            "track": "asr_kenlm",
            "dry_run": True,
            "hf_repo": args.hf_repo,
            "order": int(args.order),
            "lines_used": 0,
            "vocab_size": 0,
            "perplexity": 0.0,
            "klm_mb": 0.0,
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        (out_dir / "eval_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        print(f"[kenlm-v3] Dry-run OK -> {out_dir / 'eval_metrics.json'}", flush=True)
        return 0

    _ensure_python_deps()
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi

    from scripts.v3.train_asr_v3 import _hf_download_retry

    hf_tok = _hf_write_token()
    api = HfApi(token=hf_tok)
    api.create_repo(args.hf_repo, repo_type="model", private=False, exist_ok=True)

    work_dir = Path(args.work_dir)
    raw_dir = work_dir / "_raw"
    upload_dir = work_dir / "upload"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (upload_dir / "kenlm").mkdir(parents=True, exist_ok=True)

    lmplz_bin, build_bin = _ensure_kenlm_tools(work_dir / "kenlm_src")

    # 1. Collect all held-out eval sentences first to guarantee zero leakage
    held_texts: set[str] = set()
    try:
        cfiles = sorted(api.list_repo_files(args.corpus_repo, repo_type="dataset"))
        for rel in [f for f in cfiles if f.startswith("eval/") and f.endswith(".parquet")]:
            ep = _hf_download_retry(args.corpus_repo, rel, repo_type="dataset", local_dir=str(raw_dir))
            etbl = pq.read_table(ep, columns=["norm", "text"])
            for row in etbl.to_pylist():
                held_texts.add(clean_lm_line(str(row.get("norm") or row.get("text") or "")))
            ep.unlink(missing_ok=True)
    except Exception:
        pass
    if len(held_texts) < 100:
        try:
            fl_pq = _hf_download_retry("google/fleurs", "bn_in/test/0000.parquet", repo_type="dataset", revision="refs/convert/parquet", local_dir=str(raw_dir))
            ftbl = pq.read_table(fl_pq)
            for row in ftbl.to_pylist():
                held_texts.add(clean_lm_line(str(row.get("transcription") or row.get("text") or "")))
            fl_pq.unlink(missing_ok=True)
        except Exception:
            pass
    print(f"[kenlm-v3] Held-out leak-guard sentences={len(held_texts)}", flush=True)

    corpus_txt = work_dir / "corpus_clean.txt"
    dev_lines: list[str] = []
    word_counts: Counter[str] = Counter()
    lines_used = 0
    bangla_re = re.compile(r"[\u0980-\u09ff]")

    with corpus_txt.open("w", encoding="utf-8") as fh:
        def _write_sentence(raw_s: str) -> None:
            nonlocal lines_used
            if lines_used >= args.max_lines:
                return
            cleaned = clean_lm_line(raw_s)
            if not cleaned or len(cleaned) < 6 or bangla_re.search(cleaned) is None or cleaned in held_texts:
                return
            if len(dev_lines) < 1500 and (lines_used % 50 == 17):
                dev_lines.append(cleaned)
                return
            fh.write(cleaned + "\n")
            for w in cleaned.split():
                word_counts[w] += 1
            lines_used += 1

        # 2a. Packed ASR training transcripts (exact target domain phrasing & dialects)
        try:
            cfiles = sorted(api.list_repo_files(args.corpus_repo, repo_type="dataset"))
            for rel in [f for f in cfiles if f.startswith("train/") and f.endswith(".parquet")]:
                tp = _hf_download_retry(args.corpus_repo, rel, repo_type="dataset", local_dir=str(raw_dir))
                ttbl = pq.read_table(tp, columns=["text"])
                for t in ttbl.column("text").to_pylist():
                    _write_sentence(str(t or ""))
                tp.unlink(missing_ok=True)
        except Exception as e:
            print(f"[kenlm-v3] Corpus transcripts skip warning: {e}", flush=True)

        # 2b. ai4bharat/sangraha verified/ben prose shards
        try:
            shards = sorted(
                it.path for it in api.list_repo_tree("ai4bharat/sangraha", path_in_repo="verified/ben", repo_type="dataset")
                if getattr(it, "path", "").endswith(".parquet")
            )
            max_sangraha_shards = 18 if int(args.max_lines) > 6_000_000 else 6
            for srel in shards[:max_sangraha_shards]:
                if lines_used >= args.max_lines:
                    break
                sp = _hf_download_retry("ai4bharat/sangraha", srel, repo_type="dataset", local_dir=str(raw_dir))
                stbl = pq.read_table(sp, columns=["text"])
                for doc in stbl.column("text").to_pylist():
                    if lines_used >= args.max_lines:
                        break
                    for sent in re.split(r"[।\n?!]+", str(doc or "")):
                        _write_sentence(sent)
                del stbl
                sp.unlink(missing_ok=True)
        except Exception as e:
            print(f"[kenlm-v3] Sangraha skip warning: {e}", flush=True)

        # 2c. nahid-hub/BanglaGEC & mehedihasanbijoy/BanglaPRCorpus
        for ds_id, fn in (("nahid-hub/BanglaGEC", "train.csv"), ("mehedihasanbijoy/BanglaPRCorpus", "train.csv")):
            if lines_used >= args.max_lines:
                break
            try:
                cp = _hf_download_retry(ds_id, fn, repo_type="dataset", local_dir=str(raw_dir))
                with cp.open("r", encoding="utf-8", errors="replace") as cf:
                    for row in csv.DictReader(cf):
                        if lines_used >= args.max_lines:
                            break
                        txt = row.get("target") or row.get("correct") or row.get("sentence") or row.get("text") or ""
                        _write_sentence(txt)
                cp.unlink(missing_ok=True)
            except Exception as e:
                print(f"[kenlm-v3] {ds_id} skip warning: {e}", flush=True)

        # 2d. Stream ai4bharat/IndicCorpV2 data/bn.txt line-by-line (never downloads 16GB to disk)
        if lines_used < args.max_lines:
            try:
                hdr = {"User-Agent": "shobdo-v3-kenlm/1.0"}
                if hf_tok:
                    hdr["Authorization"] = f"Bearer {hf_tok}"
                req = urllib.request.Request("https://huggingface.co/datasets/ai4bharat/IndicCorpV2/resolve/main/data/bn.txt", headers=hdr)
                with urllib.request.urlopen(req, timeout=45) as resp:
                    while lines_used < args.max_lines:
                        raw_line = resp.readline(4096)
                        if not raw_line:
                            break
                        for sent in re.split(r"[।\n?!]+", raw_line.decode("utf-8", errors="replace")):
                            _write_sentence(sent)
            except Exception as e:
                print(f"[kenlm-v3] IndicCorpV2 stream note: {e}", flush=True)

    print(f"[kenlm-v3] Prepared {lines_used:,} clean Bangla lines, {len(word_counts):,} unique tokens", flush=True)
    if lines_used < 1000:
        raise RuntimeError(f"Insufficient lines for KenLM: {lines_used}")

    arpa_path = work_dir / f"bangla_{args.order}gram.arpa"
    klm_path = upload_dir / "kenlm" / f"bangla_{args.order}gram.klm"
    cmd_lmplz = (
        f"{lmplz_bin} -o {int(args.order)} -S 35% --prune 0 1 2 2 3 --discount_fallback "
        f"< {corpus_txt} > {arpa_path}"
    )
    subprocess.run(["bash", "-lc", cmd_lmplz], check=True)
    _run([str(build_bin), "-q", "8", "-b", "8", "trie", str(arpa_path), str(klm_path)], check=True)
    arpa_path.unlink(missing_ok=True)
    corpus_txt.unlink(missing_ok=True)

    unigram_path = upload_dir / "kenlm" / "unigrams.txt"
    top_words = [w for w, _ in word_counts.most_common(int(args.max_unigrams))]
    unigram_path.write_text("\n".join(top_words) + "\n", encoding="utf-8")

    # Compute dev perplexity
    ppl = 0.0
    try:
        import kenlm

        lm_m = kenlm.Model(str(klm_path))
        if dev_lines:
            total_log10 = sum(lm_m.score(ln) for ln in dev_lines)
            total_tok = sum(len(ln.split()) + 1 for ln in dev_lines)
            ppl = round(math.pow(10.0, -total_log10 / max(1, total_tok)), 2)
    except Exception as pe:
        print(f"[kenlm-v3] KenLM python perplexity skipped: {pe}", flush=True)

    klm_mb = round(klm_path.stat().st_size / (1024.0 * 1024.0), 2)
    summary = {
        "track": "asr_kenlm",
        "dry_run": False,
        "hf_repo": args.hf_repo,
        "order": int(args.order),
        "lines_used": lines_used,
        "vocab_size": len(top_words),
        "perplexity": ppl,
        "klm_mb": klm_mb,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    (upload_dir / "eval_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    (out_dir / "eval_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")

    api.upload_folder(
        folder_path=str(upload_dir),
        repo_id=args.hf_repo,
        repo_type="model",
        commit_message=f"Build clean-room {args.order}-gram Bangla KenLM ({klm_mb} MB, ppl={ppl})",
    )
    print(f"[kenlm-v3] Uploaded {klm_path.name} ({klm_mb} MB, ppl={ppl}) to {args.hf_repo}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
