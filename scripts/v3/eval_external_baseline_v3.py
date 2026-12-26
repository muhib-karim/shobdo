#!/usr/bin/env python3
"""Apples-to-apples evaluation of the current Rambler Bangla ASR baseline.

Rambler's Offline Voice Mode ships the `SayedShaun/bangla-zipformer-onnx`
INT8 Zipformer2 transducer (`zipformer-bn-v2-int8`). Its model card reports a
14.44% test WER / 4.32% CER on its own 10,485-utterance test set. This script
runs the same model on Shobdo's five locked evaluation splits with the exact
Shobdo text normalization, so the numbers are directly comparable with
autoresearch/v3_results.tsv.

Track: asr_sota_bench (outcome KEEP when at least one model runs successfully).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]


def _ensure_packages() -> None:
    missing: list[str] = []
    for mod, pkg in (
        ("numpy", "numpy"),
        ("pyarrow", "pyarrow"),
        ("jiwer", "jiwer"),
        ("soundfile", "soundfile"),
        ("huggingface_hub", "huggingface_hub"),
        ("sherpa_onnx", "sherpa-onnx"),
    ):
        try:
            __import__(mod)
        except Exception:
            missing.append(pkg)
    if missing:
        print(f"[external-eval] installing missing packages: {missing}", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)


def _hf_token() -> str | None:
    import os

    for fp in (
        os.environ.get("HF_TOKEN", ""),
        os.path.expanduser("~/.cache/huggingface/token"),
        "/root/.cache/huggingface/token",
    ):
        if fp and Path(fp).is_file():
            tok = Path(fp).read_text(encoding="utf-8").strip()
            if tok:
                return tok
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-repo", default="SayedShaun/bangla-zipformer-onnx")
    ap.add_argument("--precision", choices=("int8", "fp16", "fp32"), default="int8")
    ap.add_argument("--decoding", choices=("beam", "greedy"), default="beam")
    ap.add_argument("--corpus-repo", default="muhib-karim/shobdo-v3-asr-corpus")
    ap.add_argument("--eval-n", type=int, default=100)
    ap.add_argument("--num-threads", type=int, default=4)
    ap.add_argument("--out-dir", type=Path, default=Path("/content/v3_out"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    plan = {
        "model_repo": args.model_repo,
        "precision": args.precision,
        "decoding": args.decoding,
        "corpus_repo": args.corpus_repo,
        "eval_n": args.eval_n,
    }
    if args.dry_run:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[external-eval] DRY-RUN plan={json.dumps(plan, ensure_ascii=False)}", flush=True)
        return 0

    _ensure_packages()

    import jiwer
    import numpy as np
    import sherpa_onnx
    from huggingface_hub import snapshot_download

    from scripts.v3.train_asr_v3 import (
        _load_pcm16,
        _split_eval_windows,
        _stitch_chunk_texts,
        build_datasets,
        canonicalize_bangla_target,
        normalize_eval_text,
    )

    tok = _hf_token()
    print(f"[external-eval] downloading {args.model_repo} precision={args.precision}", flush=True)
    model_dir = snapshot_download(
        args.model_repo,
        allow_patterns=[f"{args.precision}/*", "tokens.txt", "config.json"],
        token=tok,
    )
    rec = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=f"{model_dir}/{args.precision}/encoder.onnx",
        decoder=f"{model_dir}/{args.precision}/decoder.onnx",
        joiner=f"{model_dir}/{args.precision}/joiner.onnx",
        tokens=f"{model_dir}/tokens.txt",
        num_threads=max(1, int(args.num_threads)),
        sample_rate=16000,
        feature_dim=80,
        decoding_method="modified_beam_search" if args.decoding == "beam" else "greedy_search",
        max_active_paths=4,
    )

    cache_dir = Path("/content/v3_asr_cache")
    manifest = build_datasets(
        cache_dir,
        corpus_repo=args.corpus_repo,
        max_subak_shards=0,
        max_indictts=0,
        max_ben10=0,
        max_cv=0,
        max_telecom=0,
        max_banglish=0,
        eval_n=args.eval_n,
        eval_only=True,
    )
    eval_sets = manifest["eval"]
    print(f"[external-eval] decoding {sum(len(v) for v in eval_sets.values())} locked eval clips", flush=True)

    results: dict[str, dict[str, Any]] = {}
    for split, items in eval_sets.items():
        refs: list[str] = []
        hyps: list[str] = []
        t0 = time.monotonic()
        for idx, it in enumerate(items, 1):
            refs.append(str(it["norm"]))
            wav = _load_pcm16(Path(it["path"]))
            texts: list[str] = []
            for win in _split_eval_windows(wav, max_sec=20.0, overlap_sec=0.30):
                stream = rec.create_stream()
                stream.accept_waveform(16000, np.asarray(win, dtype=np.float32))
                rec.decode_stream(stream)
                texts.append(str(stream.result.text or ""))
            hyp = normalize_eval_text(_stitch_chunk_texts(texts)) or "<empty>"
            hyps.append(hyp)
            if idx % 25 == 0 or idx == len(items):
                print(f"[external-eval]   {split}: {idx}/{len(items)} clips", flush=True)
        if not refs:
            results[split] = {"wer_pct": 100.0, "cer_pct": 100.0, "canonical_wer_pct": 100.0, "n": 0}
            continue
        wer = float(jiwer.wer(refs, hyps)) * 100.0
        cer = float(jiwer.cer(refs, hyps)) * 100.0
        can_refs = [normalize_eval_text(canonicalize_bangla_target(r)) or r for r in refs]
        can_hyps = [normalize_eval_text(canonicalize_bangla_target(h)) or "<empty>" for h in hyps]
        can_wer = float(jiwer.wer(can_refs, can_hyps)) * 100.0
        results[split] = {
            "wer_pct": round(wer, 2),
            "cer_pct": round(cer, 2),
            "canonical_wer_pct": round(can_wer, 2),
            "n": len(refs),
        }
        print(
            f"[external-eval] {split}: wer={wer:.2f}% cer={cer:.2f}% (n={len(refs)}, {time.monotonic() - t0:.1f}s)",
            flush=True,
        )

    def _w(split: str) -> float | None:
        val = (results.get(split) or {}).get("wer_pct")
        return float(val) if isinstance(val, (int, float)) else None

    fl, sb, ns, b10, cv = (_w(k) for k in ("fleurs_bn_test", "subakko_bd_test", "subakko_noisy_5db", "ben10_dialect_test", "commonvoice_bn_test"))
    mobile_comp = round(0.50 * (fl + sb), 2) if fl is not None and sb is not None else None
    flag_comp = round(0.35 * fl + 0.35 * sb + 0.15 * ns + 0.15 * b10, 2) if None not in (fl, sb, ns, b10) else None
    mean4 = round((fl + sb + ns + b10) / 4.0, 2) if None not in (fl, sb, ns, b10) else None
    mean5 = round((fl + sb + ns + b10 + cv) / 5.0, 2) if None not in (fl, sb, ns, b10, cv) else None
    model_key = f"rambler_zipformer_{args.precision}_{args.decoding}"
    payload = {
        "track": "asr_sota_bench",
        "model": args.model_repo,
        "precision": args.precision,
        "decoding": args.decoding,
        "eval_n": args.eval_n,
        "splits": results,
        "mobile_composite_wer_pct": mobile_comp,
        "flagship_composite_wer_pct": flag_comp,
        "mean4_wer_pct": mean4,
        "mean5_wer_pct": mean5,
        "asr": {
            model_key: {
                "status": "ok",
                "model": args.model_repo,
                "precision": args.precision,
                "decoding": args.decoding,
                "mobile_composite_wer_pct": mobile_comp,
                "flagship_composite_wer_pct": flag_comp,
                "mean4_wer_pct": mean4,
                "mean5_wer_pct": mean5,
                "splits": results,
            }
        },
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "eval_metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    print(
        f"[external-eval] DONE {model_key}: mobile={mobile_comp}% flagship={flag_comp}% "
        f"mean4={mean4}% mean5={mean5}%",
        flush=True,
    )
    return 0 if any((v or {}).get("n", 0) > 0 for v in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
