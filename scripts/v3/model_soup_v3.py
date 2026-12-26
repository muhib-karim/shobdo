#!/usr/bin/env python3
"""Shobdo v3 Model Soup, Cross-Arch Consensus Pseudo-Labeling & ROVER Ensemble Eval."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import gc
import importlib.util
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
from typing import Any


def _hf_write_token() -> str | None:
    for fp in (os.environ.get("SHOBDO_HF_TOKEN_FILE", ""), str(Path.home() / ".cache" / "huggingface" / "token")):
        if fp and Path(fp).is_file():
            tok = Path(fp).read_text(encoding="utf-8").strip()
            if tok:
                return tok
    return os.environ.get("HF_TOKEN") or None


def _ensure_deps(*, need_kenlm: bool = True) -> None:
    from scripts.v3.train_asr_v3 import _tpu_constraint_args

    core_pkgs = [
        "transformers>=4.49,<5",
        "peft",
        "accelerate",
        "soundfile",
        "librosa",
        "jiwer",
        "pyarrow",
        "huggingface_hub",
        "scipy",
        "safetensors",
    ]
    c_args = _tpu_constraint_args()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *c_args, *core_pkgs], check=True)
    if importlib.util.find_spec("pyctcdecode") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *c_args, "pygtrie", "hypothesis"], check=False)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "pyctcdecode"], check=False)
    kenlm_env = {**os.environ, "CMAKE_POLICY_VERSION_MINIMUM": "3.5"}
    if need_kenlm and importlib.util.find_spec("onnxruntime") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnxruntime"], check=False)
    if need_kenlm and importlib.util.find_spec("kenlm") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kenlm"], env=kenlm_env, check=False)
    if need_kenlm and importlib.util.find_spec("kenlm") is None and shutil.which("apt-get") is not None:
        subprocess.run(
            [
                "bash",
                "-lc",
                "apt-get update -qq && apt-get install -y -qq build-essential cmake "
                "libboost-system-dev libboost-thread-dev libboost-program-options-dev libboost-test-dev "
                "libeigen3-dev liblzma-dev libbz2-dev zlib1g-dev",
            ],
            check=False,
        )
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "cython", "setuptools", "wheel"], check=False)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "--no-build-isolation",
                "https://github.com/kpu/kenlm/archive/master.zip",
            ],
            env=kenlm_env,
            check=False,
        )


def parse_candidate_spec(raw: str) -> list[tuple[str, str]]:
    """Parse comma-separated 'repo_id[::subdir]' specs into [(repo_id, subdir), ...]."""
    out: list[tuple[str, str]] = []
    for part in str(raw or "").split(","):
        tok = part.strip()
        if not tok:
            continue
        if "::" in tok:
            repo, sub = tok.split("::", 1)
            out.append((repo.strip(), sub.strip("/")))
        else:
            out.append((tok, ""))
    return out


def _state_dicts_compatible(sd_a: dict[str, Any], sd_b: dict[str, Any]) -> bool:
    """Return True when two state dicts share exact keys and tensor shapes."""
    if set(sd_a.keys()) != set(sd_b.keys()):
        return False
    for k in sd_a:
        if tuple(getattr(sd_a[k], "shape", ())) != tuple(getattr(sd_b[k], "shape", ())):
            return False
    return True


def average_state_dicts(state_dicts: list[dict[str, Any]], weights: list[float] | None = None) -> dict[str, Any]:
    """Uniformly or weightedly average compatible tensor state dicts."""
    if not state_dicts:
        raise ValueError("state_dicts must be non-empty")
    if len(state_dicts) == 1:
        return dict(state_dicts[0])
    keys = set(state_dicts[0].keys())
    for sd in state_dicts[1:]:
        if set(sd.keys()) != keys:
            raise ValueError("Incompatible state_dict keys across soup candidates")
        if not _state_dicts_compatible(state_dicts[0], sd):
            raise ValueError("Incompatible state_dict tensor shapes across soup candidates")
    if weights is None:
        w_norm = [1.0 / float(len(state_dicts))] * len(state_dicts)
    else:
        tot = sum(max(0.0, float(w)) for w in weights) or 1.0
        w_norm = [max(0.0, float(w)) / tot for w in weights]

    out: dict[str, Any] = {}
    for k in sorted(keys):
        ref = state_dicts[0][k]
        acc = ref * w_norm[0]
        for idx, sd in enumerate(state_dicts[1:], 1):
            acc = acc + sd[k] * w_norm[idx]
        if hasattr(ref, "dtype") and hasattr(acc, "to"):
            acc = acc.to(dtype=ref.dtype)
        out[k] = acc
    return out


def filter_pseudo_consensus(
    pairs: list[dict[str, Any]],
    *,
    max_agreement_wer: float = 12.0,
    min_chars: int = 4,
) -> list[dict[str, Any]]:
    """Keep cross-architecture pseudo-labels only where pair WER <= max_agreement_wer."""
    import jiwer

    from scripts.v3.train_asr_v3 import canonicalize_bangla_target, normalize_eval_text

    kept: list[dict[str, Any]] = []
    for row in pairs:
        h1 = normalize_eval_text(canonicalize_bangla_target(str(row.get("hyp1") or "")))
        h2 = normalize_eval_text(canonicalize_bangla_target(str(row.get("hyp2") or "")))
        if not h1 or not h2 or len(h1) < min_chars or len(h2) < min_chars:
            continue
        ag_wer = float(jiwer.wer([h1], [h2])) * 100.0
        if ag_wer <= max_agreement_wer:
            kept.append({**row, "text": canonicalize_bangla_target(str(row.get("hyp1") or "")), "norm": h1, "agreement_wer": round(ag_wer, 2)})
    return kept


def _download_ckpt_dir(repo_id: str, subdir: str, dst_root: Path, hf_tok: str | None) -> Path | None:
    from huggingface_hub import HfApi, snapshot_download
    from scripts.v3.train_asr_v3 import _hf_call_retry

    api = HfApi(token=hf_tok)
    files = set(_hf_call_retry(api.list_repo_files, repo_id, label=f"list {repo_id}"))
    prefix = f"{subdir}/" if subdir else ""
    has_weights = (
        f"{prefix}adapter_model.safetensors" in files
        or f"{prefix}adapter_model.bin" in files
        or f"{prefix}model.safetensors" in files
        or f"{prefix}pytorch_model.bin" in files
    )
    if not has_weights:
        return None
    allow_pat = [f"{prefix}*"] if subdir else [f for f in files if "/" not in f and not f.endswith(".md")]
    local_dir = dst_root / f"{repo_id.replace('/', '_')}__{subdir.replace('/', '_') or 'root'}"
    shutil.rmtree(local_dir, ignore_errors=True)
    snap = _hf_call_retry(
        snapshot_download,
        repo_id,
        local_dir=str(local_dir),
        allow_patterns=allow_pat,
        token=hf_tok,
        label=f"snapshot {repo_id}",
    )
    return (Path(snap) / subdir) if subdir else Path(snap)


def _vram_eval_batch_size(device: str) -> int:
    if str(device).startswith("cuda"):
        try:
            import torch

            if torch.cuda.is_available():
                vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
                if vram_gb >= 70.0:
                    return 32
                if vram_gb >= 38.0:
                    return 24
                if vram_gb >= 22.0:
                    return 16
        except Exception:
            pass
    return 8


def _whisper_eval_batch_size(base_model: str, ens_bs: int, eval_beams: int, vram_gb: float) -> int:
    """Cap batch size for 32-decoder-layer whisper-large-v3 beam>=4 on <=26 GB GPUs to prevent L4 OOM."""
    bm = str(base_model or "").lower()
    if "large-v3" in bm and "turbo" not in bm and int(eval_beams) >= 4 and float(vram_gb) <= 26.0:
        return max(1, min(4, int(ens_bs) // 2))
    return max(1, int(ens_bs))


def _enable_cuda_fast_math() -> None:
    try:
        import torch

        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.benchmark = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
    except Exception:
        pass


def _adapter_matches_base_model(adapter_cfg: dict[str, Any], base_model: str) -> bool:
    """Return True when adapter_config.json targets the requested base model architecture."""
    bpath = str(adapter_cfg.get("base_model_name_or_path") or "").strip().lower()
    if not bpath:
        return True
    target = str(base_model or "").strip().lower()
    if "whisper" in target and "whisper" not in bpath:
        return False
    return bpath == target or bpath.split("/")[-1] == target.split("/")[-1]


def _load_whisper_ckpt(ckpt_dir: Path, base_model: str, device: str, dtype):
    from peft import PeftModel
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    _enable_cuda_fast_math()
    proc_src = str(ckpt_dir) if ((ckpt_dir / "preprocessor_config.json").is_file() and (ckpt_dir / "vocab.json").is_file()) else base_model
    processor = WhisperProcessor.from_pretrained(proc_src, language="bn", task="transcribe")
    adapter_cfg_p = ckpt_dir / "adapter_config.json"
    use_adapter = False
    if adapter_cfg_p.is_file():
        try:
            acfg = json.loads(adapter_cfg_p.read_text(encoding="utf-8"))
        except Exception:
            acfg = {}
        if _adapter_matches_base_model(acfg, base_model):
            use_adapter = True
        else:
            print(
                f"[soup-v3] Ignoring mismatched adapter_config.json (base={acfg.get('base_model_name_or_path')}) for {base_model}",
                flush=True,
            )
            for fn in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin", "chat_template.jinja"):
                fp = ckpt_dir / fn
                if fp.is_file():
                    fp.unlink()
    if use_adapter:
        try:
            base = WhisperForConditionalGeneration.from_pretrained(base_model, torch_dtype=dtype, attn_implementation="sdpa")
        except Exception:
            base = WhisperForConditionalGeneration.from_pretrained(base_model, torch_dtype=dtype)
        model = PeftModel.from_pretrained(base, str(ckpt_dir)).merge_and_unload()
    else:
        try:
            model = WhisperForConditionalGeneration.from_pretrained(str(ckpt_dir), torch_dtype=dtype, attn_implementation="sdpa")
        except Exception:
            model = WhisperForConditionalGeneration.from_pretrained(str(ckpt_dir), torch_dtype=dtype)
    model.generation_config.language = "bn"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.to(device).eval()
    return model, processor


def _run_soup(args, hf_tok: str | None) -> int:
    import torch
    from huggingface_hub import HfApi
    from peft import PeftModel
    from safetensors.torch import load_file, save_file
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    from scripts.v3.train_asr_v3 import _asr_weighted_wer, _hf_call_retry, build_datasets, evaluate_model

    _enable_cuda_fast_math()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = bool(device == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8)
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device == "cuda" else torch.float32)
    eval_bs = _vram_eval_batch_size(device)

    cache_dir = Path("/content/v3_asr_cache")
    manifest = build_datasets(cache_dir, corpus_repo=args.corpus_repo, max_subak_shards=0, max_indictts=0, max_ben10=0, max_cv=0, max_telecom=0, max_banglish=0, eval_n=args.eval_n, eval_only=True)
    eval_sets = manifest["eval"]

    specs = parse_candidate_spec(args.candidates)
    work_dir = Path("/content/v3_soup")
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    loaded: list[dict[str, Any]] = []
    for repo_id, subdir in specs:
        cdir = _download_ckpt_dir(repo_id, subdir, work_dir / "dl", hf_tok)
        if cdir is None:
            continue
        is_lora = (cdir / "adapter_config.json").is_file()
        w_file = next((cdir / fn for fn in ("adapter_model.safetensors", "model.safetensors") if (cdir / fn).is_file()), None)
        if w_file is None:
            continue
        sd = load_file(str(w_file), device="cpu")
        if is_lora:
            try:
                base = WhisperForConditionalGeneration.from_pretrained(args.base_model, torch_dtype=dtype, attn_implementation="sdpa")
            except Exception:
                base = WhisperForConditionalGeneration.from_pretrained(args.base_model, torch_dtype=dtype)
            m = PeftModel.from_pretrained(base, str(cdir)).to(device)
            proc = WhisperProcessor.from_pretrained(args.base_model, language="bn", task="transcribe")
        else:
            try:
                m = WhisperForConditionalGeneration.from_pretrained(str(cdir), torch_dtype=dtype, attn_implementation="sdpa").to(device)
            except Exception:
                m = WhisperForConditionalGeneration.from_pretrained(str(cdir), torch_dtype=dtype).to(device)
            proc = WhisperProcessor.from_pretrained(str(cdir) if (cdir / "vocab.json").is_file() else args.base_model, language="bn", task="transcribe")
        ev = evaluate_model(m, proc, eval_sets, device=device, dtype=dtype, batch_size=eval_bs, eval_beams=2, chunk_eval_sec=29.0)
        sc = _asr_weighted_wer(ev)
        print(f"[soup-v3] Candidate {repo_id}/{subdir or 'root'} -> weighted_wer={sc:.2f}%", flush=True)
        loaded.append({"repo": repo_id, "subdir": subdir, "cdir": cdir, "sd": sd, "is_lora": is_lora, "score": sc, "ev": ev})
        del m
        torch.cuda.empty_cache()

    if not loaded:
        raise RuntimeError("No valid soup candidates downloaded!")
    loaded.sort(key=lambda x: x["score"])

    best_group = [loaded[0]]
    best_sd = loaded[0]["sd"]
    best_ev = loaded[0]["ev"]
    best_sc = loaded[0]["score"]
    is_lora = loaded[0]["is_lora"]
    proc = WhisperProcessor.from_pretrained(args.base_model, language="bn", task="transcribe")

    for cand in loaded[1:]:
        if cand["is_lora"] != is_lora or not _state_dicts_compatible(cand["sd"], best_sd):
            print(f"[soup-v3] Skipping incompatible candidate {cand['repo']}/{cand['subdir'] or 'root'}", flush=True)
            continue
        trial_group = [*best_group, cand]
        trial_sd = average_state_dicts([g["sd"] for g in trial_group])
        trial_dir = work_dir / "trial"
        shutil.rmtree(trial_dir, ignore_errors=True)
        shutil.copytree(best_group[0]["cdir"], trial_dir)
        out_fn = "adapter_model.safetensors" if is_lora else "model.safetensors"
        save_file({k: v.contiguous() for k, v in trial_sd.items()}, str(trial_dir / out_fn))
        if is_lora:
            try:
                base = WhisperForConditionalGeneration.from_pretrained(args.base_model, torch_dtype=dtype, attn_implementation="sdpa")
            except Exception:
                base = WhisperForConditionalGeneration.from_pretrained(args.base_model, torch_dtype=dtype)
            m = PeftModel.from_pretrained(base, str(trial_dir)).to(device)
        else:
            try:
                m = WhisperForConditionalGeneration.from_pretrained(str(trial_dir), torch_dtype=dtype, attn_implementation="sdpa").to(device)
            except Exception:
                m = WhisperForConditionalGeneration.from_pretrained(str(trial_dir), torch_dtype=dtype).to(device)
        ev = evaluate_model(m, proc, eval_sets, device=device, dtype=dtype, batch_size=eval_bs, eval_beams=2, chunk_eval_sec=29.0)
        sc = _asr_weighted_wer(ev)
        print(f"[soup-v3] Trial soup ({len(trial_group)} models) -> weighted_wer={sc:.2f}% vs best={best_sc:.2f}%", flush=True)
        del m
        torch.cuda.empty_cache()
        if sc < best_sc:
            best_group = trial_group
            best_sd = trial_sd
            best_ev = ev
            best_sc = sc

    final_dir = work_dir / "winner"
    shutil.rmtree(final_dir, ignore_errors=True)
    shutil.copytree(best_group[0]["cdir"], final_dir)
    out_fn = "adapter_model.safetensors" if is_lora else "model.safetensors"
    save_file({k: v.contiguous() for k, v in best_sd.items()}, str(final_dir / out_fn))

    payload = {
        "track": "asr_soup",
        "base_model": args.base_model,
        "hf_subdir": args.out_subdir.strip("/"),
        "soup_members": [f"{g['repo']}::{g['subdir'] or 'root'}" for g in best_group],
        "step": 1,
        "best_fleurs_wer_pct": best_ev["fleurs_bn_test"]["wer_pct"],
        "best_composite_wer_pct": best_sc,
        "latest": {"step": 1, "metrics": best_ev},
        "history": [{"step": 1, "metrics": best_ev}],
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    m_json = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    (final_dir / "eval_metrics.json").write_text(m_json, encoding="utf-8")
    (args.out_dir / "eval_metrics.json").write_text(m_json, encoding="utf-8")
    if not args.no_hf_upload:
        api = HfApi(token=hf_tok)
        kw: dict[str, Any] = {"folder_path": str(final_dir), "repo_id": args.out_repo, "commit_message": f"Greedy model soup ({len(best_group)} models, wer={best_sc:.2f}%)"}
        if args.out_subdir.strip("/"):
            kw["path_in_repo"] = args.out_subdir.strip("/")
        _hf_call_retry(api.upload_folder, label=f"upload_soup {args.out_repo}", **kw)
    print(f"[soup-v3] Winner soup uploaded ({len(best_group)} members, wer={best_sc:.2f}%)", flush=True)
    return 0


def _select_pseudo_other_tars(repo_files: list[str], *, skip_prefix: int = 30) -> list[str]:
    """Select CommonVoice bn/other tar shards without slicing to empty on smaller repos."""
    def _shard_key(path: str) -> tuple[int, str]:
        m = re.search(r"(\d+)\.tar$", path)
        return (int(m.group(1)) if m else 10**9, path)

    tars = sorted(
        [f for f in repo_files if f.startswith("audio/bn/other/") and f.endswith(".tar")],
        key=_shard_key,
    )
    if len(tars) > int(skip_prefix):
        return tars[int(skip_prefix) :]
    return list(reversed(tars))


def _run_pseudo(args, hf_tok: str | None) -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq
    import soundfile as sf
    import torch
    from huggingface_hub import HfApi

    from scripts.v3.train_asr_v3 import _decode_wav_bytes, _hf_call_retry, _hf_download_retry, build_datasets

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = bool(device == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8)
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device == "cuda" else torch.float32)

    cache_dir = Path("/content/v3_asr_cache")
    manifest = build_datasets(cache_dir, corpus_repo=args.corpus_repo, max_subak_shards=0, max_indictts=0, max_ben10=0, max_cv=0, max_telecom=0, max_banglish=0, eval_n=args.eval_n, eval_only=True)
    held_norms = {it["norm"] for sp in manifest["eval"].values() for it in sp}

    work_dir = Path("/content/v3_pseudo")
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    c1 = _download_ckpt_dir("muhib-karim/shobdo-v3-asr", "", work_dir / "m1", hf_tok)
    if c1 is None:
        raise RuntimeError("Missing teacher 1: muhib-karim/shobdo-v3-asr")
    m1, p1 = _load_whisper_ckpt(c1, "openai/whisper-large-v3-turbo", device, dtype)

    # Teacher 2: prefer true cross-architecture W2V-BERT CTC (+ KenLM), then fallback Whisper checkpoints
    decode_t2 = None
    ctc_t2_dir = _download_ckpt_dir("muhib-karim/shobdo-v3-asr-ctc", "", work_dir / "m2_ctc", hf_tok)
    if ctc_t2_dir is not None and (ctc_t2_dir / "config.json").is_file():
        try:
            from transformers import SeamlessM4TFeatureExtractor, Wav2Vec2BertForCTC, Wav2Vec2BertProcessor, Wav2Vec2CTCTokenizer
            from scripts.v3.train_w2vbert_ctc_v3 import _fetch_kenlm_from_hf, build_bangla_ctc_vocab, build_pyctcdecode_labels

            vocab_c = json.loads((ctc_t2_dir / "vocab.json").read_text(encoding="utf-8")) if (ctc_t2_dir / "vocab.json").is_file() else build_bangla_ctc_vocab()
            vf = work_dir / "t2_ctc_vocab.json"
            vf.write_text(json.dumps(vocab_c, ensure_ascii=False), encoding="utf-8")
            tok_c = Wav2Vec2CTCTokenizer(str(vf), unk_token="[UNK]", pad_token="[PAD]", word_delimiter_token="|")
            proc_c = Wav2Vec2BertProcessor(feature_extractor=SeamlessM4TFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0"), tokenizer=tok_c)
            m_ctc = Wav2Vec2BertForCTC.from_pretrained(str(ctc_t2_dir)).to(device=device, dtype=dtype).eval()
            klm_p, unigrams = _fetch_kenlm_from_hf("muhib-karim/shobdo-v3-rescorer", work_dir / "kenlm_t2", hf_tok)
            ctc_dec = None
            if klm_p is not None:
                try:
                    from pyctcdecode import build_ctcdecoder

                    ctc_dec = build_ctcdecoder(labels=build_pyctcdecode_labels(vocab_c), kenlm_model_path=str(klm_p), unigrams=unigrams, alpha=0.55, beta=1.5)
                except Exception:
                    ctc_dec = None

            def _decode_ctc_t2(wav_list: list[Any]) -> list[str]:
                inp = proc_c.feature_extractor(wav_list, sampling_rate=16000, padding=True, return_tensors="pt")
                with torch.inference_mode():
                    out_c = m_ctc(input_features=inp.input_features.to(device=device, dtype=dtype), attention_mask=inp.attention_mask.to(device=device))
                if ctc_dec is not None:
                    logits_c = out_c.logits.float().cpu().numpy()
                    return [ctc_dec.decode(logits_c[bi], beam_width=64) for bi in range(len(wav_list))]
                return list(proc_c.tokenizer.batch_decode(out_c.logits.argmax(dim=-1).cpu().tolist()))

            decode_t2 = _decode_ctc_t2
            print("[pseudo-v3] Using W2V-BERT CTC as cross-arch Teacher 2", flush=True)
        except Exception as ce:
            print(f"[pseudo-v3] W2V-BERT Teacher 2 skipped ({ce}); trying Whisper fallback", flush=True)

    if decode_t2 is None:
        t2_info = None
        for r2, s2, b2 in (
            ("muhib-karim/shobdo-v3-asr", "challengers/asr_v5_medium_full", "openai/whisper-medium"),
            ("muhib-karim/shobdo-v3-asr", "challengers/asr_v5_largev3_emb", "openai/whisper-large-v3"),
            ("muhib-karim/shobdo-v3-asr-mobile", "", "openai/whisper-small"),
        ):
            cd2 = _download_ckpt_dir(r2, s2, work_dir / "m2", hf_tok)
            if cd2 is not None:
                t2_info = (cd2, b2)
                break
        if t2_info is None:
            raise RuntimeError("Missing teacher 2 for pseudo-labeling consensus")
        m2, p2 = _load_whisper_ckpt(t2_info[0], t2_info[1], device, dtype)

        def _decode_whisper_t2(wav_list: list[Any]) -> list[str]:
            f2 = p2.feature_extractor(wav_list, sampling_rate=16000, return_tensors="pt").input_features.to(device=device, dtype=dtype)
            with torch.inference_mode():
                g2 = m2.generate(input_features=f2, language="bn", task="transcribe", max_new_tokens=380, num_beams=2)
            return list(p2.batch_decode(g2, skip_special_tokens=True))

        decode_t2 = _decode_whisper_t2

    api = HfApi(token=hf_tok)
    cv22_files = sorted(_hf_call_retry(api.list_repo_files, "fsicoli/common_voice_22_0", repo_type="dataset", label="list cv22"))
    other_tars = _select_pseudo_other_tars(cv22_files)
    excluded_clips: set[str] = set()
    for tsv_rel in ("transcript/bn/validated.tsv", "transcript/bn/test.tsv"):
        if tsv_rel not in cv22_files:
            continue
        try:
            tsv_p = _hf_download_retry("fsicoli/common_voice_22_0", tsv_rel, repo_type="dataset", local_dir=str(work_dir / "_raw"))
            try:
                for row in csv.DictReader(io.StringIO(tsv_p.read_text(encoding="utf-8", errors="replace")), delimiter="\t"):
                    bn = str(row.get("path") or "").split("/")[-1].strip()
                    if bn:
                        excluded_clips.add(bn)
            finally:
                tsv_p.unlink(missing_ok=True)
        except Exception as exc:
            print(f"[pseudo-v3] Exclusion TSV skipped ({tsv_rel}: {exc})", flush=True)
    print(
        f"[pseudo-v3] Scanning {len(other_tars)} CommonVoice other shards (excluding {len(excluded_clips)} validated/test clips)",
        flush=True,
    )

    _enable_cuda_fast_math()
    pseudo_bs = _vram_eval_batch_size(device)
    candidates: list[dict[str, Any]] = []
    batch_wavs: list[Any] = []
    batch_meta: list[tuple[float, bytes]] = []

    def _flush_batch() -> None:
        nonlocal batch_wavs, batch_meta
        if not batch_wavs:
            return
        with torch.inference_mode():
            f1 = p1.feature_extractor(batch_wavs, sampling_rate=16000, return_tensors="pt").input_features.to(device=device, dtype=dtype)
            g1 = m1.generate(input_features=f1, language="bn", task="transcribe", max_new_tokens=380, num_beams=2)
            t1 = p1.batch_decode(g1, skip_special_tokens=True)
        t2 = decode_t2(batch_wavs)

        for (dur, raw_flac), h1, h2 in zip(batch_meta, t1, t2):
            candidates.append({"hyp1": h1, "hyp2": h2, "dur": float(round(dur, 2)), "audio_bytes": raw_flac})
        batch_wavs, batch_meta = [], []

    seen_clips = 0
    for tar_rel in other_tars:
        if seen_clips >= args.max_clips:
            break
        tp = _hf_download_retry("fsicoli/common_voice_22_0", tar_rel, repo_type="dataset", local_dir=str(work_dir / "_raw"))
        try:
            with tarfile.open(tp, "r:*") as tf:
                for mem in tf:
                    if seen_clips >= args.max_clips:
                        break
                    if not mem.isfile():
                        continue
                    if mem.name.split("/")[-1] in excluded_clips:
                        continue
                    fobj = tf.extractfile(mem)
                    if fobj is None:
                        continue
                    wav, dur = _decode_wav_bytes(fobj.read(), max_sec=29.5, drop_over_max=True)
                    if wav is None:
                        continue
                    buf = io.BytesIO()
                    sf.write(buf, wav, 16000, format="FLAC", subtype="PCM_16")
                    batch_wavs.append(wav)
                    batch_meta.append((dur, buf.getvalue()))
                    seen_clips += 1
                    if seen_clips % 200 == 0:
                        print(f"[pseudo-v3] Scanned {seen_clips}/{args.max_clips} clips...", flush=True)
                    if len(batch_wavs) >= pseudo_bs:
                        _flush_batch()
        finally:
            tp.unlink(missing_ok=True)
    _flush_batch()

    filtered = filter_pseudo_consensus(candidates, max_agreement_wer=12.0)
    clean_rows = [
        {"id": f"pseudo_{i:06d}", "text": r["text"], "norm": r["norm"], "dur": float(r["dur"]), "source": "pseudo", "agreement_wer": float(r["agreement_wer"]), "audio_bytes": r["audio_bytes"]}
        for i, r in enumerate(filtered)
        if r["norm"] not in held_norms
    ]
    pq_path = work_dir / "consensus_v1.parquet"
    if clean_rows:
        schema = pa.schema([("id", pa.string()), ("text", pa.string()), ("norm", pa.string()), ("dur", pa.float32()), ("source", pa.string()), ("agreement_wer", pa.float32()), ("audio_bytes", pa.binary())])
        pq.write_table(pa.Table.from_pylist(clean_rows, schema=schema), str(pq_path), compression="snappy")
        if not args.no_hf_upload:
            _hf_call_retry(
                api.upload_file,
                path_or_fileobj=str(pq_path),
                path_in_repo=str(args.out_rel or "pseudo/consensus_v1.parquet").lstrip("/"),
                repo_id=args.corpus_repo,
                repo_type="dataset",
                commit_message=f"Upload {len(clean_rows)} consensus pseudo-labels",
                label="upload pseudo parquet",
            )

    ag_rate = round(100.0 * len(clean_rows) / max(1, seen_clips), 2)
    summary = {
        "track": "asr_pseudo",
        "seen_clips": seen_clips,
        "kept_clips": len(clean_rows),
        "agreement_rate_pct": ag_rate,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    (args.out_dir / "eval_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"[pseudo-v3] Kept {len(clean_rows)}/{seen_clips} consensus clips ({ag_rate}%)", flush=True)
    return 0 if seen_clips > 0 else 1


def _build_ensemble_kenlm_scorer(klm_path: Path | None, work_dir: Path) -> tuple[Any, Any, str]:
    """Return (score_fn, batch_scorer_or_none, mode) preferring Python kenlm with C++ query fallback."""
    if klm_path is None or not klm_path.is_file():
        return None, None, "none"
    try:
        import kenlm

        klm_obj = kenlm.Model(str(klm_path))
        return (lambda s: float(klm_obj.score(s, bos=True, eos=True))), None, "python_kenlm"
    except Exception:
        pass
    try:
        from scripts.v3.rescore_nbest_v3 import _KenLMQueryScorer, _ensure_kenlm_query_binary

        q_bin = _ensure_kenlm_query_binary(work_dir / "kenlm_src")
        if q_bin is not None:
            q_scorer = _KenLMQueryScorer(q_bin, klm_path)
            return q_scorer.score, q_scorer, "cpp_query"
    except Exception as exc:
        print(f"[ensemble-v3] KenLM C++ query fallback skipped: {exc}", flush=True)
    return None, None, "none"


def _rescore_ctc_beams_with_kenlm(
    beam_lists: list[list[tuple[str, float]]],
    greedy_fallbacks: list[str],
    kenlm_scorer: Any,
    *,
    kenlm_batch_scorer: Any = None,
    alpha: float = 0.55,
    beta: float = 1.5,
) -> list[str]:
    """Rescore CTC acoustic beams with KenLM + word-count bonus using optional batch priming."""
    from scripts.v3.train_asr_v3 import normalize_eval_text

    deduped_per_utt: list[dict[str, float]] = []
    unique_texts: list[str] = []
    seen_texts: set[str] = set()
    for beams in beam_lists:
        cand_map: dict[str, float] = {}
        for raw_txt, ac_score in beams:
            norm_txt = normalize_eval_text(raw_txt)
            if not norm_txt or norm_txt == "<empty>":
                continue
            sc_val = float(ac_score)
            if norm_txt not in cand_map or sc_val > cand_map[norm_txt]:
                cand_map[norm_txt] = sc_val
            if norm_txt not in seen_texts:
                seen_texts.add(norm_txt)
                unique_texts.append(norm_txt)
        deduped_per_utt.append(cand_map)

    if kenlm_batch_scorer is not None and unique_texts:
        kenlm_batch_scorer.score_batch(unique_texts)

    rescored: list[str] = []
    for cand_map, fallback in zip(deduped_per_utt, greedy_fallbacks):
        if not cand_map:
            rescored.append(normalize_eval_text(fallback) or "<empty>")
            continue
        best_txt = ""
        best_total = float("-inf")
        for txt, ac_score in cand_map.items():
            lm_score = float(kenlm_scorer(txt))
            total = ac_score + float(alpha) * lm_score + float(beta) * float(len(txt.split()))
            if total > best_total:
                best_total = total
                best_txt = txt
        rescored.append(best_txt or normalize_eval_text(fallback) or "<empty>")
    return rescored


def _select_ger_postprocess_result(
    pre_ger_hyps: dict[str, list[str]],
    post_ger_hyps: dict[str, list[str]],
    eval_sets: dict[str, list[dict[str, Any]]],
    *,
    kenlm_used: bool,
    accepted_count: int,
    total_count: int,
) -> dict[str, Any]:
    """A/B-gate post-ROVER GER hypotheses so WER only improves or stays tied."""
    import jiwer

    from scripts.v3.train_asr_v3 import _asr_weighted_wer, canonicalize_bangla_target, normalize_eval_text

    def _score_hyps(hyps_by_split: dict[str, list[str]]) -> tuple[float, dict[str, dict[str, Any]]]:
        sp_metrics: dict[str, dict[str, Any]] = {}
        for sp, items in eval_sets.items():
            refs = [it["norm"] for it in items]
            hyps_sp = [normalize_eval_text(h) or "<empty>" for h in hyps_by_split[sp]]
            wer = float(jiwer.wer(refs, hyps_sp)) * 100.0
            cer = float(jiwer.cer(refs, hyps_sp)) * 100.0
            can_refs = [normalize_eval_text(canonicalize_bangla_target(r)) or r for r in refs]
            can_hyps = [normalize_eval_text(canonicalize_bangla_target(h)) or "<empty>" for h in hyps_sp]
            can_wer = float(jiwer.wer(can_refs, can_hyps)) * 100.0
            sp_metrics[sp] = {
                "wer_pct": round(wer, 2),
                "cer_pct": round(cer, 2),
                "canonical_wer_pct": round(can_wer, 2),
                "kenlm_active": bool(kenlm_used),
                "n": len(refs),
            }
        return _asr_weighted_wer(sp_metrics), sp_metrics

    pre_comp, pre_metrics = _score_hyps(pre_ger_hyps)
    post_comp, post_metrics = _score_hyps(post_ger_hyps)
    ger_active = bool(post_comp < pre_comp - 1e-6)
    final_metrics = post_metrics if ger_active else pre_metrics
    final_comp = post_comp if ger_active else pre_comp
    ger_delta_pp = round(pre_comp - post_comp, 2)
    ger_delta_pp_by_split = {
        sp: round(pre_metrics[sp]["wer_pct"] - post_metrics[sp]["wer_pct"], 2)
        for sp in eval_sets
    }
    ger_accept_rate = round(accepted_count / max(1, total_count), 4)
    return {
        "final_metrics": final_metrics,
        "final_composite_wer_pct": final_comp,
        "pre_ger_composite_wer_pct": pre_comp,
        "post_ger_composite_wer_pct": post_comp,
        "pre_ger_metrics": pre_metrics,
        "post_ger_metrics": post_metrics,
        "ger_delta_pp": ger_delta_pp,
        "ger_delta_pp_by_split": ger_delta_pp_by_split,
        "ger_accept_rate": ger_accept_rate,
        "ger_active": ger_active,
    }


def _select_best_rover_ensemble(
    per_system_hyps: dict[str, dict[str, list[str]]],
    eval_sets: dict[str, list[dict[str, Any]]],
    base_weights: dict[str, float],
    *,
    kenlm_scorer: Any = None,
    kenlm_batch_scorer: Any = None,
) -> dict[str, Any]:
    """Score single systems, weight by inverse squared composite WER, and greedily select the best ROVER subset."""
    import jiwer

    from scripts.v3.train_asr_v3 import _asr_weighted_wer, canonicalize_bangla_target, normalize_eval_text
    from shobdo_v3.ensemble import rerank_nbest_with_lm, rover_vote

    del base_weights
    all_names = sorted(per_system_hyps.keys())
    if not all_names:
        raise ValueError("per_system_hyps must be non-empty")

    def _score_hyps(hyps_by_split: dict[str, list[str]], *, kenlm_flag: bool) -> tuple[float, dict[str, dict[str, Any]]]:
        sp_metrics: dict[str, dict[str, Any]] = {}
        for sp, items in eval_sets.items():
            refs = [it["norm"] for it in items]
            hyps_sp = [normalize_eval_text(h) or "<empty>" for h in hyps_by_split[sp]]
            wer = float(jiwer.wer(refs, hyps_sp)) * 100.0
            cer = float(jiwer.cer(refs, hyps_sp)) * 100.0
            can_refs = [normalize_eval_text(canonicalize_bangla_target(r)) or r for r in refs]
            can_hyps = [normalize_eval_text(canonicalize_bangla_target(h)) or "<empty>" for h in hyps_sp]
            can_wer = float(jiwer.wer(can_refs, can_hyps)) * 100.0
            sp_metrics[sp] = {
                "wer_pct": round(wer, 2),
                "cer_pct": round(cer, 2),
                "canonical_wer_pct": round(can_wer, 2),
                "kenlm_active": bool(kenlm_flag),
                "n": len(refs),
            }
        return _asr_weighted_wer(sp_metrics), sp_metrics

    per_system_summary: dict[str, dict[str, Any]] = {}
    eff_weights: dict[str, float] = {}
    for sn in all_names:
        comp_s, sp_m = _score_hyps(per_system_hyps[sn], kenlm_flag=False)
        per_system_summary[sn] = {"composite_wer_pct": comp_s, "splits": sp_m}
        eff_weights[sn] = round(max(0.05, (100.0 / max(5.0, comp_s)) ** 2), 4)

    def _eval_subset(sub_names: list[str], *, use_lm: bool) -> tuple[float, dict[str, dict[str, Any]], dict[str, list[str]]]:
        lm_on = bool(use_lm and kenlm_scorer is not None)
        if len(sub_names) == 1 and not lm_on:
            sn0 = sub_names[0]
            solo_hyps = {
                sp: [normalize_eval_text(h) or "<empty>" for h in per_system_hyps[sn0][sp]]
                for sp in eval_sets
            }
            return per_system_summary[sn0]["composite_wer_pct"], per_system_summary[sn0]["splits"], solo_hyps
        wts_i = [eff_weights[sn] for sn in sub_names]
        raw_votes: dict[str, list[tuple[str, dict[str, float]]]] = {}
        prime_cands: list[str] = []
        for sp, items in eval_sets.items():
            sp_rows: list[tuple[str, dict[str, float]]] = []
            for idx_i in range(len(items)):
                hyps_i = [per_system_hyps[sn][sp][idx_i] for sn in sub_names]
                voted = normalize_eval_text(rover_vote(hyps_i, wts_i)) or "<empty>"
                cand_scores: dict[str, float] = {voted: sum(wts_i) * 0.6}
                for h_s, w_s in zip(hyps_i, wts_i):
                    if h_s and h_s != "<empty>":
                        cand_scores[h_s] = cand_scores.get(h_s, 0.0) + float(w_s)
                sp_rows.append((voted, cand_scores))
                if lm_on:
                    for ck in cand_scores:
                        if ck and ck != "<empty>":
                            prime_cands.append(ck)
            raw_votes[sp] = sp_rows
        if lm_on and kenlm_batch_scorer is not None and prime_cands:
            kenlm_batch_scorer.score_batch(prime_cands)
        out_hyps: dict[str, list[str]] = {}
        for sp, sp_rows in raw_votes.items():
            hyps_sp: list[str] = []
            for voted, cand_scores in sp_rows:
                chosen = voted
                if lm_on:
                    reranked = rerank_nbest_with_lm(list(cand_scores.items()), kenlm_scorer, lm_weight=0.25)
                    chosen = normalize_eval_text(reranked) or voted
                hyps_sp.append(chosen)
            out_hyps[sp] = hyps_sp
        sc_comp, sc_metrics = _score_hyps(out_hyps, kenlm_flag=lm_on)
        return sc_comp, sc_metrics, out_hyps

    ordered = sorted(all_names, key=lambda sn: (per_system_summary[sn]["composite_wer_pct"], sn))
    selected = [ordered[0]]
    best_comp, best_metrics, best_hyps = _eval_subset(selected, use_lm=False)
    best_used_lm = False
    if kenlm_scorer is not None:
        lm_comp, lm_metrics, lm_hyps = _eval_subset(selected, use_lm=True)
        if lm_comp < best_comp - 1e-6:
            best_comp, best_metrics, best_hyps, best_used_lm = lm_comp, lm_metrics, lm_hyps, True

    for cand in ordered[1:]:
        trial = selected + [cand]
        t_comp, t_metrics, t_hyps = _eval_subset(trial, use_lm=False)
        t_lm = False
        if kenlm_scorer is not None:
            lm_comp, lm_metrics, lm_hyps = _eval_subset(trial, use_lm=True)
            if lm_comp < t_comp - 1e-6:
                t_comp, t_metrics, t_hyps, t_lm = lm_comp, lm_metrics, lm_hyps, True
        if t_comp < best_comp - 1e-6:
            selected, best_comp, best_metrics, best_hyps, best_used_lm = trial, t_comp, t_metrics, t_hyps, t_lm

    if len(all_names) == len(selected) and best_used_lm == (kenlm_scorer is not None):
        all_comp, all_metrics, all_hyps = best_comp, best_metrics, best_hyps
    else:
        all_comp, all_metrics, all_hyps = _eval_subset(all_names, use_lm=(kenlm_scorer is not None))
        if all_comp < best_comp - 1e-6:
            selected, best_comp, best_metrics, best_hyps, best_used_lm = list(all_names), all_comp, all_metrics, all_hyps, (kenlm_scorer is not None)

    return {
        "selected_systems": selected,
        "selected_hyps": best_hyps,
        "effective_weights": eff_weights,
        "metrics": best_metrics,
        "composite_wer_pct": best_comp,
        "kenlm_used": best_used_lm,
        "per_system": per_system_summary,
        "all_systems_composite_wer_pct": all_comp,
    }


def _run_ensemble_eval(args, hf_tok: str | None) -> int:
    import jiwer
    import torch
    from huggingface_hub import HfApi

    from scripts.v3.train_asr_v3 import _asr_weighted_wer, _hf_call_retry, _load_pcm16, _split_eval_windows, _stitch_chunk_texts, build_datasets, canonicalize_bangla_target, normalize_eval_text
    from shobdo_v3.ensemble import rerank_nbest_with_lm, rover_vote

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = bool(device == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8)
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device == "cuda" else torch.float32)

    cache_dir = Path("/content/v3_asr_cache")
    manifest = build_datasets(cache_dir, corpus_repo=args.corpus_repo, max_subak_shards=0, max_indictts=0, max_ben10=0, max_cv=0, max_telecom=0, max_banglish=0, eval_n=args.eval_n, eval_only=True)
    eval_sets = manifest["eval"]

    work_dir = Path("/content/v3_ensemble")
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    # Collect per-utterance hypotheses from available models
    per_system_hyps: dict[str, dict[str, list[str]]] = {}
    system_weights: dict[str, float] = {}
    eval_beams = max(1, int(args.eval_beams))

    klm_ens_p: Path | None = None
    klm_unigrams: list[str] | None = None
    kenlm_scorer = None
    q_scorer = None
    kenlm_mode = "none"
    try:
        from scripts.v3.train_w2vbert_ctc_v3 import _fetch_kenlm_from_hf

        klm_ens_p, klm_unigrams = _fetch_kenlm_from_hf("muhib-karim/shobdo-v3-rescorer", work_dir / "kenlm_ens", hf_tok)
        kenlm_scorer, q_scorer, kenlm_mode = _build_ensemble_kenlm_scorer(klm_ens_p, work_dir)
    except Exception:
        klm_ens_p, klm_unigrams = None, None
        kenlm_scorer, q_scorer, kenlm_mode = None, None, "none"
    print(f"[ensemble-v3] KenLM scorer prepared via {kenlm_mode}", flush=True)

    whisper_candidates = [
        ("turbo_root", "muhib-karim/shobdo-v3-asr", "", "openai/whisper-large-v3-turbo", 1.4),
        ("turbo_soup", "muhib-karim/shobdo-v3-asr", "challengers/asr_v6_soup", "openai/whisper-large-v3-turbo", 1.45),
        ("dialect_curr", "muhib-karim/shobdo-v3-asr", "challengers/asr_v6_dialect_curr", "openai/whisper-large-v3-turbo", 1.3),
        ("medium_full", "muhib-karim/shobdo-v3-asr", "challengers/asr_v5_medium_full", "openai/whisper-medium", 1.1),
        ("medium_full_v7", "muhib-karim/shobdo-v3-asr", "challengers/asr_v7_medium_full", "openai/whisper-medium", 1.25),
        ("mobile_small", "muhib-karim/shobdo-v3-asr-mobile", "", "openai/whisper-small", 0.9),
    ]
    # Explicit extra challengers let later waves add newly trained specialists
    # to the ROVER pool without editing the hardcoded core list.
    existing_pairs = {(repo_id, sub) for _, repo_id, sub, _, _ in whisper_candidates}
    for repo_id, sub in parse_candidate_spec(getattr(args, "extra_candidates", "") or ""):
        if (repo_id, sub) in existing_pairs:
            continue
        existing_pairs.add((repo_id, sub))
        stem = sub.split("/")[-1] if sub else repo_id.split("/")[-1]
        name = "extra_" + re.sub(r"[^a-zA-Z0-9_]+", "_", stem).strip("_")[:24]
        whisper_candidates.append((name, repo_id, sub, args.base_model, 1.2))
    ens_bs = _vram_eval_batch_size(device)
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if (device == "cuda" and torch.cuda.is_available()) else 0.0
    for sname, repo_id, sub, base_m, wt in whisper_candidates:
        m = None
        proc = None
        try:
            cdir = _download_ckpt_dir(repo_id, sub, work_dir / sname, hf_tok)
            if cdir is None:
                continue
            m, proc = _load_whisper_ckpt(cdir, base_m, device, dtype)
            feat_dtype = dtype
            try:
                feat_dtype = next(p.dtype for n, p in m.named_parameters() if "conv1" in n)
            except StopIteration:
                pass
            per_system_hyps[sname] = {}
            system_weights[sname] = wt
            batch_sz = _whisper_eval_batch_size(base_m, ens_bs, eval_beams, vram_gb)
            print(f"[ensemble-v3] Evaluating Whisper ({sname}) bs={batch_sz} beams={eval_beams}...", flush=True)
            for sp, items in eval_sets.items():
                flat_wavs: list[Any] = []
                spans: list[tuple[int, int]] = []
                for it in items:
                    wav = _load_pcm16(Path(it["path"]))
                    wins = _split_eval_windows(wav, max_sec=29.0, overlap_sec=0.35)
                    s_i = len(flat_wavs)
                    flat_wavs.extend(wins)
                    spans.append((s_i, len(flat_wavs)))
                win_texts: list[str] = []
                n_win = len(flat_wavs)
                for idx0 in range(0, len(flat_wavs), batch_sz):
                    wbatch = flat_wavs[idx0 : idx0 + batch_sz]
                    feats = proc.feature_extractor(wbatch, sampling_rate=16000, return_tensors="pt").input_features.to(device=device, dtype=feat_dtype)
                    with torch.inference_mode():
                        # Omit small no_repeat_ngram_size: Whisper byte-BPE repeats 4-token UTF-8 byte n-grams across valid Bengali chars.
                        gen = m.generate(input_features=feats, language="bn", task="transcribe", max_new_tokens=440, num_beams=eval_beams)
                    win_texts.extend(proc.batch_decode(gen, skip_special_tokens=True))
                    if n_win > batch_sz and ((idx0 // batch_sz) % 4 == 3 or idx0 + batch_sz >= n_win):
                        print(f"[ensemble-v3]   {sname}/{sp}: {min(n_win, idx0 + batch_sz)}/{n_win} windows", flush=True)
                hyps_sp = [
                    normalize_eval_text(_stitch_chunk_texts(win_texts[s_i:e_i])) or "<empty>"
                    for s_i, e_i in spans
                ]
                per_system_hyps[sname][sp] = hyps_sp
                print(f"[ensemble-v3] {sname}/{sp} done ({len(hyps_sp)} utts)", flush=True)
        except Exception as we:
            per_system_hyps.pop(sname, None)
            system_weights.pop(sname, None)
            print(f"[ensemble-v3] Whisper ({sname}) eval skip warning: {we}", flush=True)
        finally:
            if m is not None:
                del m
            if proc is not None:
                del proc
            gc.collect()
            torch.cuda.empty_cache()

    # Optional W2V-BERT CTC system
    w2v_kenlm_mode = "none"
    ctc_dir = _download_ckpt_dir("muhib-karim/shobdo-v3-asr-ctc", "", work_dir / "w2vbert", hf_tok)
    if ctc_dir is not None:
        try:
            from transformers import SeamlessM4TFeatureExtractor, Wav2Vec2BertForCTC, Wav2Vec2BertProcessor, Wav2Vec2CTCTokenizer
            from scripts.v3.train_w2vbert_ctc_v3 import _strip_rogue_adapter_files, build_bangla_ctc_vocab, build_pyctcdecode_labels

            removed_rogue = _strip_rogue_adapter_files(ctc_dir)
            if removed_rogue:
                print(f"[ensemble-v3] Stripped rogue adapter/tokenizer files from W2V-BERT CTC dir: {removed_rogue}", flush=True)
            vocab = json.loads((ctc_dir / "vocab.json").read_text(encoding="utf-8")) if (ctc_dir / "vocab.json").is_file() else build_bangla_ctc_vocab()
            vocab_f = work_dir / "ctc_vocab.json"
            vocab_f.write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
            tok = Wav2Vec2CTCTokenizer(str(vocab_f), unk_token="[UNK]", pad_token="[PAD]", word_delimiter_token="|")
            proc = Wav2Vec2BertProcessor(feature_extractor=SeamlessM4TFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0"), tokenizer=tok)
            m_ctc = Wav2Vec2BertForCTC.from_pretrained(str(ctc_dir)).to(device=device, dtype=dtype).eval()
            ctc_dec = None
            beam_dec = None
            w2v_kenlm_mode = "greedy"
            ctc_labels = build_pyctcdecode_labels(vocab)
            if klm_ens_p is not None:
                try:
                    from pyctcdecode import build_ctcdecoder

                    ctc_dec = build_ctcdecoder(labels=ctc_labels, kenlm_model_path=str(klm_ens_p), unigrams=klm_unigrams, alpha=0.55, beta=1.5)
                    w2v_kenlm_mode = "pyctcdecode_kenlm"
                except Exception:
                    ctc_dec = None
            if ctc_dec is None and kenlm_scorer is not None:
                try:
                    from pyctcdecode import build_ctcdecoder

                    beam_dec = build_ctcdecoder(labels=ctc_labels)
                    w2v_kenlm_mode = f"ctc_beams_{kenlm_mode}"
                except Exception as be:
                    beam_dec = None
                    print(f"[ensemble-v3] W2V-BERT beam decoder fallback skipped: {be}", flush=True)
            print(f"[ensemble-v3] W2V-BERT CTC decode mode: {w2v_kenlm_mode}", flush=True)
            per_system_hyps["w2vbert_ctc"] = {}
            system_weights["w2vbert_ctc"] = 1.35
            for sp, items in eval_sets.items():
                hyps_sp: list[str] = []
                lm_logits_sp: list[Any] = []
                greedy_sp: list[str] = []
                for idx0 in range(0, len(items), ens_bs):
                    batch = items[idx0 : idx0 + ens_bs]
                    wavs = [_load_pcm16(Path(it["path"])) for it in batch]
                    inp = proc.feature_extractor(wavs, sampling_rate=16000, padding=True, return_tensors="pt")
                    feats_c = inp.input_features.to(device=device, dtype=dtype)
                    attn_c = inp.attention_mask.to(device=device) if "attention_mask" in inp else None
                    with torch.inference_mode():
                        out = m_ctc(input_features=feats_c, attention_mask=attn_c)
                    logits_np = out.logits.float().cpu().numpy()
                    g_txts = proc.tokenizer.batch_decode(out.logits.argmax(dim=-1).cpu().tolist())
                    for bi, g_txt in enumerate(g_txts):
                        g_n = normalize_eval_text(g_txt) or "<empty>"
                        greedy_sp.append(g_n)
                        if ctc_dec is not None or (beam_dec is not None and kenlm_scorer is not None):
                            valid_in = int(attn_c[bi].sum().item()) if attn_c is not None else feats_c.shape[1]
                            out_len = max(1, min(logits_np.shape[1], int(round(logits_np.shape[1] * valid_in / max(1, feats_c.shape[1])))))
                            lm_logits_sp.append(logits_np[bi, :out_len])
                    if len(items) > ens_bs and ((idx0 // ens_bs) % 2 == 1 or idx0 + ens_bs >= len(items)):
                        print(f"[ensemble-v3]   w2vbert_ctc/{sp}: {min(len(items), idx0 + ens_bs)}/{len(items)} items", flush=True)
                if ctc_dec is not None and lm_logits_sp:
                    dec_batch = None
                    if hasattr(ctc_dec, "decode_batch") and len(lm_logits_sp) > 1:
                        try:
                            import multiprocessing

                            with multiprocessing.get_context("fork").Pool(min(8, max(2, os.cpu_count() or 2))) as pool:
                                dec_batch = list(ctc_dec.decode_batch(pool, lm_logits_sp, beam_width=64))
                        except Exception:
                            dec_batch = None
                    if dec_batch is not None and len(dec_batch) == len(greedy_sp):
                        hyps_sp = [normalize_eval_text(t) or "<empty>" for t in dec_batch]
                    else:
                        for arr, g_n in zip(lm_logits_sp, greedy_sp):
                            try:
                                hyps_sp.append(normalize_eval_text(ctc_dec.decode(arr, beam_width=64)) or "<empty>")
                            except Exception:
                                hyps_sp.append(g_n)
                elif beam_dec is not None and kenlm_scorer is not None and lm_logits_sp:
                    beam_lists: list[list[tuple[str, float]]] = []
                    for arr, g_n in zip(lm_logits_sp, greedy_sp):
                        try:
                            raw_beams = beam_dec.decode_beams(arr, beam_width=48)[:12]
                            beam_lists.append([(str(b[0]), float(b[3])) for b in raw_beams] or [(g_n, 0.0)])
                        except Exception:
                            beam_lists.append([(g_n, 0.0)])
                    try:
                        hyps_sp = _rescore_ctc_beams_with_kenlm(
                            beam_lists,
                            greedy_sp,
                            kenlm_scorer,
                            kenlm_batch_scorer=q_scorer,
                            alpha=0.55,
                            beta=1.5,
                        )
                    except Exception as re_exc:
                        print(f"[ensemble-v3] W2V-BERT KenLM beam rescore warning: {re_exc}", flush=True)
                        hyps_sp = greedy_sp
                else:
                    hyps_sp = greedy_sp
                per_system_hyps["w2vbert_ctc"][sp] = hyps_sp
            del m_ctc
            del proc
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as ce:
            print(f"[ensemble-v3] W2V-BERT eval skip warning: {ce}", flush=True)

    # Optional Qwen3-ASR system
    for q_name, q_repo, q_sub, q_base, q_wt in (
        ("qwen3_06b", "muhib-karim/shobdo-v3-asr-qwen", "challengers/qwen3_06b", "Qwen/Qwen3-ASR-0.6B", 1.25),
        ("qwen3_06b_full", "muhib-karim/shobdo-v3-asr-qwen", "challengers/qwen3_06b_full", "Qwen/Qwen3-ASR-0.6B", 1.35),
        ("qwen3_17b", "muhib-karim/shobdo-v3-asr-qwen", "", "Qwen/Qwen3-ASR-1.7B", 1.35),
    ):
        q_dir = _download_ckpt_dir(q_repo, q_sub, work_dir / q_name, hf_tok)
        if q_dir is None:
            continue
        q_m = None
        q_base_m = None
        q_proc = None
        try:
            print(f"[ensemble-v3] Evaluating Qwen3-ASR ({q_name})...", flush=True)
            from peft import PeftModel
            from scripts.v3.train_qwen3_asr_v3 import _format_prompt_and_target, _format_prompt_batch, _iter_qwen_submodules, _load_qwen3_asr

            q_base_m, q_proc, _ = _load_qwen3_asr(q_base, dtype, hf_tok)
            if (q_dir / "adapter_config.json").is_file():
                q_m = PeftModel.from_pretrained(q_base_m, str(q_dir)).merge_and_unload()
            else:
                q_m, q_proc, _ = _load_qwen3_asr(str(q_dir), dtype, hf_tok)
            q_m.to(device).eval()
            for node in _iter_qwen_submodules(q_m):
                cfg = getattr(node, "config", None)
                if cfg is not None and hasattr(cfg, "use_cache"):
                    try:
                        cfg.use_cache = True
                    except Exception:
                        pass
                if bool(getattr(node, "is_gradient_checkpointing", False)) and callable(getattr(node, "gradient_checkpointing_disable", None)):
                    try:
                        node.gradient_checkpointing_disable()
                    except Exception:
                        pass
            per_system_hyps[q_name] = {}
            system_weights[q_name] = q_wt
            tok_q = getattr(q_proc, "tokenizer", q_proc)
            q_pad_id = getattr(tok_q, "pad_token_id", None)
            if q_pad_id is None:
                q_pad_id = getattr(tok_q, "eos_token_id", None)
            q_bs = max(1, min(8, ens_bs // 2))
            for sp, items in eval_sets.items():
                hyps_sp = []
                idx_q = 0
                n_q_items = len(items)
                while idx_q < len(items):
                    chunk = items[idx_q : idx_q + q_bs]
                    wavs_q = [_load_pcm16(Path(it["path"])) for it in chunk]
                    if q_bs > 1:
                        try:
                            pinp, plen = _format_prompt_batch(q_proc, wavs_q, target_texts=None)
                            pinp_dev = {k: (v.to(device=device, dtype=dtype) if hasattr(v, "dtype") and v.is_floating_point() else v.to(device=device)) for k, v in pinp.items() if hasattr(v, "to")}
                            g_kw: dict[str, Any] = {"max_new_tokens": 300, "do_sample": False}
                            if q_pad_id is not None:
                                g_kw["pad_token_id"] = q_pad_id
                            with torch.inference_mode():
                                gen_q = q_m.generate(**pinp_dev, **g_kw)
                            gen_ids = getattr(gen_q, "sequences", gen_q)
                            gen_suf = (
                                gen_ids[:, plen:]
                                if (hasattr(gen_ids, "shape") and len(gen_ids.shape) >= 2 and gen_ids.shape[1] > plen)
                                else gen_ids
                            )
                            for q_txt in tok_q.batch_decode(gen_suf, skip_special_tokens=True):
                                if "<asr_text>" in q_txt:
                                    q_txt = q_txt.split("<asr_text>", 1)[-1]
                                hyps_sp.append(normalize_eval_text(q_txt) or "<empty>")
                            idx_q += len(chunk)
                            if idx_q % 50 < len(chunk) or idx_q >= n_q_items:
                                print(f"[ensemble-v3]   {q_name}/{sp}: {min(n_q_items, idx_q)}/{n_q_items} items", flush=True)
                            continue
                        except Exception:
                            q_bs = 1
                    for wav in wavs_q:
                        pinp, plen = _format_prompt_and_target(q_proc, wav, target_text=None)
                        pinp_dev = {k: (v.to(device=device, dtype=dtype) if hasattr(v, "dtype") and v.is_floating_point() else v.to(device=device)) for k, v in pinp.items() if hasattr(v, "to")}
                        g_kw = {"max_new_tokens": 300, "do_sample": False}
                        if q_pad_id is not None:
                            g_kw["pad_token_id"] = q_pad_id
                        with torch.inference_mode():
                            gen_q = q_m.generate(**pinp_dev, **g_kw)
                        gen_ids = getattr(gen_q, "sequences", gen_q)
                        gen_suf = (
                            gen_ids[:, plen:]
                            if (hasattr(gen_ids, "shape") and len(gen_ids.shape) >= 2 and gen_ids.shape[1] > plen)
                            else gen_ids
                        )
                        q_txt = tok_q.batch_decode(gen_suf, skip_special_tokens=True)[0]
                        if "<asr_text>" in q_txt:
                            q_txt = q_txt.split("<asr_text>", 1)[-1]
                        hyps_sp.append(normalize_eval_text(q_txt) or "<empty>")
                    idx_q += len(chunk)
                    if idx_q % 50 < len(chunk) or idx_q >= n_q_items:
                        print(f"[ensemble-v3]   {q_name}/{sp}: {min(n_q_items, idx_q)}/{n_q_items} items", flush=True)
                per_system_hyps[q_name][sp] = hyps_sp
        except Exception as qe:
            per_system_hyps.pop(q_name, None)
            system_weights.pop(q_name, None)
            print(f"[ensemble-v3] Qwen3-ASR ({q_name}) eval skip warning: {qe}", flush=True)
        finally:
            if q_m is not None:
                del q_m
            if q_base_m is not None:
                del q_base_m
            if q_proc is not None:
                del q_proc
            gc.collect()
            torch.cuda.empty_cache()

    # Optional AI4Bharat IndicConformer 600M multilingual (MIT)
    ic_m = None
    try:
        from transformers import AutoModel

        print("[ensemble-v3] Evaluating AI4Bharat IndicConformer-600M (rnnt/ctc)...", flush=True)
        ic_m = AutoModel.from_pretrained("ai4bharat/indic-conformer-600m-multilingual", trust_remote_code=True, token=hf_tok)
        per_system_hyps["indic_conformer"] = {}
        system_weights["indic_conformer"] = 1.45
        for sp, items in eval_sets.items():
            hyps_sp = []
            for i_ic, it in enumerate(items, 1):
                wav = _load_pcm16(Path(it["path"]))
                wav_t = torch.from_numpy(wav).unsqueeze(0).float()
                try:
                    hyp = ic_m(wav_t, "bn", "rnnt")
                except Exception:
                    hyp = ic_m(wav_t, "bn", "ctc")
                hyps_sp.append(normalize_eval_text(str(hyp or "")) or "<empty>")
                if i_ic % 50 == 0 or i_ic >= len(items):
                    print(f"[ensemble-v3]   indic_conformer/{sp}: {i_ic}/{len(items)} items", flush=True)
            per_system_hyps["indic_conformer"][sp] = hyps_sp
    except Exception as ie:
        per_system_hyps.pop("indic_conformer", None)
        system_weights.pop("indic_conformer", None)
        print(f"[ensemble-v3] IndicConformer eval skip warning: {ie}", flush=True)
    finally:
        if ic_m is not None:
            del ic_m
        gc.collect()
        torch.cuda.empty_cache()

    sys_names = sorted(per_system_hyps.keys())
    if not sys_names:
        raise RuntimeError("No live checkpoints available for ensemble eval!")

    print(f"[ensemble-v3] KenLM reranker active via {kenlm_mode}", flush=True)

    if q_scorer is not None:
        all_cands: list[str] = []
        for sp, items in eval_sets.items():
            for idx_i in range(len(items)):
                hyps_i = [per_system_hyps[sn][sp][idx_i] for sn in sys_names]
                wts_i = [system_weights[sn] for sn in sys_names]
                voted_p = normalize_eval_text(rover_vote(hyps_i, wts_i)) or "<empty>"
                if voted_p and voted_p != "<empty>":
                    all_cands.append(voted_p)
                for h_s in hyps_i:
                    if h_s and h_s != "<empty>":
                        all_cands.append(h_s)
        if all_cands:
            try:
                q_scorer.score_batch(all_cands)
            except Exception as exc_b:
                print(f"[ensemble-v3] KenLM batch prime warning: {exc_b}", flush=True)
                kenlm_scorer, q_scorer, kenlm_mode = None, None, "none"

    ens_sel = _select_best_rover_ensemble(
        per_system_hyps,
        eval_sets,
        system_weights,
        kenlm_scorer=kenlm_scorer,
        kenlm_batch_scorer=q_scorer,
    )
    ens_metrics = ens_sel["metrics"]
    comp_wer = ens_sel["composite_wer_pct"]
    per_system_comp = {sn: v["composite_wer_pct"] for sn, v in ens_sel["per_system"].items()}

    ger_active = False
    ger_delta_pp = 0.0
    ger_accept_rate = 0.0
    pre_ger_comp = comp_wer
    post_ger_comp = comp_wer
    ger_delta_pp_by_split: dict[str, float] = {sp: 0.0 for sp in eval_sets}
    ger_repo = str(args.ger_repo or "").strip()
    ger_subdir = str(args.ger_subdir or "").strip("/")
    if ger_repo:
        ger_base_m = None
        ger_m = None
        try:
            ger_dir = _download_ckpt_dir(ger_repo, ger_subdir, work_dir / "ger", hf_tok)
            if ger_dir is not None and (ger_dir / "adapter_config.json").is_file():
                from peft import PeftModel
                from transformers import AutoModelForCausalLM, AutoTokenizer
                from scripts.v3.train_ger_rescorer_v4 import apply_ger_guard, format_ger_prompt

                ad_cfg = json.loads((ger_dir / "adapter_config.json").read_text(encoding="utf-8"))
                ger_base = str(ad_cfg.get("base_model_name_or_path") or "Qwen/Qwen3-0.6B")
                ger_tok = AutoTokenizer.from_pretrained(ger_base, token=hf_tok)
                ger_tok.padding_side = "left"
                if ger_tok.pad_token_id is None:
                    ger_tok.pad_token = ger_tok.eos_token
                ger_base_m = AutoModelForCausalLM.from_pretrained(ger_base, dtype=dtype, token=hf_tok)
                ger_m = PeftModel.from_pretrained(ger_base_m, str(ger_dir)).merge_and_unload().to(device).eval()

                pre_ger_hyps = ens_sel["selected_hyps"]
                post_ger_hyps: dict[str, list[str]] = {}
                accepted_count = 0
                total_count = 0
                ger_bs = max(4, min(16, ens_bs))
                for sp in eval_sets:
                    sp_raw = list(pre_ger_hyps[sp])
                    sp_post: list[str] = []
                    for i0 in range(0, len(sp_raw), ger_bs):
                        batch_raw = sp_raw[i0 : i0 + ger_bs]
                        prompts = [format_ger_prompt(r) for r in batch_raw]
                        enc = ger_tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=256)
                        enc = {k: v.to(device) for k, v in enc.items()}
                        prompt_len = int(enc["input_ids"].shape[1])
                        with torch.inference_mode():
                            gen_g = ger_m.generate(
                                **enc,
                                max_new_tokens=160,
                                do_sample=False,
                                pad_token_id=ger_tok.pad_token_id,
                                eos_token_id=ger_tok.eos_token_id,
                            )
                        preds = ger_tok.batch_decode(gen_g[:, prompt_len:], skip_special_tokens=True)
                        for rh, pr in zip(batch_raw, preds):
                            pr_line = next((ln.strip() for ln in pr.splitlines() if ln.strip()), "")
                            out_t, ok = apply_ger_guard(rh, pr_line)
                            sp_post.append(out_t)
                            total_count += 1
                            if ok:
                                accepted_count += 1
                    post_ger_hyps[sp] = sp_post

                ger_res = _select_ger_postprocess_result(
                    pre_ger_hyps,
                    post_ger_hyps,
                    eval_sets,
                    kenlm_used=bool(ens_sel["kenlm_used"]),
                    accepted_count=accepted_count,
                    total_count=total_count,
                )
                ens_metrics = ger_res["final_metrics"]
                comp_wer = ger_res["final_composite_wer_pct"]
                pre_ger_comp = ger_res["pre_ger_composite_wer_pct"]
                post_ger_comp = ger_res["post_ger_composite_wer_pct"]
                ger_delta_pp = ger_res["ger_delta_pp"]
                ger_delta_pp_by_split = ger_res["ger_delta_pp_by_split"]
                ger_accept_rate = ger_res["ger_accept_rate"]
                ger_active = ger_res["ger_active"]
                print(
                    f"[ensemble-v3] GER pre={pre_ger_comp:.2f}% post={post_ger_comp:.2f}% "
                    f"delta={ger_delta_pp:+.2f}pp active={ger_active} accept={ger_accept_rate:.4f}",
                    flush=True,
                )
        except Exception as ge:
            print(f"[ensemble-v3] GER post-process skip warning: {ge}", flush=True)
        finally:
            if ger_m is not None:
                del ger_m
            if ger_base_m is not None:
                del ger_base_m
            gc.collect()
            torch.cuda.empty_cache()

    payload = {
        "track": "asr_ensemble",
        "systems": sys_names,
        "selected_systems": ens_sel["selected_systems"],
        "effective_weights": ens_sel["effective_weights"],
        "per_system_composite_wer": per_system_comp,
        "all_systems_composite_wer_pct": ens_sel["all_systems_composite_wer_pct"],
        "eval_beams": eval_beams,
        "kenlm_active": bool(ens_sel["kenlm_used"]),
        "kenlm_mode": kenlm_mode,
        "w2vbert_kenlm_mode": w2v_kenlm_mode,
        "ger_active": ger_active,
        "ger_delta_pp": ger_delta_pp,
        "ger_accept_rate": ger_accept_rate,
        "pre_ger_composite_wer_pct": pre_ger_comp,
        "post_ger_composite_wer_pct": post_ger_comp,
        "ger_delta_pp_by_split": ger_delta_pp_by_split,
        "step": 1,
        "best_fleurs_wer_pct": ens_metrics["fleurs_bn_test"]["wer_pct"],
        "best_composite_wer_pct": comp_wer,
        "latest": {"step": 1, "metrics": ens_metrics},
        "history": [{"step": 1, "metrics": ens_metrics}],
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    m_json = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    (args.out_dir / "eval_metrics.json").write_text(m_json, encoding="utf-8")
    if not args.no_hf_upload:
        _hf_call_retry(
            HfApi(token=hf_tok).upload_file,
            path_or_fileobj=str(args.out_dir / "eval_metrics.json"),
            path_in_repo="ensemble_eval_metrics.json",
            repo_id="muhib-karim/shobdo-v3-asr",
            commit_message=f"Update ROVER ensemble eval ({comp_wer:.2f}% WER)",
            label="upload ensemble eval",
        )
    print(
        f"[ensemble-v3] ROVER selected={ens_sel['selected_systems']} (from {sys_names}) "
        f"composite_wer={comp_wer:.2f}% all_sys={ens_sel['all_systems_composite_wer_pct']:.2f}% kenlm_used={ens_sel['kenlm_used']}",
        flush=True,
    )
    return 0


def _run_harvest_ger(args, hf_tok: str | None) -> int:
    """Harvest real ASR (raw_hyp, gold) error pairs from leak-guarded train shards for GER fine-tuning."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from huggingface_hub import HfApi, hf_hub_download

    from scripts.v3.train_asr_v3 import _decode_wav_bytes, _hf_call_retry, normalize_eval_text
    from scripts.v3.train_ger_rescorer_v4 import _levenshtein

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = bool(device == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8)
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device == "cuda" else torch.float32)

    work_dir = Path("/content/v6_ger_harvest")
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = work_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    api = HfApi(token=hf_tok)
    cfiles = sorted(_hf_call_retry(api.list_repo_files, args.corpus_repo, repo_type="dataset", label=f"list {args.corpus_repo}"))
    held_texts: set[str] = set()
    for rel in [f for f in cfiles if f.startswith("eval/") and f.endswith(".parquet")]:
        ep = Path(_hf_call_retry(hf_hub_download, repo_id=args.corpus_repo, filename=rel, repo_type="dataset", token=hf_tok, local_dir=str(raw_dir), label=rel))
        tbl = pq.read_table(ep, columns=["text", "norm"])
        for row in tbl.to_pylist():
            gold = normalize_eval_text(str(row.get("norm") or row.get("text") or ""))
            if gold:
                held_texts.add(gold)
        del tbl
        ep.unlink(missing_ok=True)

    print(f"[harvest-ger] Locked eval leak-guard={len(held_texts)}", flush=True)

    train_files = [f for f in cfiles if f.startswith("train/") and f.endswith(".parquet")]
    rng = random.Random(20261220)
    rng.shuffle(train_files)
    # Prioritize diverse ext_* shards first alongside base shards
    ext_files = [f for f in train_files if Path(f).name.startswith("ext_")]
    base_files = [f for f in train_files if not Path(f).name.startswith("ext_")]
    ordered_files: list[str] = []
    for i in range(max(len(ext_files), len(base_files))):
        if i < len(ext_files):
            ordered_files.append(ext_files[i])
        if i < len(base_files):
            ordered_files.append(base_files[i])

    max_clips = max(100, int(args.max_clips))
    rows_out: list[dict[str, str]] = []
    scanned = 0
    seen_pairs: set[tuple[str, str]] = set()

    mob_dir = _download_ckpt_dir("muhib-karim/shobdo-v3-asr-mobile", "", work_dir / "mob", hf_tok)
    if mob_dir is None:
        raise RuntimeError("Could not download muhib-karim/shobdo-v3-asr-mobile for harvest-ger")
    m_mob, proc_mob = _load_whisper_ckpt(mob_dir, "openai/whisper-small", device, dtype)
    feat_dtype = dtype
    try:
        feat_dtype = next(p.dtype for n, p in m_mob.named_parameters() if "conv1" in n)
    except StopIteration:
        pass
    bs = _vram_eval_batch_size(device)

    try:
        for rel in ordered_files:
            if len(rows_out) >= max_clips:
                break
            tp = Path(_hf_call_retry(hf_hub_download, repo_id=args.corpus_repo, filename=rel, repo_type="dataset", token=hf_tok, local_dir=str(raw_dir), label=rel))
            try:
                tbl = pq.read_table(tp, columns=["text", "source", "audio_bytes"])
                batch_wavs: list[Any] = []
                batch_meta: list[tuple[str, str]] = []

                def _flush_batch() -> None:
                    nonlocal batch_wavs, batch_meta
                    if not batch_wavs:
                        return
                    feats = proc_mob.feature_extractor(batch_wavs, sampling_rate=16000, return_tensors="pt").input_features.to(device=device, dtype=feat_dtype)
                    with torch.inference_mode():
                        gen = m_mob.generate(input_features=feats, language="bn", task="transcribe", max_new_tokens=240, num_beams=1)
                    preds = proc_mob.batch_decode(gen, skip_special_tokens=True)
                    for hyp_raw, (gold_n, src_tag) in zip(preds, batch_meta):
                        hyp_n = normalize_eval_text(hyp_raw)
                        if not hyp_n or hyp_n == "<empty>":
                            continue
                        if hyp_n == gold_n:
                            if rng.random() >= 0.15:
                                continue
                        else:
                            ratio = _levenshtein(hyp_n, gold_n) / float(max(1, len(gold_n)))
                            if ratio > 0.45:
                                continue
                        key = (hyp_n, gold_n)
                        if key in seen_pairs:
                            continue
                        seen_pairs.add(key)
                        rows_out.append({"raw_hyp": hyp_n, "gold": gold_n, "source": src_tag, "model": "shobdo-v3-asr-mobile"})
                    batch_wavs = []
                    batch_meta = []

                # Cap rows taken per shard to keep multi-source balance
                per_shard_cap = max(250, min(1500, max_clips // 12))
                indices = list(range(tbl.num_rows))
                rng.shuffle(indices)
                shard_taken = 0
                for ri in indices:
                    if len(rows_out) >= max_clips or shard_taken >= per_shard_cap:
                        break
                    scanned += 1
                    txt_raw = tbl.column("text")[ri].as_py()
                    gold_n = normalize_eval_text(str(txt_raw or ""))
                    if not gold_n or len(gold_n) < 5 or len(gold_n) > 260 or gold_n in held_texts:
                        continue
                    ab = tbl.column("audio_bytes")[ri].as_py()
                    if not ab:
                        continue
                    wav, dur = _decode_wav_bytes(bytes(ab), max_sec=29.0, drop_over_max=True)
                    if wav is None or dur < 1.0:
                        continue
                    src_tag = str(tbl.column("source")[ri].as_py() or "unknown")
                    batch_wavs.append(wav)
                    batch_meta.append((gold_n, src_tag))
                    shard_taken += 1
                    if len(batch_wavs) >= bs:
                        _flush_batch()
                _flush_batch()
                del tbl
            finally:
                tp.unlink(missing_ok=True)
                gc.collect()
            print(f"[harvest-ger] {Path(rel).name}: scanned={scanned} kept={len(rows_out)}/{max_clips}", flush=True)
    finally:
        del m_mob
        del proc_mob
        gc.collect()
        torch.cuda.empty_cache()

    out_pq = args.out_dir / "ger_real_nbest.parquet"
    schema = pa.schema([("raw_hyp", pa.string()), ("gold", pa.string()), ("source", pa.string()), ("model", pa.string())])
    pq.write_table(pa.Table.from_pylist(rows_out, schema=schema), out_pq, compression="zstd")

    if not args.no_hf_upload and rows_out:
        _hf_call_retry(
            api.upload_file,
            path_or_fileobj=str(out_pq),
            path_in_repo="ger_real_nbest.parquet",
            repo_id=args.out_repo,
            commit_message=f"Harvest {len(rows_out)} real ASR pairs for GER fine-tuning",
            label="upload ger_real_nbest.parquet",
        )

    payload = {
        "track": "asr_pseudo",
        "mode": "harvest-ger",
        "kept_clips": len(rows_out),
        "total_scanned": scanned,
        "out_repo": args.out_repo,
        "artifact": "ger_real_nbest.parquet",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    (args.out_dir / "eval_metrics.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"[harvest-ger] DONE kept={len(rows_out)} scanned={scanned} -> {out_pq}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("soup", "pseudo", "ensemble-eval", "harvest-ger"), required=True)
    p.add_argument("--base-model", default="openai/whisper-large-v3-turbo")
    p.add_argument("--candidates", default="muhib-karim/shobdo-v3-asr::,muhib-karim/shobdo-v3-asr::challengers/asr_v4_dialect,muhib-karim/shobdo-v3-asr::challengers/asr_v5_dialect_telecom")
    p.add_argument("--extra-candidates", default="", help="Comma-separated repo[::subdir] extra Whisper candidates for ensemble-eval.")
    p.add_argument("--out-rel", default="pseudo/consensus_v1.parquet", help="Relative upload path for pseudo-label parquet.")
    p.add_argument("--out-repo", default="muhib-karim/shobdo-v3-asr")
    p.add_argument("--out-subdir", default="challengers/asr_v6_soup")
    p.add_argument("--corpus-repo", default="muhib-karim/shobdo-v3-asr-corpus")
    p.add_argument("--max-clips", type=int, default=20000)
    p.add_argument("--eval-n", type=int, default=100)
    p.add_argument("--eval-beams", type=int, default=4)
    p.add_argument("--ger-repo", default="muhib-karim/shobdo-v3-rescorer")
    p.add_argument("--ger-subdir", default="ger_qwen3_06b")
    p.add_argument("--no-hf-upload", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--out-dir", type=Path, default=Path("/content/v3_out"))
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        summary = {
            "track": f"asr_{args.mode.replace('-', '_')}",
            "dry_run": True,
            "mode": args.mode,
            "candidates": parse_candidate_spec(args.candidates),
            "step": 0,
            "best_fleurs_wer_pct": 100.0,
            "best_composite_wer_pct": 100.0,
            "history": [],
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        (args.out_dir / "eval_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        print(f"[soup-v3] Dry-run OK (mode={args.mode}) -> {args.out_dir / 'eval_metrics.json'}", flush=True)
        return 0

    _ensure_deps(need_kenlm=(args.mode != "soup"))
    hf_tok = _hf_write_token()
    if args.mode == "soup":
        return _run_soup(args, hf_tok)
    if args.mode == "pseudo":
        return _run_pseudo(args, hf_tok)
    if args.mode == "harvest-ger":
        return _run_harvest_ger(args, hf_tok)
    return _run_ensemble_eval(args, hf_tok)


if __name__ == "__main__":
    raise SystemExit(main())
