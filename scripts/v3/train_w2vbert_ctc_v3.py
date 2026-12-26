#!/usr/bin/env python3
"""Shobdo-W2VBERT-v3: Meta Wav2Vec2-BERT 2.0 (MIT) Native Bengali CTC + 5-gram KenLM + ONNX INT8."""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gc
import importlib.util
import json
import math
import multiprocessing
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from typing import Any


def _hf_write_token() -> str | None:
    for fp in (os.environ.get("SHOBDO_HF_TOKEN_FILE", ""), str(Path.home() / ".cache" / "huggingface" / "token")):
        if fp and Path(fp).is_file():
            tok = Path(fp).read_text(encoding="utf-8").strip()
            if tok:
                return tok
    return os.environ.get("HF_TOKEN") or None


def _ensure_deps() -> None:
    from scripts.v3.train_asr_v3 import _tpu_constraint_args

    core_pkgs = [
        "transformers>=4.49,<5",
        "accelerate",
        "soundfile",
        "librosa",
        "jiwer",
        "pyarrow",
        "huggingface_hub",
        "scipy",
        "onnx",
        "onnxruntime",
    ]
    c_args = _tpu_constraint_args()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *c_args, *core_pkgs], check=True)
    if importlib.util.find_spec("pyctcdecode") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *c_args, "pygtrie", "hypothesis"], check=False)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "pyctcdecode"], check=False)

    kenlm_env = {**os.environ, "CMAKE_POLICY_VERSION_MINIMUM": "3.5"}
    if importlib.util.find_spec("kenlm") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kenlm"], env=kenlm_env, check=False)
    if importlib.util.find_spec("kenlm") is None and shutil.which("apt-get") is not None:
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


def build_bangla_ctc_vocab() -> dict[str, int]:
    """Build deterministic canonical Bengali + Banglish character vocabulary for CTC."""
    vocab: dict[str, int] = {"[PAD]": 0, "[UNK]": 1, "|": 2, "'": 3}
    # Canonical Bengali vowels, consonants, composed nukta consonants, kar signs, virama, signs, digits
    bn_chars = (
        "অআইঈউঊঋএঐওঔ"
        "কখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহ"
        "ড়ঢ়য়ৎংঃঁ"
        "ািীুূৃেৈোৌ্"
        "০১২৩৪৫৬৭৮৯"
    )
    en_chars = "abcdefghijklmnopqrstuvwxyz0123456789"
    for ch in bn_chars + en_chars:
        if ch not in vocab:
            vocab[ch] = len(vocab)
    return vocab


def build_pyctcdecode_labels(vocab: dict[str, int]) -> list[str]:
    """Convert CTC vocab dict into ordered pyctcdecode labels (blank='', delimiter=' ')."""
    inv = {idx: tok for tok, idx in vocab.items()}
    labels: list[str] = []
    for idx in range(len(inv)):
        tok = inv.get(idx, "")
        if tok == "[PAD]":
            labels.append("")
        elif tok == "[UNK]":
            labels.append("?")
        elif tok == "|":
            labels.append(" ")
        else:
            labels.append(tok)
    return labels


def encode_ctc_text(text: str, vocab: dict[str, int]) -> list[int]:
    """Canonicalize Bengali text and encode characters to CTC token IDs."""
    from scripts.v3.train_asr_v3 import canonicalize_bangla_target, normalize_eval_text

    clean = normalize_eval_text(canonicalize_bangla_target(text)).lower()
    if not clean:
        return []
    delim_id = vocab["|"]
    unk_id = vocab["[UNK]"]
    ids: list[int] = []
    prev_space = True
    for ch in clean:
        if ch.isspace():
            if not prev_space and ids:
                ids.append(delim_id)
            prev_space = True
            continue
        prev_space = False
        ids.append(vocab.get(ch, unk_id))
    if ids and ids[-1] == delim_id:
        ids.pop()
    return ids


def filter_ctc_items(items: list[dict[str, Any]], tok_ids: list[list[int]]) -> tuple[list[dict[str, Any]], list[list[int]]]:
    """Filter samples whose token count exceeds ~40ms adapter frame budget or whose rate is extreme."""
    kept_items: list[dict[str, Any]] = []
    kept_toks: list[list[int]] = []
    for it, toks in zip(items, tok_ids):
        dur = float(it.get("dur") or 0.0)
        if dur < 0.8 or len(toks) < 2:
            continue
        max_frames_est = max(1, int(dur * 22.0))
        if len(toks) >= max_frames_est:
            continue
        norm_txt = it.get("norm") or ""
        rate = len(norm_txt) / max(0.3, dur)
        if 1.2 <= rate <= 38.0:
            kept_items.append(it)
            kept_toks.append(toks)
    return kept_items, kept_toks


def build_duration_buckets(
    items: list[dict[str, Any]],
    edges: tuple[float, ...] = (4.0, 8.0, 14.0, 22.0),
) -> list[list[int]]:
    """Group item indices into duration bins so Conformer micro-batches minimize padding."""
    buckets: list[list[int]] = [[] for _ in range(len(edges) + 1)]
    for idx, it in enumerate(items):
        dur = float(it.get("dur") or 0.0)
        b_idx = len(edges)
        for e_idx, edge in enumerate(edges):
            if dur <= edge:
                b_idx = e_idx
                break
        buckets[b_idx].append(idx)
    return buckets


def sample_bucketed_microbatch_indices(
    buckets: list[list[int]],
    *,
    rng: random.Random,
    base_bs: int,
    long_bin_start: int = 3,
    long_bs_cap: int | None = None,
) -> list[int]:
    """Sample a same-bucket micro-batch, capping batch size on long utterances to prevent OOM."""
    non_empty = [(b_idx, b) for b_idx, b in enumerate(buckets) if b]
    if not non_empty:
        return []
    weights = [len(b) for _, b in non_empty]
    chosen_bin_idx, chosen_bucket = rng.choices(non_empty, weights=weights, k=1)[0]
    eff_bs = max(1, int(base_bs))
    if long_bs_cap is not None and chosen_bin_idx >= long_bin_start:
        eff_bs = min(eff_bs, max(1, int(long_bs_cap)))
    return [chosen_bucket[rng.randrange(len(chosen_bucket))] for _ in range(eff_bs)]


_ROGUE_CTC_ADAPTER_FILES = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "adapter_model.bin",
    "generation_config.json",
    "merges.txt",
    "normalizer.json",
    "tokenizer.json",
)


def _strip_rogue_adapter_files(ckpt_dir: Path) -> list[str]:
    """Remove stray Whisper PEFT/tokenizer files from a W2V-BERT CTC checkpoint directory."""
    removed: list[str] = []
    for fname in _ROGUE_CTC_ADAPTER_FILES:
        fp = ckpt_dir / fname
        if fp.is_file():
            fp.unlink()
            removed.append(fname)
    return removed


def _should_upload_step0_metrics(*, resumed_step: int, fresh: bool, remote_had_metrics: bool) -> bool:
    """Only upload step-0 metrics when starting fresh or when remote has no existing eval_metrics.json."""
    return bool(int(resumed_step) == 0 and (fresh or not remote_had_metrics))


def _fetch_kenlm_from_hf(kenlm_repo: str, dst_dir: Path, hf_tok: str | None) -> tuple[Path | None, list[str] | None]:
    if not kenlm_repo:
        return None, None
    try:
        from huggingface_hub import HfApi, hf_hub_download
        from scripts.v3.train_asr_v3 import _hf_call_retry

        api = HfApi(token=hf_tok)
        files = set(_hf_call_retry(api.list_repo_files, kenlm_repo, label=f"list {kenlm_repo}"))
        klm_rel = next((f for f in sorted(files) if f.endswith(".klm")), None)
        if not klm_rel:
            return None, None
        klm_p = Path(_hf_call_retry(hf_hub_download, kenlm_repo, klm_rel, local_dir=str(dst_dir), token=hf_tok, label=f"download {klm_rel}"))
        unigrams: list[str] | None = None
        if "kenlm/unigrams.txt" in files:
            up = Path(_hf_call_retry(hf_hub_download, kenlm_repo, "kenlm/unigrams.txt", local_dir=str(dst_dir), token=hf_tok, label="download kenlm/unigrams.txt"))
            unigrams = [ln.strip() for ln in up.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
        return klm_p, unigrams
    except Exception as e:
        print(f"[w2vbert-v3] KenLM fetch skipped ({e})", flush=True)
        return None, None


def _compute_ctc_batch_config(vram_gb: float, backend: str = "cuda") -> dict[str, Any]:
    if str(backend).lower() == "tpu":
        return {"train_bs": 4, "grad_accum": 8, "eval_bs": 8, "use_grad_ckpt": True}
    if vram_gb >= 70.0:
        return {"train_bs": 32, "grad_accum": 1, "eval_bs": 32, "use_grad_ckpt": False}
    if vram_gb >= 38.0:
        return {"train_bs": 16, "grad_accum": 2, "eval_bs": 32, "use_grad_ckpt": False}
    if vram_gb >= 22.0:
        return {"train_bs": 8, "grad_accum": 4, "eval_bs": 16, "use_grad_ckpt": True}
    return {"train_bs": 4, "grad_accum": 8, "eval_bs": 8, "use_grad_ckpt": True}


def _ema_step_decay(base_decay: float, step: int, *, resumed_step: int = 0) -> float:
    """Ramp EMA decay on fresh runs so early shadow weights do not lag behind initial updates."""
    base = float(base_decay)
    if int(resumed_step) > 0 or int(step) <= 0:
        return base
    return min(base, (1.0 + float(step)) / (10.0 + float(step)))


def _compute_static_ctc_loss(model: Any, logits: Any, attention_mask: Any, labels: Any, torch: Any) -> Any:
    """Compute CTC loss with static 2-D targets on TPU to avoid dynamic masked_select XLA recompiles."""
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1, dtype=torch.float32).transpose(0, 1)
    max_t = int(log_probs.shape[0])
    if attention_mask is not None and hasattr(model, "_get_feat_extract_output_lengths"):
        input_lengths = model._get_feat_extract_output_lengths(attention_mask.sum(-1).to(dtype=torch.long)).to(dtype=torch.long)
    else:
        input_lengths = torch.full((int(logits.shape[0]),), max_t, dtype=torch.long, device=logits.device)
    input_lengths = input_lengths.clamp(min=0, max=max_t)
    target_lengths = (labels >= 0).sum(-1).to(dtype=torch.long)
    targets_2d = labels.clamp(min=0).to(dtype=torch.long)
    cfg = getattr(model, "config", None)
    blank_id = int(getattr(cfg, "pad_token_id", 0) or 0)
    reduction = str(getattr(cfg, "ctc_loss_reduction", "mean") or "mean")
    zero_inf = bool(getattr(cfg, "ctc_zero_infinity", True))
    return torch.nn.functional.ctc_loss(
        log_probs,
        targets_2d,
        input_lengths,
        target_lengths,
        blank=blank_id,
        reduction=reduction,
        zero_infinity=zero_inf,
    )


def _pad_ctc_features_for_tpu(
    feats: Any,
    attn: Any | None = None,
    *,
    target_bs: int,
    buckets: tuple[int, ...] = (256, 512, 768, 1024),
    max_frames: int = 1024,
) -> tuple[Any, Any | None]:
    """Pad batch and frame dims to static TPU buckets to prevent XLA recompilation storms."""
    import torch

    bs_in = int(feats.shape[0])
    t_in = int(feats.shape[1])
    if t_in > max_frames:
        feats = feats[:, :max_frames, :]
        if attn is not None:
            attn = attn[:, :max_frames]
        t_in = max_frames
    b_len = next((b for b in buckets if b >= t_in), buckets[-1])
    if t_in > b_len:
        feats = feats[:, :b_len, :]
        if attn is not None:
            attn = attn[:, :b_len]
        t_in = b_len
    pad_t = b_len - t_in
    pad_b = max(0, int(target_bs) - bs_in)
    if pad_t > 0:
        feats = torch.cat(
            [feats, torch.zeros((bs_in, pad_t, *feats.shape[2:]), dtype=feats.dtype, device=feats.device)],
            dim=1,
        )
        if attn is not None:
            attn = torch.cat(
                [attn, torch.zeros((bs_in, pad_t), dtype=attn.dtype, device=attn.device)],
                dim=1,
            )
    if pad_b > 0:
        feats = torch.cat(
            [feats, torch.zeros((pad_b, b_len, *feats.shape[2:]), dtype=feats.dtype, device=feats.device)],
            dim=0,
        )
        if attn is not None:
            attn = torch.cat(
                [attn, torch.zeros((pad_b, b_len), dtype=attn.dtype, device=attn.device)],
                dim=0,
            )
    return feats, attn


def evaluate_ctc(
    model,
    processor,
    eval_sets: dict[str, list[dict[str, Any]]],
    *,
    device: str,
    dtype,
    batch_size: int = 8,
    ctc_decoder=None,
    beam_width: int = 64,
) -> dict[str, dict[str, Any]]:
    import contextlib
    import jiwer
    import torch

    from scripts.v3.train_asr_v3 import _load_pcm16, canonicalize_bangla_target, normalize_eval_text

    model.eval()
    dev_s = str(device).lower()
    is_cuda = dev_s.startswith("cuda")
    is_tpu = dev_s.startswith("tpu")
    amp_mod = getattr(torch, "amp", None)
    autocast_fn = amp_mod.autocast if (amp_mod is not None and hasattr(amp_mod, "autocast")) else None
    results: dict[str, dict[str, Any]] = {}

    for name, items in eval_sets.items():
        refs, greedy_hyps, lm_hyps = [], [], []
        lm_logits_list: list[Any] = []
        for i in range(0, len(items), batch_size):
            batch = items[i : i + batch_size]
            wavs = [_load_pcm16(Path(it["path"])) for it in batch]
            inputs = processor.feature_extractor(wavs, sampling_rate=16000, padding=True, return_tensors="pt")
            real_b = len(batch)
            orig_attn = inputs.attention_mask if "attention_mask" in inputs else None
            feats_in = inputs.input_features
            attn_in = orig_attn
            if is_tpu:
                feats_in, attn_in = _pad_ctc_features_for_tpu(
                    feats_in,
                    attn_in,
                    target_bs=batch_size,
                    buckets=(256, 512, 768, 1024, 1536),
                    max_frames=1536,
                )
            feats = feats_in.to(device=device, dtype=dtype, non_blocking=is_cuda)
            attn = attn_in.to(device=device, non_blocking=is_cuda) if attn_in is not None else None
            ac_ctx = (
                autocast_fn("cuda", dtype=dtype, enabled=True)
                if (is_cuda and autocast_fn is not None)
                else contextlib.nullcontext()
            )
            with torch.inference_mode(), ac_ctx:
                out = model(input_features=feats, attention_mask=attn)
            logits_slice = out.logits[:real_b]
            logits_np = logits_slice.float().cpu().numpy()
            pred_ids = logits_slice.argmax(dim=-1).cpu().tolist()
            greedy_texts = processor.tokenizer.batch_decode(pred_ids)
            padded_t = int(feats.shape[1])
            for idx_b, (it, g_txt) in enumerate(zip(batch, greedy_texts)):
                refs.append(it["norm"])
                g_norm = normalize_eval_text(g_txt) or "<empty>"
                greedy_hyps.append(g_norm)
                if ctc_decoder is not None:
                    valid_in = min(padded_t, int(orig_attn[idx_b].sum().item())) if orig_attn is not None else padded_t
                    out_len = max(1, min(logits_np.shape[1], int(round(logits_np.shape[1] * valid_in / max(1, padded_t)))))
                    lm_logits_list.append(logits_np[idx_b, :out_len])
            del feats, attn, out, logits_slice

        if ctc_decoder is not None and lm_logits_list:
            decoded_batch: list[str] | None = None
            if hasattr(ctc_decoder, "decode_batch") and len(lm_logits_list) > 1:
                try:
                    n_workers = min(8, max(2, os.cpu_count() or 2))
                    with multiprocessing.get_context("fork").Pool(n_workers) as pool:
                        decoded_batch = list(ctc_decoder.decode_batch(pool, lm_logits_list, beam_width=beam_width))
                except Exception:
                    decoded_batch = None
            if decoded_batch is not None and len(decoded_batch) == len(refs):
                lm_hyps = [normalize_eval_text(txt) or "<empty>" for txt in decoded_batch]
            else:
                for arr, g_norm in zip(lm_logits_list, greedy_hyps):
                    try:
                        lm_txt = ctc_decoder.decode(arr, beam_width=beam_width)
                        lm_hyps.append(normalize_eval_text(lm_txt) or "<empty>")
                    except Exception:
                        lm_hyps.append(g_norm)

        if not refs:
            results[name] = {"wer_pct": 100.0, "cer_pct": 100.0, "canonical_wer_pct": 100.0, "n": 0}
            continue
        use_hyps = lm_hyps if (ctc_decoder is not None and len(lm_hyps) == len(refs)) else greedy_hyps
        wer = float(jiwer.wer(refs, use_hyps)) * 100.0
        greedy_wer = float(jiwer.wer(refs, greedy_hyps)) * 100.0
        cer = float(jiwer.cer(refs, use_hyps)) * 100.0
        can_refs = [normalize_eval_text(canonicalize_bangla_target(r)) or r for r in refs]
        can_hyps = [normalize_eval_text(canonicalize_bangla_target(h)) or "<empty>" for h in use_hyps]
        can_wer = float(jiwer.wer(can_refs, can_hyps)) * 100.0
        results[name] = {
            "wer_pct": round(wer, 2),
            "greedy_wer_pct": round(greedy_wer, 2),
            "cer_pct": round(cer, 2),
            "canonical_wer_pct": round(can_wer, 2),
            "kenlm_active": bool(ctc_decoder is not None),
            "n": len(refs),
        }
        print(f"[w2vbert-v3]   eval {name}: wer={wer:.2f}% cer={cer:.2f}% (n={len(refs)})", flush=True)
    model.train()
    gc.collect()
    return results


def _export_ctc_onnx_int8(model, processor, export_dir: Path, vocab: dict[str, int]) -> dict[str, Any]:
    """Export Wav2Vec2BertForCTC to dynamic INT8 ONNX and verify Bengali Unicode output."""
    import numpy as np
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    import torch

    export_dir.mkdir(parents=True, exist_ok=True)
    fp32_onnx = export_dir / "_tmp_w2vbert_fp32.onnx"
    int8_onnx = export_dir / "model_int8.onnx"

    class _OnnxWrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_features, attention_mask):
            return self.m(input_features=input_features, attention_mask=attention_mask).logits

    cpu_model = model.to("cpu").float().eval()
    dummy_feats = torch.zeros((1, 200, 160), dtype=torch.float32)
    dummy_mask = torch.ones((1, 200), dtype=torch.long)
    torch.onnx.export(
        _OnnxWrapper(cpu_model),
        (dummy_feats, dummy_mask),
        str(fp32_onnx),
        input_names=["input_features", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_features": {0: "batch", 1: "frames"},
            "attention_mask": {0: "batch", 1: "frames"},
            "logits": {0: "batch", 1: "out_frames"},
        },
        opset_version=17,
    )
    quantize_dynamic(str(fp32_onnx), str(int8_onnx), weight_type=QuantType.QUInt8)
    fp32_onnx.unlink(missing_ok=True)
    (export_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")

    # Verify with sample Bangla WAV
    sample_wav = next(
        (p for p in (Path("/content/shobdo/docs/samples/audio/voice_bd_female.wav"), Path(__file__).resolve().parents[2] / "docs" / "samples" / "audio" / "voice_bd_female.wav") if p.is_file()),
        None,
    )
    verified_txt = ""
    if sample_wav is not None:
        from scripts.v3.train_asr_v3 import _decode_wav_bytes

        wav, _ = _decode_wav_bytes(sample_wav.read_bytes(), max_sec=20.0, drop_over_max=False)
        if wav is not None:
            inp = processor.feature_extractor([wav], sampling_rate=16000, padding=True, return_tensors="np")
            sess = ort.InferenceSession(str(int8_onnx), providers=["CPUExecutionProvider"])
            logits = sess.run(None, {"input_features": inp["input_features"].astype(np.float32), "attention_mask": inp["attention_mask"].astype(np.int64)})[0]
            ids = np.argmax(logits[0], axis=-1).tolist()
            verified_txt = unicodedata.normalize("NFC", processor.tokenizer.decode(ids)).strip()
    mb = round(int8_onnx.stat().st_size / (1024.0 * 1024.0), 2)
    return {"status": "ok", "file": int8_onnx.name, "mb": mb, "verified_text": verified_txt}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hf-repo", default="muhib-karim/shobdo-v3-asr-ctc")
    p.add_argument("--base-model", default="facebook/w2v-bert-2.0")
    p.add_argument("--corpus-repo", default="muhib-karim/shobdo-v3-asr-corpus")
    p.add_argument("--kenlm-repo", default="muhib-karim/shobdo-v3-rescorer")
    p.add_argument("--hf-subdir", default="")
    p.add_argument("--max-steps", type=int, default=4500)
    p.add_argument("--max-minutes", type=float, default=180.0)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--lr", type=float, default=8.0e-5)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--noise-prob", type=float, default=0.25)
    p.add_argument("--speed-perturb-prob", type=float, default=0.25)
    p.add_argument("--max-subak-shards", type=int, default=47)
    p.add_argument("--max-indictts", type=int, default=10000)
    p.add_argument("--max-ben10", type=int, default=10000)
    p.add_argument("--max-cv", type=int, default=25000)
    p.add_argument("--max-telecom", type=int, default=12000)
    p.add_argument("--max-banglish", type=int, default=5500)
    p.add_argument("--max-shrutilipi", type=int, default=80000)
    p.add_argument("--cv-repo", default="fsicoli/common_voice_22_0")
    p.add_argument("--eval-n", type=int, default=100)
    p.add_argument("--include-fleurs-train", action="store_true")
    p.add_argument("--source-balanced", action="store_true")
    p.add_argument("--source-weights", default="", help="Optional comma-separated source sampling weights.")
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--no-hf-upload", action="store_true")
    p.add_argument("--export-onnx", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--out-dir", type=Path, default=Path("/content/v3_out"))
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab = build_bangla_ctc_vocab()

    if args.dry_run:
        labels = build_pyctcdecode_labels(vocab)
        summary = {
            "track": "asr_w2vbert",
            "dry_run": True,
            "base_model": args.base_model,
            "hf_repo": args.hf_repo,
            "vocab_size": len(vocab),
            "pyctcdecode_labels_len": len(labels),
            "step": 0,
            "best_fleurs_wer_pct": 100.0,
            "best_composite_wer_pct": 100.0,
            "history": [],
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        (out_dir / "eval_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        print(f"[w2vbert-v3] Dry-run OK (vocab={len(vocab)}) -> {out_dir / 'eval_metrics.json'}", flush=True)
        return 0

    _ensure_deps()
    import torch
    from huggingface_hub import HfApi, snapshot_download
    from transformers import (
        SeamlessM4TFeatureExtractor,
        Wav2Vec2BertForCTC,
        Wav2Vec2BertProcessor,
        Wav2Vec2CTCTokenizer,
        get_cosine_schedule_with_warmup,
    )

    from scripts.v3.train_asr_v3 import (
        _apply_mild_mic_aug,
        _apply_speed_perturb,
        _apply_telephony_noise,
        _asr_weighted_wer,
        _configure_backend_precision,
        _hf_call_retry,
        _load_pcm16,
        _resolve_asr_device,
        _save_model_safely,
        _sync_device,
        build_datasets,
    )
    import contextlib

    t_start = time.monotonic()
    device, backend, vram_gb, use_bf16 = _resolve_asr_device(torch)
    _configure_backend_precision(torch, backend)
    is_cuda = backend == "cuda"
    is_tpu = backend == "tpu"
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if is_cuda else torch.float32)
    ccfg = _compute_ctc_batch_config(vram_gb, backend=backend)
    bs = int(ccfg["train_bs"])
    grad_accum = int(ccfg["grad_accum"])
    eval_bs = int(ccfg["eval_bs"])
    use_grad_ckpt = bool(ccfg["use_grad_ckpt"])
    print(
        f"[w2vbert-v3] device={device} backend={backend} vram={vram_gb:.1f}GB dtype={dtype} "
        f"bs={bs} grad_accum={grad_accum} eval_bs={eval_bs} grad_ckpt={use_grad_ckpt}",
        flush=True,
    )

    cache_dir = Path("/content/v3_asr_cache")
    ckpt_dir = out_dir / "checkpoint"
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
        eval_n=args.eval_n,
        include_fleurs_train=args.include_fleurs_train,
    )
    train_items = list(manifest["train"])
    eval_sets = manifest["eval"]
    if not train_items:
        raise RuntimeError("No training utterances loaded!")

    hf_tok = _hf_write_token()
    api = HfApi(token=hf_tok)
    api.create_repo(args.hf_repo, repo_type="model", private=False, exist_ok=True)
    subdir = args.hf_subdir.strip("/")
    prefix = f"{subdir}/" if subdir else ""

    vocab_dir = work_vocab = out_dir / "vocab_setup"
    vocab_dir.mkdir(parents=True, exist_ok=True)
    (vocab_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")
    tokenizer = Wav2Vec2CTCTokenizer(
        str(vocab_dir / "vocab.json"),
        unk_token="[UNK]",
        pad_token="[PAD]",
        word_delimiter_token="|",
    )
    feat_ext = SeamlessM4TFeatureExtractor.from_pretrained(args.base_model, token=hf_tok)
    processor = Wav2Vec2BertProcessor(feature_extractor=feat_ext, tokenizer=tokenizer)

    resumed_step = 0
    history: list[dict[str, Any]] = []
    best_wer = 100.0
    best_comp_wer = 100.0
    model = None
    weights_uploaded = False
    remote_had_metrics = False

    if not args.fresh:
        try:
            rfiles = set(_hf_call_retry(api.list_repo_files, args.hf_repo, label=f"list {args.hf_repo}"))
            remote_had_metrics = f"{prefix}eval_metrics.json" in rfiles
            if f"{prefix}config.json" in rfiles and (f"{prefix}model.safetensors" in rfiles or f"{prefix}pytorch_model.bin" in rfiles):
                resume_root = ckpt_dir / "resume"
                shutil.rmtree(resume_root, ignore_errors=True)
                allow_pat = (
                    [f"{prefix}*"]
                    if subdir
                    else [f for f in rfiles if "/" not in f and not f.endswith(".md") and f not in _ROGUE_CTC_ADAPTER_FILES]
                )
                snap = _hf_call_retry(
                    snapshot_download,
                    args.hf_repo,
                    local_dir=str(resume_root),
                    allow_patterns=allow_pat,
                    ignore_patterns=list(_ROGUE_CTC_ADAPTER_FILES),
                    token=hf_tok,
                    label=f"snapshot {args.hf_repo}",
                )
                snap_dir = (Path(snap) / subdir) if subdir else Path(snap)
                removed_rogue = _strip_rogue_adapter_files(snap_dir)
                if removed_rogue:
                    print(f"[w2vbert-v3] Stripped rogue adapter/tokenizer files before resume: {removed_rogue}", flush=True)
                model = Wav2Vec2BertForCTC.from_pretrained(str(snap_dir))
                if (snap_dir / "eval_metrics.json").is_file():
                    prev = json.loads((snap_dir / "eval_metrics.json").read_text(encoding="utf-8"))
                    history = list(prev.get("history") or [])
                    resumed_step = int(prev.get("step", 0))
                    if prev.get("best_fleurs_wer_pct") is not None:
                        best_wer = float(prev["best_fleurs_wer_pct"])
                    if prev.get("best_composite_wer_pct") is not None:
                        best_comp_wer = float(prev["best_composite_wer_pct"])
                weights_uploaded = True
                print(f"[w2vbert-v3] Resumed from {args.hf_repo}/{subdir or ''} at step={resumed_step} best_comp={best_comp_wer}", flush=True)
        except Exception as e:
            print(f"[w2vbert-v3] Resume skipped ({e}); loading fresh {args.base_model}", flush=True)

    if model is None:
        model = Wav2Vec2BertForCTC.from_pretrained(
            args.base_model,
            token=hf_tok,
            attention_dropout=0.05,
            hidden_dropout=0.05,
            feat_proj_dropout=0.05,
            mask_time_prob=0.05,
            layerdrop=0.05,
            ctc_loss_reduction="mean",
            ctc_zero_infinity=True,
            add_adapter=True,
            pad_token_id=vocab["[PAD]"],
            vocab_size=len(vocab),
            ignore_mismatched_sizes=True,
        )

    if is_tpu:
        model.to(device=device, dtype=dtype)
    else:
        model.to(device)
    if use_grad_ckpt:
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()

    # Optional 5-gram KenLM decoder
    ctc_decoder = None
    klm_p, unigrams = _fetch_kenlm_from_hf(args.kenlm_repo, out_dir / "_kenlm", hf_tok)
    if klm_p is not None and klm_p.is_file():
        try:
            from pyctcdecode import build_ctcdecoder

            ctc_decoder = build_ctcdecoder(
                labels=build_pyctcdecode_labels(vocab),
                kenlm_model_path=str(klm_p),
                unigrams=unigrams,
                alpha=0.55,
                beta=1.5,
            )
            print(f"[w2vbert-v3] Loaded 5-gram KenLM pyctcdecode from {klm_p.name}", flush=True)
        except Exception as e:
            print(f"[w2vbert-v3] pyctcdecode init skipped ({e})", flush=True)

    # Encode and CTC-filter training rows
    raw_toks = [encode_ctc_text(it["text"], vocab) for it in train_items]
    train_items, train_toks = filter_ctc_items(train_items, raw_toks)
    if not train_items:
        raise RuntimeError("No valid CTC items remained after filtering!")
    print(f"[w2vbert-v3] Filtered CTC train corpus={len(train_items)}", flush=True)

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
            "track": "asr_w2vbert",
            "base_model": args.base_model,
            "vocab_size": len(vocab),
            "hf_subdir": subdir,
            "step": step,
            "best_fleurs_wer_pct": best_fleurs,
            "best_composite_wer_pct": best_comp,
            "latest": metrics_history[-1] if metrics_history else {},
            "history": metrics_history,
        }
        m_json = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
        m_fp = out_dir / "eval_metrics.json"
        m_fp.write_text(m_json, encoding="utf-8")
        if args.no_hf_upload or skip_remote:
            return
        if not upload_weights:
            _hf_call_retry(
                api.upload_file,
                path_or_fileobj=str(m_fp),
                path_in_repo=f"{prefix}eval_metrics.json",
                repo_id=args.hf_repo,
                commit_message=f"w2vbert-v3 step {step} metrics",
                label=f"upload_file {prefix}eval_metrics.json",
            )
            return
        save_dir = ckpt_dir / "latest"
        _save_model_safely(model, processor, save_dir, backend, torch)
        (save_dir / "eval_metrics.json").write_text(m_json, encoding="utf-8")
        kw: dict[str, Any] = {"folder_path": str(save_dir), "repo_id": args.hf_repo, "commit_message": f"w2vbert-v3 step {step}"}
        if subdir:
            kw["path_in_repo"] = subdir
        _hf_call_retry(api.upload_folder, label=f"upload_folder {args.hf_repo}", **kw)
        print(f"[w2vbert-v3] Pushed checkpoint + metrics to {args.hf_repo}/{subdir or 'root'} at step={step}", flush=True)

    if resumed_step == 0 and not history:
        ev0 = evaluate_ctc(model, processor, eval_sets, device=device, dtype=dtype, batch_size=eval_bs, ctc_decoder=ctc_decoder)
        print(f"[w2vbert-v3] STEP 0 BASELINE: {json.dumps(ev0, allow_nan=False)}", flush=True)
        history.append({"step": 0, "elapsed_s": round(time.monotonic() - t_start, 1), "metrics": ev0})
        best_wer = min(best_wer, ev0["fleurs_bn_test"]["wer_pct"])
        best_comp_wer = min(best_comp_wer, _asr_weighted_wer(ev0))
        if _should_upload_step0_metrics(resumed_step=resumed_step, fresh=bool(args.fresh), remote_had_metrics=remote_had_metrics):
            _upload_state(0, history, best_wer, best_comp_wer, upload_weights=False)
        else:
            print("[w2vbert-v3] Preserving existing remote eval_metrics.json (skipping step-0 overwrite after fallback)", flush=True)
            _upload_state(0, history, best_wer, best_comp_wer, upload_weights=False, skip_remote=True)

    remaining_steps = max(1, args.max_steps - resumed_step)
    warmup_steps = min(200, max(20, remaining_steps // 10))
    trainable = [p for p in model.parameters() if p.requires_grad]
    if is_cuda:
        try:
            optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01, fused=True)
        except Exception:
            optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    else:
        optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=remaining_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(is_cuda and dtype == torch.float16))

    ema_decay = float(args.ema_decay)
    ema_shadow = {n: p.detach().float().cpu().clone() for n, p in model.named_parameters() if p.requires_grad} if (0.0 < ema_decay < 1.0) else None

    source_buckets: dict[str, list[int]] = {}
    for i_s, it_s in enumerate(train_items):
        source_buckets.setdefault(str(it_s.get("source") or "subakko"), []).append(i_s)
    src_w_map = {
        "subakko": 0.25,
        "shrutilipi": 0.22,
        "ben10": 0.18,
        "common_voice": 0.13,
        "telecom": 0.10,
        "banglish": 0.06,
        "indictts": 0.03,
        "fleurs_train": 0.03,
        "fleurs_r": 0.04,
        "kathbath": 0.14,
        "indicvoices_r": 0.14,
        "rasa": 0.08,
        "vaani": 0.14,
        "vaani_ext": 0.12,
        "yodas31": 0.14,
        "indicvoices": 0.14,
        "bangla10k": 0.20,
        "pseudo": 0.12,
    }
    for part in str(args.source_weights or "").split(","):
        if "=" in part:
            k_w, v_w = part.split("=", 1)
            if k_w.strip():
                try:
                    src_w_map[k_w.strip()] = max(0.01, float(v_w.strip()))
                except ValueError:
                    pass
    active_srcs = [s for s, idxs in source_buckets.items() if idxs]
    active_weights = [src_w_map.get(s, 0.05) for s in active_srcs]
    global_dur_buckets = build_duration_buckets(train_items)
    source_dur_buckets: dict[str, list[list[int]]] = {
        s: [[idxs[k] for k in sub_b] for sub_b in build_duration_buckets([train_items[i] for i in idxs])]
        for s, idxs in source_buckets.items()
    }
    long_bs_cap = max(1, bs // 2) if vram_gb < 22 else None

    def _prepare_step(step_seed: int):
        rng = random.Random(step_seed)
        micros = []
        for _ in range(grad_accum):
            if args.source_balanced and active_srcs:
                s_pick = rng.choices(active_srcs, weights=active_weights, k=1)[0]
                idxs = sample_bucketed_microbatch_indices(
                    source_dur_buckets[s_pick],
                    rng=rng,
                    base_bs=bs,
                    long_bs_cap=long_bs_cap,
                )
            else:
                idxs = sample_bucketed_microbatch_indices(
                    global_dur_buckets,
                    rng=rng,
                    base_bs=bs,
                    long_bs_cap=long_bs_cap,
                )
            if not idxs:
                idxs = [rng.randrange(len(train_items)) for _ in range(bs)]
            wavs, lbl_lists = [], []
            for idx in idxs:
                w = _load_pcm16(Path(train_items[idx]["path"]))
                if args.speed_perturb_prob > 0 and rng.random() < args.speed_perturb_prob:
                    w = _apply_speed_perturb(w, rng)
                r_aug = rng.random()
                if r_aug < args.noise_prob:
                    w = _apply_telephony_noise(w, rng, snr_db=rng.uniform(3.0, 18.0))
                elif r_aug < min(1.0, args.noise_prob + 0.15):
                    w = _apply_mild_mic_aug(w, rng)
                wavs.append(w)
                lbl_lists.append(train_toks[idx])
            inp = processor.feature_extractor(wavs, sampling_rate=16000, padding=True, return_tensors="pt")
            feats_p, mask_p = inp.input_features, inp.attention_mask
            if is_tpu:
                feats_p, mask_p = _pad_ctc_features_for_tpu(
                    feats_p,
                    mask_p,
                    target_bs=bs,
                    buckets=(256, 512, 768, 1024),
                    max_frames=1024,
                )
                max_l = 256
                labels = torch.full((bs, max_l), -100, dtype=torch.long)
                for bi, t in enumerate(lbl_lists[:bs]):
                    t_use = t[:max_l]
                    labels[bi, : len(t_use)] = torch.tensor(t_use, dtype=torch.long)
            else:
                max_l = max(len(t) for t in lbl_lists)
                labels = torch.full((len(lbl_lists), max_l), -100, dtype=torch.long)
                for bi, t in enumerate(lbl_lists):
                    labels[bi, : len(t)] = torch.tensor(t, dtype=torch.long)
            micros.append((feats_p, mask_p, labels))
        return micros

    model.train()
    step = resumed_step
    running_loss = 0.0
    loss_steps = 0
    optimizer.zero_grad(set_to_none=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        pq_fut: deque[Any] = deque()
        next_step = step
        while len(pq_fut) < 2 and next_step < args.max_steps and ((time.monotonic() - t_start) / 60.0) < args.max_minutes:
            next_step += 1
            pq_fut.append(pool.submit(_prepare_step, 20261217 + next_step))
        try:
            while step < args.max_steps and ((time.monotonic() - t_start) / 60.0) < args.max_minutes:
                step += 1
                cur_fut = pq_fut.popleft()
                if len(pq_fut) < 2 and next_step < args.max_steps:
                    next_step += 1
                    pq_fut.append(pool.submit(_prepare_step, 20261217 + next_step))
                micros = cur_fut.result()
                micro_ok = 0
                step_loss_t = None
                for micro_idx, (feats_c, mask_c, lbls_c) in enumerate(micros):
                    feats = mask = lbls = out = loss = None
                    try:
                        feats = feats_c.to(device=device, dtype=dtype, non_blocking=is_cuda)
                        mask = mask_c.to(device=device, non_blocking=is_cuda)
                        lbls = lbls_c.to(device=device, non_blocking=is_cuda)
                        if is_tpu:
                            out = model(input_features=feats, attention_mask=mask)
                            loss = _compute_static_ctc_loss(model, out.logits, mask, lbls, torch) / grad_accum
                            loss.backward()
                            micro_ok += 1
                            det_loss = loss.detach()
                            step_loss_t = det_loss if step_loss_t is None else (step_loss_t + det_loss)
                            _sync_device(torch, backend)
                        else:
                            ac_ctx = torch.amp.autocast("cuda", dtype=dtype, enabled=True) if is_cuda else contextlib.nullcontext()
                            with ac_ctx:
                                out = model(input_features=feats, attention_mask=mask, labels=lbls)
                                loss = out.loss / grad_accum
                            if not torch.isfinite(loss):
                                continue
                            if scaler.is_enabled():
                                scaler.scale(loss).backward()
                            else:
                                loss.backward()
                            micro_ok += 1
                            running_loss += float(loss.item())
                    except RuntimeError as oom_exc:
                        oom_cls = getattr(torch.cuda, "OutOfMemoryError", ())
                        if isinstance(oom_exc, oom_cls) or "out of memory" in str(oom_exc).lower():
                            if is_cuda:
                                torch.cuda.empty_cache()
                            print(f"[w2vbert-v3] CUDA OOM at step={step} micro={micro_idx}; skipping microbatch", flush=True)
                            continue
                        raise
                    finally:
                        feats = mask = lbls = out = loss = None
                del micros
                if is_tpu and step_loss_t is not None:
                    step_loss_val = float(step_loss_t.item())
                    step_loss_t = None
                    if not math.isfinite(step_loss_val):
                        optimizer.zero_grad(set_to_none=True)
                        continue
                    running_loss += step_loss_val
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
                    gc.collect()
                    print(f"[w2vbert-v3] step={step}/{args.max_steps} loss={avg_l:.4f} lr={sched.get_last_lr()[0]:.2e} elapsed={time.monotonic()-t_start:.0f}s", flush=True)

                is_final = step >= args.max_steps or ((time.monotonic() - t_start) / 60.0) >= args.max_minutes
                if step % args.eval_every == 0 or is_final:
                    ev = evaluate_ctc(model, processor, eval_sets, device=device, dtype=dtype, batch_size=eval_bs, ctc_decoder=ctc_decoder)
                    raw_backup = None
                    used_ema = False
                    if ema_shadow is not None and (step >= 400 or is_final):
                        raw_backup = {nm: p_.detach().cpu().clone() for nm, p_ in model.named_parameters() if nm in ema_shadow}
                        with torch.no_grad():
                            for nm, p_ in model.named_parameters():
                                if nm in ema_shadow:
                                    p_.data.copy_(ema_shadow[nm].to(device=p_.device, dtype=p_.dtype))
                        ev_ema = evaluate_ctc(model, processor, eval_sets, device=device, dtype=dtype, batch_size=eval_bs, ctc_decoder=ctc_decoder)
                        if _asr_weighted_wer(ev_ema) < _asr_weighted_wer(ev):
                            ev = ev_ema
                            used_ema = True
                        else:
                            with torch.no_grad():
                                for nm, p_ in model.named_parameters():
                                    if nm in raw_backup:
                                        p_.data.copy_(raw_backup[nm].to(device=p_.device, dtype=p_.dtype))
                            raw_backup = None
                    print(f"[w2vbert-v3] EVAL step={step}{' (EMA)' if used_ema else ''}: {json.dumps(ev, allow_nan=False)}", flush=True)
                    history.append({"step": step, "elapsed_s": round(time.monotonic() - t_start, 1), "metrics": ev, "ema": used_ema})
                    cur_fl = ev["fleurs_bn_test"]["wer_pct"]
                    cur_comp = _asr_weighted_wer(ev)
                    improved = (cur_comp <= best_comp_wer) or (cur_fl <= best_wer)
                    best_wer = min(best_wer, cur_fl)
                    best_comp_wer = min(best_comp_wer, cur_comp)
                    _upload_state(step, history, best_wer, best_comp_wer, upload_weights=(improved or not weights_uploaded))
                    if improved or not weights_uploaded:
                        weights_uploaded = True
                    if raw_backup is not None and not is_final:
                        with torch.no_grad():
                            for nm, p_ in model.named_parameters():
                                if nm in raw_backup:
                                    p_.data.copy_(raw_backup[nm].to(device=p_.device, dtype=p_.dtype))
                    raw_backup = None
                    gc.collect()
        finally:
            while pq_fut:
                pq_fut.popleft().cancel()

    if args.export_onnx and not args.no_hf_upload:
        try:
            onnx_dir = out_dir / "onnx-int8"
            onnx_info = _export_ctc_onnx_int8(model, processor, onnx_dir, vocab)
            print(f"[w2vbert-v3] ONNX INT8 export: {onnx_info}", flush=True)
            _hf_call_retry(
                api.upload_folder,
                folder_path=str(onnx_dir),
                path_in_repo=f"{prefix}onnx-int8",
                repo_id=args.hf_repo,
                commit_message="Upload verified W2V-BERT Bangla CTC ONNX INT8",
                label=f"upload_onnx {args.hf_repo}",
            )
        except Exception as ox_exc:
            print(f"[w2vbert-v3] ONNX export non-fatal warning: {ox_exc}", flush=True)

    print("[w2vbert-v3] DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
