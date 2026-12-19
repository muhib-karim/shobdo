#!/usr/bin/env python3
"""Shobdo-Qwen3-ASR-v3: Apache-2.0 Qwen3-ASR (0.6B/1.7B) native Bengali BPE fine-tuning."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from typing import Any


def _hf_write_token() -> str | None:
    for fp in (os.environ.get("SHOBDO_HF_TOKEN_FILE", ""), str(Path.home() / ".cache" / "huggingface" / "token")):
        if fp and Path(fp).is_file():
            tok = Path(fp).read_text(encoding="utf-8").strip()
            if tok:
                return tok
    return os.environ.get("HF_TOKEN") or None


def _ensure_deps() -> None:
    core_pkgs = [
        "transformers>=4.57,<5",
        "peft",
        "accelerate",
        "soundfile",
        "librosa",
        "jiwer",
        "pyarrow",
        "huggingface_hub",
        "scipy",
    ]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *core_pkgs], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "qwen-asr"], check=False)


def discover_lora_targets(model) -> list[str]:
    """Dynamically inspect linear module leaf names so LoRA matches Qwen3-ASR internals cleanly."""
    preferred = {"q_proj", "k_proj", "v_proj", "o_proj", "out_proj", "gate_proj", "up_proj", "down_proj", "fc1", "fc2"}
    found: set[str] = set()
    for name, mod in model.named_modules():
        leaf = name.split(".")[-1]
        if leaf in preferred and hasattr(mod, "weight"):
            found.add(leaf)
    return sorted(found) if found else ["q_proj", "k_proj", "v_proj", "o_proj"]


def _enable_qwen_grad_checkpointing(model: Any) -> dict[str, bool]:
    """Enable input-require-grads and gradient checkpointing across PEFT/thinker wrappers cleanly."""
    candidates: list[Any] = []
    seen_ids: set[int] = set()
    bfs = [model]
    while bfs:
        cur = bfs.pop(0)
        if cur is None or id(cur) in seen_ids:
            continue
        seen_ids.add(id(cur))
        candidates.append(cur)
        for attr in ("base_model", "model", "thinker", "language_model", "audio_tower"):
            nxt = getattr(cur, attr, None)
            if nxt is not None and id(nxt) not in seen_ids:
                bfs.append(nxt)

    def _require_grad_hook(_mod: Any, _inp: Any, out: Any) -> None:
        if hasattr(out, "requires_grad_") and not getattr(out, "requires_grad", False):
            out.requires_grad_(True)

    input_grads = False
    for cand in candidates:
        fn = getattr(cand, "enable_input_require_grads", None)
        if not callable(fn):
            continue
        try:
            fn()
            input_grads = True
            break
        except (NotImplementedError, AttributeError, ValueError, TypeError):
            continue

    if not input_grads:
        for cand in candidates:
            emb_fn = getattr(cand, "get_input_embeddings", None)
            if not callable(emb_fn):
                continue
            try:
                emb = emb_fn()
            except (NotImplementedError, AttributeError, ValueError, TypeError):
                continue
            reg = getattr(emb, "register_forward_hook", None)
            if emb is not None and callable(reg):
                reg(_require_grad_hook)
                input_grads = True
                break

    if not input_grads and hasattr(model, "named_modules"):
        for mod_name, mod in model.named_modules():
            if mod_name.endswith("embed_tokens") or mod_name.endswith("conv2"):
                reg = getattr(mod, "register_forward_hook", None)
                if callable(reg):
                    reg(_require_grad_hook)
                    input_grads = True

    grad_ckpt = False
    for cand in candidates:
        gc_fn = getattr(cand, "gradient_checkpointing_enable", None)
        if not callable(gc_fn):
            continue
        try:
            gc_fn(gradient_checkpointing_kwargs={"use_reentrant": False})
            grad_ckpt = True
            break
        except (NotImplementedError, AttributeError, ValueError, TypeError):
            continue

    return {"input_grads": input_grads, "grad_ckpt": grad_ckpt}


def _patch_qwen3_forward(model: Any) -> bool:
    """Route missing outer Qwen3ASRForConditionalGeneration.forward() calls to self.thinker."""
    if not hasattr(model, "thinker"):
        return False
    model_cls = type(model)
    cur_fwd = getattr(model, "forward", None)
    if getattr(model_cls.__dict__.get("forward", None), "_shobdo_thinker_patched", False):
        return False
    if getattr(cur_fwd, "__name__", "") != "_forward_unimplemented" and "forward" in model_cls.__dict__:
        return False

    def _thinker_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        return self.thinker(*args, **kwargs)

    _thinker_forward._shobdo_thinker_patched = True  # type: ignore[attr-defined]
    model_cls.forward = _thinker_forward  # type: ignore[assignment]
    return True


def mask_prompt_labels(input_ids, prompt_len: int, pad_id: int | None = None):
    """Mask prompt tokens and optional pad tokens with -100 so loss applies to transcription only."""
    labels = list(input_ids)
    limit = min(len(labels), max(0, int(prompt_len)))
    for i in range(limit):
        labels[i] = -100
    if pad_id is not None:
        for i in range(limit, len(labels)):
            if labels[i] == pad_id:
                labels[i] = -100
    return labels


def _load_qwen3_asr(model_id: str, dtype, hf_tok: str | None):
    """Load Qwen3-ASR underlying PyTorch model + processor across qwen-asr or transformers backends."""
    try:
        from qwen_asr import Qwen3ASRModel

        wrapper = Qwen3ASRModel.from_pretrained(model_id, dtype=dtype, device_map=None)
        model = getattr(wrapper, "model", wrapper)
        processor = getattr(wrapper, "processor", None)
        if processor is None:
            from transformers import AutoProcessor

            processor = AutoProcessor.from_pretrained(model_id, token=hf_tok, trust_remote_code=True)
        return model, processor, wrapper
    except Exception as exc1:
        try:
            from transformers import AutoModelForCausalLM, AutoProcessor

            processor = AutoProcessor.from_pretrained(model_id, token=hf_tok, trust_remote_code=True)
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, token=hf_tok, trust_remote_code=True)
            return model, processor, None
        except Exception as exc2:
            raise RuntimeError(f"Failed loading {model_id}: qwen_asr={exc1}; transformers={exc2}") from exc2


def _format_prompt_and_target(processor, wav, target_text: str | None = None) -> tuple[dict[str, Any], int]:
    """Encode audio + prompt (and optional Bengali target) via processor safely."""
    import torch

    msgs = [
        {"role": "system", "content": ""},
        {"role": "user", "content": [{"type": "audio", "audio": wav}, {"type": "text", "text": "Transcribe the Bengali speech accurately."}]},
    ]
    if hasattr(processor, "apply_chat_template"):
        prompt_str = processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    else:
        prompt_str = "<|audio_pad|>language Bengali<asr_text>"

    if target_text is None:
        prompt_inputs = processor(text=[prompt_str], audio=[wav], sampling_rate=16000, return_tensors="pt", padding=True)
        prompt_len = int(prompt_inputs["input_ids"].shape[1])
        return dict(prompt_inputs), prompt_len

    tok = getattr(processor, "tokenizer", None)
    eos = getattr(tok, "eos_token", "") or ""
    target_suffix = f"{target_text}{eos}"
    full_str = f"{prompt_str}{target_suffix}"
    full_inputs = processor(text=[full_str], audio=[wav], sampling_rate=16000, return_tensors="pt", padding=True)
    ids = full_inputs["input_ids"][0].tolist()

    prompt_len: int | None = None
    if callable(tok):
        try:
            tok_res = tok(target_suffix, add_special_tokens=False)
            target_ids = list(tok_res.get("input_ids") if isinstance(tok_res, dict) else getattr(tok_res, "input_ids", []))
            if target_ids and len(ids) >= len(target_ids) and ids[-len(target_ids) :] == target_ids:
                prompt_len = len(ids) - len(target_ids)
        except Exception:
            prompt_len = None

    if prompt_len is None:
        prompt_inputs = processor(text=[prompt_str], audio=[wav], sampling_rate=16000, return_tensors="pt", padding=True)
        prompt_len = int(prompt_inputs["input_ids"].shape[1])

    pad_id = getattr(tok, "pad_token_id", None)
    lbl = mask_prompt_labels(ids, prompt_len=prompt_len, pad_id=pad_id)
    out = dict(full_inputs)
    out["labels"] = torch.tensor([lbl], dtype=torch.long)
    return out, prompt_len


def _iter_qwen_submodules(model: Any) -> list[Any]:
    """Collect unique model/wrapper/thinker/language_model nodes via BFS."""
    nodes: list[Any] = []
    seen_ids: set[int] = set()
    bfs = [model]
    while bfs:
        cur = bfs.pop(0)
        if cur is None or id(cur) in seen_ids:
            continue
        seen_ids.add(id(cur))
        nodes.append(cur)
        for attr in ("base_model", "model", "thinker", "language_model"):
            nxt = getattr(cur, attr, None)
            if nxt is not None and id(nxt) not in seen_ids:
                bfs.append(nxt)
    return nodes


def evaluate_qwen3(model, processor, wrapper, eval_sets: dict[str, list[dict[str, Any]]], *, device: str, dtype) -> dict[str, dict[str, Any]]:
    import contextlib
    import jiwer
    import torch

    from scripts.v3.train_asr_v3 import _load_pcm16, canonicalize_bangla_target, normalize_eval_text

    model.eval()
    eval_nodes = _iter_qwen_submodules(model)
    saved_use_cache: list[tuple[Any, Any]] = []
    for node in eval_nodes:
        cfg = getattr(node, "config", None)
        if cfg is not None and hasattr(cfg, "use_cache"):
            saved_use_cache.append((cfg, getattr(cfg, "use_cache")))
            try:
                cfg.use_cache = True
            except Exception:
                pass
    disabled_gc_nodes: list[Any] = []
    for node in eval_nodes:
        if bool(getattr(node, "is_gradient_checkpointing", False)) and callable(getattr(node, "gradient_checkpointing_disable", None)):
            try:
                node.gradient_checkpointing_disable()
                disabled_gc_nodes.append(node)
            except Exception:
                pass

    amp_mod = getattr(torch, "amp", None)
    autocast_fn = amp_mod.autocast if (amp_mod is not None and hasattr(amp_mod, "autocast")) else None
    results: dict[str, dict[str, Any]] = {}

    use_wrapper = bool(wrapper is not None and hasattr(wrapper, "transcribe") and not hasattr(model, "peft_config"))
    wrapper_lang: str | None = None
    if use_wrapper:
        sup = getattr(wrapper, "supported_languages", None) or getattr(getattr(wrapper, "model", None), "supported_languages", None)
        if isinstance(sup, (list, tuple, set)) and "Bengali" in sup:
            wrapper_lang = "Bengali"

    try:
        for name, items in eval_sets.items():
            refs, hyps = [], []
            warn_count = 0
            for item_idx, it in enumerate(items, 1):
                wav = _load_pcm16(Path(it["path"]))
                hyp_txt = ""
                used_wrapper_ok = False
                if use_wrapper:
                    try:
                        res = wrapper.transcribe(audio=(wav, 16000), language=wrapper_lang)
                        hyp_txt = str(getattr(res[0], "text", res[0]) if res else "")
                        used_wrapper_ok = True
                    except Exception as w_exc:
                        if wrapper_lang is not None and "unsupported language" in str(w_exc).lower():
                            wrapper_lang = None
                            try:
                                res = wrapper.transcribe(audio=(wav, 16000), language=None)
                                hyp_txt = str(getattr(res[0], "text", res[0]) if res else "")
                                used_wrapper_ok = True
                            except Exception as w_exc2:
                                w_exc = w_exc2
                        if not used_wrapper_ok:
                            print(f"[qwen3-asr] wrapper.transcribe fallback to model.generate: {w_exc}", flush=True)
                            use_wrapper = False

                if not used_wrapper_ok:
                    try:
                        pinp, plen = _format_prompt_and_target(processor, wav, target_text=None)
                        pinp_dev = {k: (v.to(device=device, dtype=dtype) if hasattr(v, "dtype") and v.is_floating_point() else v.to(device=device)) for k, v in pinp.items() if hasattr(v, "to")}
                        ac_ctx = autocast_fn("cuda", dtype=dtype, enabled=(device == "cuda")) if autocast_fn is not None else contextlib.nullcontext()
                        with torch.inference_mode(), ac_ctx:
                            gen = model.generate(**pinp_dev, max_new_tokens=300, do_sample=False)
                        gen_ids = getattr(gen, "sequences", gen)
                        gen_suffix = (
                            gen_ids[:, plen:]
                            if (hasattr(gen_ids, "shape") and len(gen_ids.shape) >= 2 and gen_ids.shape[1] > plen)
                            else gen_ids
                        )
                        tok = getattr(processor, "tokenizer", processor)
                        hyp_txt = tok.batch_decode(gen_suffix, skip_special_tokens=True)[0]
                        if "<asr_text>" in hyp_txt:
                            hyp_txt = hyp_txt.split("<asr_text>", 1)[-1]
                    except Exception as e:
                        if warn_count < 3:
                            warn_count += 1
                            print(f"[qwen3-asr] Eval item warning: {e}", flush=True)
                refs.append(it["norm"])
                hyps.append(normalize_eval_text(hyp_txt) or "<empty>")
                if item_idx % 25 == 0 and item_idx < len(items):
                    print(f"[qwen3-asr]   eval {name}: {item_idx}/{len(items)} items...", flush=True)

            if not refs:
                results[name] = {"wer_pct": 100.0, "cer_pct": 100.0, "canonical_wer_pct": 100.0, "n": 0}
                continue
            wer = float(jiwer.wer(refs, hyps)) * 100.0
            cer = float(jiwer.cer(refs, hyps)) * 100.0
            can_refs = [normalize_eval_text(canonicalize_bangla_target(r)) or r for r in refs]
            can_hyps = [normalize_eval_text(canonicalize_bangla_target(h)) or "<empty>" for h in hyps]
            can_wer = float(jiwer.wer(can_refs, can_hyps)) * 100.0
            results[name] = {"wer_pct": round(wer, 2), "cer_pct": round(cer, 2), "canonical_wer_pct": round(can_wer, 2), "n": len(refs)}
            print(f"[qwen3-asr]   eval {name}: wer={wer:.2f}% cer={cer:.2f}% (n={len(refs)})", flush=True)
    finally:
        for cfg, prev_cache in saved_use_cache:
            try:
                cfg.use_cache = prev_cache
            except Exception:
                pass
        for node in disabled_gc_nodes:
            try:
                node.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except Exception:
                try:
                    node.gradient_checkpointing_enable()
                except Exception:
                    pass
        model.train()
    return results


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hf-repo", default="muhib-karim/shobdo-v3-asr-qwen")
    p.add_argument("--base-model", default="Qwen/Qwen3-ASR-0.6B")
    p.add_argument("--corpus-repo", default="muhib-karim/shobdo-v3-asr-corpus")
    p.add_argument("--hf-subdir", default="")
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--full-finetune", action="store_true")
    p.add_argument("--max-steps", type=int, default=2500)
    p.add_argument("--max-minutes", type=float, default=180.0)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--lr", type=float, default=1.0e-4)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--noise-prob", type=float, default=0.25)
    p.add_argument("--speed-perturb-prob", type=float, default=0.20)
    p.add_argument("--max-subak-shards", type=int, default=47)
    p.add_argument("--max-indictts", type=int, default=10000)
    p.add_argument("--max-ben10", type=int, default=10000)
    p.add_argument("--max-cv", type=int, default=25000)
    p.add_argument("--max-telecom", type=int, default=12000)
    p.add_argument("--max-banglish", type=int, default=5500)
    p.add_argument("--max-shrutilipi", type=int, default=60000)
    p.add_argument("--cv-repo", default="fsicoli/common_voice_22_0")
    p.add_argument("--eval-n", type=int, default=100)
    p.add_argument("--include-fleurs-train", action="store_true")
    p.add_argument("--source-balanced", action="store_true")
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--no-hf-upload", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--out-dir", type=Path, default=Path("/content/v3_out"))
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        summary = {
            "track": "asr_qwen3",
            "dry_run": True,
            "base_model": args.base_model,
            "hf_repo": args.hf_repo,
            "lora_r": 0 if args.full_finetune else args.lora_r,
            "step": 0,
            "best_fleurs_wer_pct": 100.0,
            "best_composite_wer_pct": 100.0,
            "history": [],
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        (out_dir / "eval_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        print(f"[qwen3-asr] Dry-run OK -> {out_dir / 'eval_metrics.json'}", flush=True)
        return 0

    _ensure_deps()
    import torch
    from huggingface_hub import HfApi, snapshot_download
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import get_cosine_schedule_with_warmup

    from scripts.v3.train_asr_v3 import (
        _apply_mild_mic_aug,
        _apply_speed_perturb,
        _apply_telephony_noise,
        _asr_weighted_wer,
        _hf_call_retry,
        _load_pcm16,
        _should_eval_ema,
        build_datasets,
    )

    try:
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = True
    except Exception:
        pass

    t_start = time.monotonic()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = bool(device == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8)
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device == "cuda" else torch.float32)
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if device == "cuda" else 0.0
    grad_accum = 16 if vram_gb < 22 else 8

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

    base_model, processor, wrapper = _load_qwen3_asr(args.base_model, dtype, hf_tok)
    if _patch_qwen3_forward(base_model):
        print("[qwen3-asr] Patched outer forward() -> thinker()", flush=True)
    resumed_step = 0
    history: list[dict[str, Any]] = []
    best_wer = 100.0
    best_comp_wer = 100.0
    weights_uploaded = False
    model = None

    if not args.fresh:
        try:
            rfiles = set(_hf_call_retry(api.list_repo_files, args.hf_repo, label=f"list {args.hf_repo}"))
            if f"{prefix}adapter_config.json" in rfiles and not args.full_finetune:
                resume_root = ckpt_dir / "resume"
                shutil.rmtree(resume_root, ignore_errors=True)
                allow_pat = [f"{prefix}*"] if subdir else [f for f in rfiles if "/" not in f and not f.endswith(".md")]
                snap = _hf_call_retry(snapshot_download, args.hf_repo, local_dir=str(resume_root), allow_patterns=allow_pat, token=hf_tok, label=f"snapshot {args.hf_repo}")
                snap_dir = (Path(snap) / subdir) if subdir else Path(snap)
                model = PeftModel.from_pretrained(base_model, str(snap_dir), is_trainable=True)
                if (snap_dir / "eval_metrics.json").is_file():
                    prev = json.loads((snap_dir / "eval_metrics.json").read_text(encoding="utf-8"))
                    history = list(prev.get("history") or [])
                    resumed_step = int(prev.get("step", 0))
                    if prev.get("best_fleurs_wer_pct") is not None:
                        best_wer = float(prev["best_fleurs_wer_pct"])
                    if prev.get("best_composite_wer_pct") is not None:
                        best_comp_wer = float(prev["best_composite_wer_pct"])
                weights_uploaded = True
        except Exception as e:
            print(f"[qwen3-asr] Resume skipped ({e})", flush=True)

    if model is None:
        if args.full_finetune:
            model = base_model
            for p_ in model.parameters():
                p_.requires_grad = True
        else:
            targets = discover_lora_targets(base_model)
            lcfg = LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_r * 2,
                target_modules=targets,
                lora_dropout=0.05,
                bias="none",
                task_type=TaskType.CAUSAL_LM,
            )
            model = get_peft_model(base_model, lcfg)
            print(f"[qwen3-asr] Applied LoRA r={args.lora_r} targets={targets}", flush=True)

    model.to(device)
    for p_ in model.parameters():
        if p_.requires_grad and p_.dtype != torch.float32:
            p_.data = p_.data.float()
    gc_info = _enable_qwen_grad_checkpointing(model)
    print(
        f"[qwen3-asr] Grad checkpointing setup: input_grads={gc_info['input_grads']} grad_ckpt={gc_info['grad_ckpt']}",
        flush=True,
    )

    def _upload_state(step: int, metrics_history: list[dict[str, Any]], best_fleurs: float, best_comp: float, *, upload_weights: bool = True) -> None:
        payload = {
            "track": "asr_qwen3",
            "base_model": args.base_model,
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
        if args.no_hf_upload:
            return
        if not upload_weights:
            _hf_call_retry(
                api.upload_file,
                path_or_fileobj=str(m_fp),
                path_in_repo=f"{prefix}eval_metrics.json",
                repo_id=args.hf_repo,
                commit_message=f"qwen3-asr step {step} metrics",
                label=f"upload_file {prefix}eval_metrics.json",
            )
            return
        save_dir = ckpt_dir / "latest"
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(save_dir)
        processor.save_pretrained(save_dir)
        (save_dir / "eval_metrics.json").write_text(m_json, encoding="utf-8")
        kw: dict[str, Any] = {"folder_path": str(save_dir), "repo_id": args.hf_repo, "commit_message": f"qwen3-asr step {step}"}
        if subdir:
            kw["path_in_repo"] = subdir
        _hf_call_retry(api.upload_folder, label=f"upload_folder {args.hf_repo}", **kw)
        print(f"[qwen3-asr] Pushed checkpoint + metrics to {args.hf_repo}/{subdir or 'root'} at step={step}", flush=True)

    if resumed_step == 0 and not history:
        ev0 = evaluate_qwen3(model, processor, wrapper, eval_sets, device=device, dtype=dtype)
        print(f"[qwen3-asr] STEP 0 BASELINE: {json.dumps(ev0, allow_nan=False)}", flush=True)
        history.append({"step": 0, "elapsed_s": round(time.monotonic() - t_start, 1), "metrics": ev0})
        best_wer = min(best_wer, ev0["fleurs_bn_test"]["wer_pct"])
        best_comp_wer = min(best_comp_wer, _asr_weighted_wer(ev0))
        _upload_state(0, history, best_wer, best_comp_wer, upload_weights=False)

    remaining_steps = max(1, args.max_steps - resumed_step)
    warmup_steps = min(80, max(10, remaining_steps // 10))
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=remaining_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and dtype == torch.float16))

    ema_decay = float(args.ema_decay)
    ema_shadow = {n: p.detach().float().cpu().clone() for n, p in model.named_parameters() if p.requires_grad} if (0.0 < ema_decay < 1.0) else None

    source_buckets: dict[str, list[int]] = {}
    for i_s, it_s in enumerate(train_items):
        source_buckets.setdefault(str(it_s.get("source") or "subakko"), []).append(i_s)
    src_w_map = {"subakko": 0.25, "shrutilipi": 0.22, "ben10": 0.18, "common_voice": 0.13, "telecom": 0.10, "banglish": 0.06, "indictts": 0.03, "fleurs_train": 0.03}
    active_srcs = [s for s, idxs in source_buckets.items() if idxs]
    active_weights = [src_w_map.get(s, 0.05) for s in active_srcs]

    model.train()
    step = resumed_step
    running_loss = 0.0
    loss_steps = 0
    optimizer.zero_grad(set_to_none=True)

    while step < args.max_steps and ((time.monotonic() - t_start) / 60.0) < args.max_minutes:
        step += 1
        rng = random.Random(20261217 + step)
        micro_ok = 0
        for micro_idx in range(grad_accum):
            if args.source_balanced and active_srcs:
                s_pick = rng.choices(active_srcs, weights=active_weights, k=1)[0]
                idx = source_buckets[s_pick][rng.randrange(len(source_buckets[s_pick]))]
            else:
                idx = rng.randrange(len(train_items))
            it = train_items[idx]
            w = _load_pcm16(Path(it["path"]))
            if args.speed_perturb_prob > 0 and rng.random() < args.speed_perturb_prob:
                w = _apply_speed_perturb(w, rng)
            r_aug = rng.random()
            if r_aug < args.noise_prob:
                w = _apply_telephony_noise(w, rng, snr_db=rng.uniform(3.0, 18.0))
            elif r_aug < min(1.0, args.noise_prob + 0.15):
                w = _apply_mild_mic_aug(w, rng)
            try:
                batch_inp, _ = _format_prompt_and_target(processor, w, target_text=it["text"])
                batch_dev = {k: (v.to(device=device, dtype=dtype) if hasattr(v, "dtype") and v.is_floating_point() else v.to(device=device)) for k, v in batch_inp.items() if hasattr(v, "to")}
                with torch.amp.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
                    out = model(**batch_dev)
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
                    if device == "cuda":
                        torch.cuda.empty_cache()
                    print(f"[qwen3-asr] CUDA OOM at step={step} micro={micro_idx}; skipping microbatch", flush=True)
                    continue
                raise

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
        if ema_shadow is not None:
            with torch.no_grad():
                for nm, p_ in model.named_parameters():
                    if nm in ema_shadow:
                        ema_shadow[nm].mul_(ema_decay).add_(p_.detach().float().cpu(), alpha=1.0 - ema_decay)

        if step % 25 == 0:
            avg_l = running_loss / float(max(1, loss_steps))
            running_loss = 0.0
            loss_steps = 0
            print(f"[qwen3-asr] step={step}/{args.max_steps} loss={avg_l:.4f} lr={sched.get_last_lr()[0]:.2e} elapsed={time.monotonic()-t_start:.0f}s", flush=True)

        is_final = step >= args.max_steps or ((time.monotonic() - t_start) / 60.0) >= args.max_minutes
        if step % args.eval_every == 0 or is_final:
            t_raw_eval0 = time.monotonic()
            ev = evaluate_qwen3(model, processor, wrapper, eval_sets, device=device, dtype=dtype)
            raw_eval_s = time.monotonic() - t_raw_eval0
            raw_backup = None
            used_ema = False
            if _should_eval_ema(
                ema_shadow is not None,
                step,
                is_final_eval=is_final,
                raw_eval_s=raw_eval_s,
                min_ema_step=300,
            ):
                raw_backup = {nm: p_.detach().cpu().clone() for nm, p_ in model.named_parameters() if nm in ema_shadow}
                with torch.no_grad():
                    for nm, p_ in model.named_parameters():
                        if nm in ema_shadow:
                            p_.data.copy_(ema_shadow[nm].to(device=p_.device, dtype=p_.dtype))
                ev_ema = evaluate_qwen3(model, processor, wrapper, eval_sets, device=device, dtype=dtype)
                if _asr_weighted_wer(ev_ema) < _asr_weighted_wer(ev):
                    ev = ev_ema
                    used_ema = True
                else:
                    with torch.no_grad():
                        for nm, p_ in model.named_parameters():
                            if nm in raw_backup:
                                p_.data.copy_(raw_backup[nm].to(device=p_.device, dtype=p_.dtype))
                    raw_backup = None
            elif ema_shadow is not None:
                reason = f"step={step} < 300 warmup" if step < 300 else f"raw_eval={raw_eval_s:.0f}s > 1500s final headroom"
                print(f"[qwen3-asr] Skipping EMA eval at step={step} ({reason})", flush=True)
            print(f"[qwen3-asr] EVAL step={step}{' (EMA)' if used_ema else ''}: {json.dumps(ev, allow_nan=False)}", flush=True)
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

    print("[qwen3-asr] DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
