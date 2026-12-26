#!/usr/bin/env python3
"""Shobdo-Qwen3-ASR-v3: Apache-2.0 Qwen3-ASR (0.6B/1.7B) native Bengali BPE fine-tuning."""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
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


def _ema_step_decay(base_decay: float, step: int, *, resumed_step: int = 0) -> float:
    """Ramp EMA decay on fresh zero-init LoRA runs so early shadow weights do not stay stuck near zero."""
    base = float(base_decay)
    if int(resumed_step) > 0 or int(step) <= 0:
        return base
    return min(base, (1.0 + float(step)) / (10.0 + float(step)))


def _ensure_deps(*, full_finetune: bool = False) -> None:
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
    if full_finetune:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"], check=False)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "qwen-asr"], check=False)


def _build_qwen_optimizer(
    trainable: list[Any],
    *,
    lr: float,
    device: str,
    full_finetune: bool,
    torch_mod: Any = None,
) -> Any:
    """Build 8-bit AdamW for CUDA full fine-tuning, falling back to fused/standard AdamW."""
    if torch_mod is None:
        import torch as torch_mod

    if full_finetune and str(device) == "cuda":
        try:
            import bitsandbytes as bnb

            return bnb.optim.AdamW8bit(trainable, lr=lr, weight_decay=0.01)
        except Exception:
            pass
    if str(device) == "cuda":
        try:
            return torch_mod.optim.AdamW(trainable, lr=lr, weight_decay=0.01, fused=True)
        except Exception:
            pass
    return torch_mod.optim.AdamW(trainable, lr=lr, weight_decay=0.01)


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


def _compute_qwen_batch_config(base_model: str, vram_gb: float, full_finetune: bool) -> dict[str, Any]:
    is_small = "0.6b" in str(base_model or "").lower()
    if vram_gb >= 70.0:
        return {"train_bs": 8, "grad_accum": 2, "eval_bs": 16, "use_grad_ckpt": False}
    if vram_gb >= 38.0:
        return {
            "train_bs": 4,
            "grad_accum": 4,
            "eval_bs": 8,
            "use_grad_ckpt": not (is_small and not full_finetune),
        }
    if vram_gb >= 22.0:
        if is_small and full_finetune:
            return {"train_bs": 2, "grad_accum": 8, "eval_bs": 6, "use_grad_ckpt": True}
        return {"train_bs": 2, "grad_accum": 8, "eval_bs": 4, "use_grad_ckpt": True}
    return {"train_bs": 1, "grad_accum": 16, "eval_bs": 2, "use_grad_ckpt": True}


def _format_prompt_batch(
    processor,
    wavs: list[Any],
    target_texts: list[str] | None = None,
) -> tuple[dict[str, Any], int]:
    """Batched Qwen3-ASR prompt (+ optional target label) encoding with safe padding_side restoration."""
    import torch

    tok = getattr(processor, "tokenizer", None)
    prev_side = getattr(tok, "padding_side", None) if tok is not None else None
    desired_side = "left" if target_texts is None else "right"
    if tok is not None and prev_side is not None:
        try:
            tok.padding_side = desired_side
        except Exception:
            pass
    try:
        prompts: list[str] = []
        for wav in wavs:
            msgs = [
                {"role": "system", "content": ""},
                {"role": "user", "content": [{"type": "audio", "audio": wav}, {"type": "text", "text": "Transcribe the Bengali speech accurately."}]},
            ]
            if hasattr(processor, "apply_chat_template"):
                prompts.append(processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False))
            else:
                prompts.append("<|audio_pad|>language Bengali<asr_text>")

        if target_texts is None:
            prompt_inputs = processor(text=prompts, audio=wavs, sampling_rate=16000, return_tensors="pt", padding=True)
            prompt_len = int(prompt_inputs["input_ids"].shape[1])
            return dict(prompt_inputs), prompt_len

        eos = getattr(tok, "eos_token", "") or ""
        pad_id = getattr(tok, "pad_token_id", None)
        suffixes = [f"{t}{eos}" for t in target_texts]
        full_strs = [f"{p}{s}" for p, s in zip(prompts, suffixes)]
        full_inputs = processor(text=full_strs, audio=wavs, sampling_rate=16000, return_tensors="pt", padding=True)
        ids_batch = full_inputs["input_ids"]
        labels_rows: list[list[int]] = []
        for row_idx, (p_str, suf) in enumerate(zip(prompts, suffixes)):
            row_ids = ids_batch[row_idx].tolist()
            # Trim trailing right-padding before suffix match
            eff_len = len(row_ids)
            if pad_id is not None:
                while eff_len > 0 and row_ids[eff_len - 1] == pad_id:
                    eff_len -= 1
            prompt_len_i: int | None = None
            if callable(tok):
                try:
                    tok_res = tok(suf, add_special_tokens=False)
                    t_ids = list(tok_res.get("input_ids") if isinstance(tok_res, dict) else getattr(tok_res, "input_ids", []))
                    if t_ids and eff_len >= len(t_ids) and row_ids[eff_len - len(t_ids) : eff_len] == t_ids:
                        prompt_len_i = eff_len - len(t_ids)
                except Exception:
                    prompt_len_i = None
            if prompt_len_i is None:
                p_inp = processor(text=[p_str], audio=[wavs[row_idx]], sampling_rate=16000, return_tensors="pt", padding=True)
                prompt_len_i = int(p_inp["input_ids"].shape[1])
            labels_rows.append(mask_prompt_labels(row_ids, prompt_len=prompt_len_i, pad_id=pad_id))
        out = dict(full_inputs)
        out["labels"] = torch.tensor(labels_rows, dtype=torch.long)
        return out, int(ids_batch.shape[1])
    finally:
        if tok is not None and prev_side is not None:
            try:
                tok.padding_side = prev_side
            except Exception:
                pass


def evaluate_qwen3(
    model,
    processor,
    wrapper,
    eval_sets: dict[str, list[dict[str, Any]]],
    *,
    device: str,
    dtype,
    batch_size: int = 1,
) -> dict[str, dict[str, Any]]:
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
    tok = getattr(processor, "tokenizer", processor)
    pad_tok_id = getattr(tok, "pad_token_id", None)
    if pad_tok_id is None:
        pad_tok_id = getattr(tok, "eos_token_id", None)

    use_wrapper = bool(wrapper is not None and hasattr(wrapper, "transcribe") and not hasattr(model, "peft_config"))
    wrapper_lang: str | None = None
    if use_wrapper:
        sup = getattr(wrapper, "supported_languages", None) or getattr(getattr(wrapper, "model", None), "supported_languages", None)
        if isinstance(sup, (list, tuple, set)) and "Bengali" in sup:
            wrapper_lang = "Bengali"

    def _decode_one_item(wav: Any, warn_box: list[int]) -> str:
        hyp_txt = ""
        try:
            pinp, plen = _format_prompt_and_target(processor, wav, target_text=None)
            pinp_dev = {k: (v.to(device=device, dtype=dtype) if hasattr(v, "dtype") and v.is_floating_point() else v.to(device=device)) for k, v in pinp.items() if hasattr(v, "to")}
            gen_kw: dict[str, Any] = {"max_new_tokens": 300, "do_sample": False}
            if pad_tok_id is not None:
                gen_kw["pad_token_id"] = pad_tok_id
            ac_ctx = autocast_fn("cuda", dtype=dtype, enabled=(device == "cuda")) if autocast_fn is not None else contextlib.nullcontext()
            with torch.inference_mode(), ac_ctx:
                gen = model.generate(**pinp_dev, **gen_kw)
            gen_ids = getattr(gen, "sequences", gen)
            gen_suffix = (
                gen_ids[:, plen:]
                if (hasattr(gen_ids, "shape") and len(gen_ids.shape) >= 2 and gen_ids.shape[1] > plen)
                else gen_ids
            )
            hyp_txt = tok.batch_decode(gen_suffix, skip_special_tokens=True)[0]
            if "<asr_text>" in hyp_txt:
                hyp_txt = hyp_txt.split("<asr_text>", 1)[-1]
        except Exception as e:
            if warn_box[0] < 3:
                warn_box[0] += 1
                print(f"[qwen3-asr] Eval item warning: {e}", flush=True)
        return hyp_txt

    try:
        for name, items in eval_sets.items():
            refs, hyps = [], []
            warn_box = [0]
            cur_bs = max(1, int(batch_size))
            idx = 0
            next_hb = 25
            while idx < len(items):
                if not use_wrapper and cur_bs > 1:
                    chunk = items[idx : idx + cur_bs]
                    wavs = [_load_pcm16(Path(it["path"])) for it in chunk]
                    try:
                        pinp, plen = _format_prompt_batch(processor, wavs, target_texts=None)
                        pinp_dev = {k: (v.to(device=device, dtype=dtype) if hasattr(v, "dtype") and v.is_floating_point() else v.to(device=device)) for k, v in pinp.items() if hasattr(v, "to")}
                        gen_kw = {"max_new_tokens": 300, "do_sample": False}
                        if pad_tok_id is not None:
                            gen_kw["pad_token_id"] = pad_tok_id
                        ac_ctx = autocast_fn("cuda", dtype=dtype, enabled=(device == "cuda")) if autocast_fn is not None else contextlib.nullcontext()
                        with torch.inference_mode(), ac_ctx:
                            gen = model.generate(**pinp_dev, **gen_kw)
                        gen_ids = getattr(gen, "sequences", gen)
                        gen_suffix = (
                            gen_ids[:, plen:]
                            if (hasattr(gen_ids, "shape") and len(gen_ids.shape) >= 2 and gen_ids.shape[1] > plen)
                            else gen_ids
                        )
                        decoded = tok.batch_decode(gen_suffix, skip_special_tokens=True)
                        for it, raw_h in zip(chunk, decoded):
                            ht = raw_h.split("<asr_text>", 1)[-1] if "<asr_text>" in raw_h else raw_h
                            refs.append(it["norm"])
                            hyps.append(normalize_eval_text(ht) or "<empty>")
                        idx += len(chunk)
                        if idx >= next_hb and idx < len(items):
                            print(f"[qwen3-asr]   eval {name}: {idx}/{len(items)} items...", flush=True)
                            while next_hb <= idx:
                                next_hb += 25
                        continue
                    except Exception as b_exc:
                        if device == "cuda" and "out of memory" in str(b_exc).lower():
                            torch.cuda.empty_cache()
                            cur_bs = max(1, cur_bs // 2)
                        if warn_box[0] < 3:
                            warn_box[0] += 1
                            print(f"[qwen3-asr] Batched eval fallback to single-item (bs={cur_bs}): {b_exc}", flush=True)
                        for it, wav in zip(chunk, wavs):
                            ht = _decode_one_item(wav, warn_box)
                            refs.append(it["norm"])
                            hyps.append(normalize_eval_text(ht) or "<empty>")
                        idx += len(chunk)
                        if idx >= next_hb and idx < len(items):
                            print(f"[qwen3-asr]   eval {name}: {idx}/{len(items)} items...", flush=True)
                            while next_hb <= idx:
                                next_hb += 25
                        continue

                it = items[idx]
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
                    hyp_txt = _decode_one_item(wav, warn_box)
                refs.append(it["norm"])
                hyps.append(normalize_eval_text(hyp_txt) or "<empty>")
                idx += 1
                if idx % 25 == 0 and idx < len(items):
                    print(f"[qwen3-asr]   eval {name}: {idx}/{len(items)} items...", flush=True)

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
    p.add_argument("--source-weights", default="", help="Optional comma-separated source sampling weights.")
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

    _ensure_deps(full_finetune=bool(args.full_finetune))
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
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.benchmark = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    t_start = time.monotonic()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = bool(device == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8)
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device == "cuda" else torch.float32)
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if device == "cuda" else 0.0
    qcfg = _compute_qwen_batch_config(args.base_model, vram_gb, args.full_finetune)
    train_bs = int(qcfg["train_bs"])
    grad_accum = int(qcfg["grad_accum"])
    eval_bs = int(qcfg["eval_bs"])
    use_grad_ckpt = bool(qcfg["use_grad_ckpt"])
    print(
        f"[qwen3-asr] device={device} vram={vram_gb:.1f}GB dtype={dtype} "
        f"bs={train_bs} grad_accum={grad_accum} eval_bs={eval_bs} grad_ckpt={use_grad_ckpt}",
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
            elif f"{prefix}config.json" in rfiles and args.full_finetune:
                resume_root = ckpt_dir / "resume"
                shutil.rmtree(resume_root, ignore_errors=True)
                allow_pat = [f"{prefix}*"] if subdir else [f for f in rfiles if "/" not in f and not f.endswith(".md")]
                snap = _hf_call_retry(snapshot_download, args.hf_repo, local_dir=str(resume_root), allow_patterns=allow_pat, token=hf_tok, label=f"snapshot {args.hf_repo}")
                snap_dir = (Path(snap) / subdir) if subdir else Path(snap)
                model, processor, wrapper = _load_qwen3_asr(str(snap_dir), dtype, hf_tok)
                if _patch_qwen3_forward(model):
                    print("[qwen3-asr] Patched resumed full-FT forward() -> thinker()", flush=True)
                for p_ in model.parameters():
                    p_.requires_grad = True
                if (snap_dir / "eval_metrics.json").is_file():
                    prev = json.loads((snap_dir / "eval_metrics.json").read_text(encoding="utf-8"))
                    history = list(prev.get("history") or [])
                    resumed_step = int(prev.get("step", 0))
                    if prev.get("best_fleurs_wer_pct") is not None:
                        best_wer = float(prev["best_fleurs_wer_pct"])
                    if prev.get("best_composite_wer_pct") is not None:
                        best_comp_wer = float(prev["best_composite_wer_pct"])
                weights_uploaded = True
                print(f"[qwen3-asr] Resumed full-FT checkpoint from {args.hf_repo}/{subdir or 'root'} at step={resumed_step}", flush=True)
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
    if use_grad_ckpt:
        gc_info = _enable_qwen_grad_checkpointing(model)
        print(
            f"[qwen3-asr] Grad checkpointing setup: input_grads={gc_info['input_grads']} grad_ckpt={gc_info['grad_ckpt']}",
            flush=True,
        )
    else:
        for node in _iter_qwen_submodules(model):
            if callable(getattr(node, "enable_input_require_grads", None)):
                try:
                    node.enable_input_require_grads()
                except Exception:
                    pass
        print("[qwen3-asr] Grad checkpointing disabled (high VRAM)", flush=True)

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
        shutil.rmtree(save_dir, ignore_errors=True)
        save_dir.mkdir(parents=True, exist_ok=True)
        # Qwen3-ASR ships generation_config temp=1e-6 with do_sample=False; newer transformers
        # rejects that combination on save_pretrained. Unset temperature for greedy saving.
        _qgc = getattr(model, "generation_config", None)
        if _qgc is not None:
            try:
                if not bool(getattr(_qgc, "do_sample", False)) and getattr(_qgc, "temperature", None) is not None:
                    _qgc.temperature = None
            except Exception:
                pass
        model.save_pretrained(save_dir)
        processor.save_pretrained(save_dir)
        (save_dir / "eval_metrics.json").write_text(m_json, encoding="utf-8")
        kw: dict[str, Any] = {"folder_path": str(save_dir), "repo_id": args.hf_repo, "commit_message": f"qwen3-asr step {step}"}
        if subdir:
            kw["path_in_repo"] = subdir
        _hf_call_retry(api.upload_folder, label=f"upload_folder {args.hf_repo}", **kw)
        print(f"[qwen3-asr] Pushed checkpoint + metrics to {args.hf_repo}/{subdir or 'root'} at step={step}", flush=True)

    if resumed_step == 0 and not history:
        ev0 = evaluate_qwen3(model, processor, wrapper, eval_sets, device=device, dtype=dtype, batch_size=eval_bs)
        print(f"[qwen3-asr] STEP 0 BASELINE: {json.dumps(ev0, allow_nan=False)}", flush=True)
        history.append({"step": 0, "elapsed_s": round(time.monotonic() - t_start, 1), "metrics": ev0})
        best_wer = min(best_wer, ev0["fleurs_bn_test"]["wer_pct"])
        best_comp_wer = min(best_comp_wer, _asr_weighted_wer(ev0))
        _upload_state(0, history, best_wer, best_comp_wer, upload_weights=False)

    remaining_steps = max(1, args.max_steps - resumed_step)
    warmup_steps = min(80, max(10, remaining_steps // 10))
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = _build_qwen_optimizer(
        trainable,
        lr=args.lr,
        device=device,
        full_finetune=bool(args.full_finetune),
        torch_mod=torch,
    )
    sched = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=remaining_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and dtype == torch.float16))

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

    def _prepare_qwen_step(step_seed: int, cur_bs: int) -> list[dict[str, Any]]:
        rng = random.Random(step_seed)
        micros: list[dict[str, Any]] = []
        for _ in range(grad_accum):
            wavs_m: list[Any] = []
            texts_m: list[str] = []
            for _b in range(cur_bs):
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
                wavs_m.append(w)
                texts_m.append(it["text"])
            micros.append({"wavs": wavs_m, "texts": texts_m})
        return micros

    model.train()
    step = resumed_step
    running_loss = 0.0
    loss_steps = 0
    optimizer.zero_grad(set_to_none=True)
    batched_train_ok = train_bs > 1

    with ThreadPoolExecutor(max_workers=2) as pool:
        pq_fut: deque[Any] = deque()
        next_step = step
        while len(pq_fut) < 2 and next_step < args.max_steps and ((time.monotonic() - t_start) / 60.0) < args.max_minutes:
            next_step += 1
            pq_fut.append(pool.submit(_prepare_qwen_step, 20261217 + next_step, train_bs))
        try:
            while step < args.max_steps and ((time.monotonic() - t_start) / 60.0) < args.max_minutes:
                step += 1
                cur_fut = pq_fut.popleft()
                if len(pq_fut) < 2 and next_step < args.max_steps:
                    next_step += 1
                    pq_fut.append(pool.submit(_prepare_qwen_step, 20261217 + next_step, train_bs))
                micros = cur_fut.result()
                micro_ok = 0
                for micro_idx, mb in enumerate(micros):
                    wavs_m = mb["wavs"]
                    texts_m = mb["texts"]
                    try:
                        if batched_train_ok and len(wavs_m) > 1:
                            try:
                                batch_inp, _ = _format_prompt_batch(processor, wavs_m, target_texts=texts_m)
                                batch_dev = {k: (v.to(device=device, dtype=dtype, non_blocking=(device == "cuda")) if hasattr(v, "dtype") and v.is_floating_point() else v.to(device=device, non_blocking=(device == "cuda"))) for k, v in batch_inp.items() if hasattr(v, "to")}
                                with torch.amp.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
                                    out = model(**batch_dev)
                                    loss = out.loss / grad_accum
                                if torch.isfinite(loss):
                                    if scaler.is_enabled():
                                        scaler.scale(loss).backward()
                                    else:
                                        loss.backward()
                                    micro_ok += 1
                                    running_loss += float(loss.item())
                                continue
                            except Exception as bt_exc:
                                if device == "cuda" and "out of memory" in str(bt_exc).lower():
                                    torch.cuda.empty_cache()
                                batched_train_ok = False
                                print(f"[qwen3-asr] Batched train fallback to single-item: {bt_exc}", flush=True)
                        sub_ok = 0
                        sub_scale = grad_accum * max(1, len(wavs_m))
                        for w, t_txt in zip(wavs_m, texts_m):
                            batch_inp, _ = _format_prompt_and_target(processor, w, target_text=t_txt)
                            batch_dev = {k: (v.to(device=device, dtype=dtype) if hasattr(v, "dtype") and v.is_floating_point() else v.to(device=device)) for k, v in batch_inp.items() if hasattr(v, "to")}
                            with torch.amp.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
                                out = model(**batch_dev)
                                loss = out.loss / sub_scale
                            if not torch.isfinite(loss):
                                continue
                            if scaler.is_enabled():
                                scaler.scale(loss).backward()
                            else:
                                loss.backward()
                            sub_ok += 1
                            running_loss += float(loss.item())
                        if sub_ok > 0:
                            micro_ok += 1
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
                    eff_ema_decay = _ema_step_decay(ema_decay, step, resumed_step=resumed_step)
                    with torch.no_grad():
                        for nm, p_ in model.named_parameters():
                            if nm in ema_shadow:
                                ema_shadow[nm].mul_(eff_ema_decay).add_(p_.detach().float().cpu(), alpha=1.0 - eff_ema_decay)

                if step % 25 == 0:
                    avg_l = running_loss / float(max(1, loss_steps))
                    running_loss = 0.0
                    loss_steps = 0
                    print(f"[qwen3-asr] step={step}/{args.max_steps} loss={avg_l:.4f} lr={sched.get_last_lr()[0]:.2e} elapsed={time.monotonic()-t_start:.0f}s", flush=True)

                is_final = step >= args.max_steps or ((time.monotonic() - t_start) / 60.0) >= args.max_minutes
                if step % args.eval_every == 0 or is_final:
                    t_raw_eval0 = time.monotonic()
                    ev = evaluate_qwen3(model, processor, wrapper, eval_sets, device=device, dtype=dtype, batch_size=eval_bs)
                    raw_eval_s = time.monotonic() - t_raw_eval0
                    over_budget = ((time.monotonic() - t_start) / 60.0) >= args.max_minutes
                    raw_backup = None
                    used_ema = False
                    if _should_eval_ema(
                        ema_shadow is not None,
                        step,
                        is_final_eval=is_final,
                        raw_eval_s=raw_eval_s,
                        min_ema_step=300,
                        over_budget=over_budget,
                    ):
                        raw_backup = {nm: p_.detach().cpu().clone() for nm, p_ in model.named_parameters() if nm in ema_shadow}
                        with torch.no_grad():
                            for nm, p_ in model.named_parameters():
                                if nm in ema_shadow:
                                    p_.data.copy_(ema_shadow[nm].to(device=p_.device, dtype=p_.dtype))
                        ev_ema = evaluate_qwen3(model, processor, wrapper, eval_sets, device=device, dtype=dtype, batch_size=eval_bs)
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
        finally:
            while pq_fut:
                pq_fut.popleft().cancel()

    print("[qwen3-asr] DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
