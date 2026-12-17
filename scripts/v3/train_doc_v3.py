#!/usr/bin/env python3
"""Shobdo-Doc-v3: Qwen3-VL-4B-Instruct 4-bit QLoRA for Bangla Handwriting, Porcha Tables & Prescriptions."""

from __future__ import annotations

import argparse
import gc
import io
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
import unicodedata
from typing import Any


def _ensure_deps() -> None:
    subprocess.run(["bash", "-lc", "apt-get update -qq && apt-get install -y -qq fonts-noto-core fonts-beng"], check=False)
    pkgs = ["transformers>=4.57.0", "qwen-vl-utils", "peft", "accelerate", "bitsandbytes", "pyarrow", "Pillow", "jiwer", "huggingface_hub"]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


def _norm_text(s: str) -> str:
    return " ".join(unicodedata.normalize("NFC", str(s or "")).split()).strip()


def _extract_html_cells(html_str: str) -> list[str]:
    cells = re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", str(html_str or ""), flags=re.I | re.S)
    return [_norm_text(re.sub(r"<[^>]+>", "", c)) for c in cells if _norm_text(c)]


def _multiset_f1(pred_list: list[str], gold_list: list[str]) -> float:
    from collections import Counter

    if not pred_list and not gold_list:
        return 1.0
    if not pred_list or not gold_list:
        return 0.0
    cp, cg = Counter(pred_list), Counter(gold_list)
    overlap = sum((cp & cg).values())
    if overlap == 0:
        return 0.0
    p = overlap / len(pred_list)
    r = overlap / len(gold_list)
    return 2.0 * p * r / (p + r)


def _load_sangraha_paragraphs(cache_dir: Path, limit: int = 800) -> list[str]:
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    paras: list[str] = []
    try:
        api = HfApi()
        shards = sorted(
            it.path for it in api.list_repo_tree("ai4bharat/sangraha", path_in_repo="verified/ben", repo_type="dataset")
            if getattr(it, "path", "").endswith(".parquet")
        )
        if shards:
            lp = Path(hf_hub_download("ai4bharat/sangraha", shards[0], repo_type="dataset", local_dir=str(cache_dir / "_raw")))
            tbl = pq.read_table(lp, columns=["text"])
            for txt in tbl.column("text").to_pylist():
                for seg in str(txt or "").split("\n"):
                    s = _norm_text(seg)
                    if 60 <= len(s) <= 260 and any("\u0980" <= ch <= "\u09ff" for ch in s):
                        paras.append(s)
                        if len(paras) >= limit:
                            break
                if len(paras) >= limit:
                    break
            del tbl
            lp.unlink(missing_ok=True)
    except Exception as e:
        print(f"[doc-v3] Sangraha fallback ({e})", flush=True)
    return paras


def build_datasets(cache_dir: Path) -> dict[str, Any]:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    from PIL import Image
    from shobdo_v3.doc_synth import (
        discover_bangla_fonts,
        render_bangla_doc_page,
        render_porcha_table_page,
        render_prescription_page,
    )

    manifest_p = cache_dir / "manifest.json"
    if manifest_p.is_file():
        return json.loads(manifest_p.read_text(encoding="utf-8"))

    img_dir = cache_dir / "imgs"
    raw_dir = cache_dir / "_raw"
    img_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    uid = 0

    def _save_img(im: Image.Image) -> str:
        nonlocal uid
        p = img_dir / f"doc_{uid:07d}.jpg"
        uid += 1
        im.convert("RGB").save(p, format="JPEG", quality=88)
        return str(p)

    train_items: list[dict[str, Any]] = []
    eval_sets: dict[str, list[dict[str, Any]]] = {
        "bn_htrd_real_test": [],
        "porcha_table_test": [],
        "bd_prescription_test": [],
    }
    held_sids: set[str] = set()
    held_texts: set[str] = set()

    # 1. Real full-page handwritten BN-HTRd & Bongabdo from Reza2kn/bangla-ocr-double-benchmark
    api = HfApi()
    try:
        rfiles = sorted(f for f in api.list_repo_files("Reza2kn/bangla-ocr-double-benchmark", repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet"))
        htrd_files = [f for f in rfiles if "bn_htrd-" in f][:12]
        bong_files = [f for f in rfiles if "bongabdo-" in f][:4]

        for rel in htrd_files:
            lp = Path(hf_hub_download("Reza2kn/bangla-ocr-double-benchmark", rel, repo_type="dataset", local_dir=str(raw_dir)))
            tbl = pq.read_table(lp, columns=["image", "label", "source_id"])
            for ic, lbl, sid in zip(tbl.column("image").to_pylist(), tbl.column("label").to_pylist(), tbl.column("source_id").to_pylist()):
                raw_b = ic.get("bytes") if isinstance(ic, dict) else None
                txt = unicodedata.normalize("NFC", str(lbl or "")).strip()
                sid_s = str(sid or "").strip()
                if not raw_b or len(txt) < 12 or len(txt) > 1200:
                    continue
                im = Image.open(io.BytesIO(raw_b)).convert("RGB")
                if len(eval_sets["bn_htrd_real_test"]) < 60 and sid_s not in held_sids:
                    held_sids.add(sid_s)
                    held_texts.add(_norm_text(txt))
                    eval_sets["bn_htrd_real_test"].append({
                        "task": "htrd_real",
                        "image_path": _save_img(im),
                        "prompt": "Transcribe the complete handwritten Bangla text in this document image accurately in Unicode.",
                        "target": txt,
                    })
                elif sid_s not in held_sids and _norm_text(txt) not in held_texts:
                    train_items.append({
                        "task": "htrd_real",
                        "image_path": _save_img(im),
                        "prompt": "Transcribe the complete handwritten Bangla text in this document image accurately in Unicode.",
                        "target": txt,
                    })
            del tbl
            lp.unlink(missing_ok=True)
            pa.default_memory_pool().release_unused()
            gc.collect()

        for rel in bong_files:
            lp = Path(hf_hub_download("Reza2kn/bangla-ocr-double-benchmark", rel, repo_type="dataset", local_dir=str(raw_dir)))
            tbl = pq.read_table(lp, columns=["image", "label", "source_id"])
            for ic, lbl, sid in zip(tbl.column("image").to_pylist(), tbl.column("label").to_pylist(), tbl.column("source_id").to_pylist()):
                raw_b = ic.get("bytes") if isinstance(ic, dict) else None
                txt = unicodedata.normalize("NFC", str(lbl or "")).strip()
                if not raw_b or len(txt) < 12 or len(txt) > 1200 or _norm_text(txt) in held_texts or str(sid or "") in held_sids:
                    continue
                im = Image.open(io.BytesIO(raw_b)).convert("RGB")
                train_items.append({
                    "task": "bongabdo",
                    "image_path": _save_img(im),
                    "prompt": "Transcribe the complete Bangla text in this document image accurately in Unicode.",
                    "target": txt,
                })
            del tbl
            lp.unlink(missing_ok=True)
        print(f"[doc-v3] Real HTRd eval={len(eval_sets['bn_htrd_real_test'])}, train_after_real={len(train_items)}", flush=True)
    except Exception as e:
        print(f"[doc-v3] Reza2kn load warning: {e}", flush=True)

    # 2. Clean printed line OCR from rifathridoy/bengali-ocr-synthetic
    try:
        lp = Path(hf_hub_download("rifathridoy/bengali-ocr-synthetic", "data/train-00000-of-00001.parquet", repo_type="dataset", local_dir=str(raw_dir)))
        tbl = pq.read_table(lp, columns=["image", "text"])
        added_syn = 0
        for ic, txt in zip(tbl.column("image").to_pylist(), tbl.column("text").to_pylist()):
            if added_syn >= 1600:
                break
            raw_b = ic.get("bytes") if isinstance(ic, dict) else None
            t = _norm_text(str(txt or ""))
            if not raw_b or len(t) < 3 or t in held_texts:
                continue
            im = Image.open(io.BytesIO(raw_b)).convert("RGB")
            train_items.append({
                "task": "printed_line",
                "image_path": _save_img(im),
                "prompt": "Transcribe the Bangla text in this image exactly in Unicode.",
                "target": t,
            })
            added_syn += 1
        del tbl
        lp.unlink(missing_ok=True)
        print(f"[doc-v3] Printed synthetic OCR added={added_syn}", flush=True)
    except Exception as e:
        print(f"[doc-v3] Printed syn warning: {e}", flush=True)

    # 3. Realistic full-page Prescriptions, Porcha/Khatian HTML Tables & Bangla Docs
    fonts = discover_bangla_fonts()
    paras = _load_sangraha_paragraphs(cache_dir, limit=800)
    tr_rng = random.Random(20261217)
    for _ in range(1100):
        s = render_prescription_page(tr_rng, fonts)
        train_items.append({"task": s["task"], "image_path": _save_img(s["image"]), "prompt": s["prompt"], "target": s["target"]})
    for _ in range(1100):
        s = render_porcha_table_page(tr_rng, fonts)
        train_items.append({"task": s["task"], "image_path": _save_img(s["image"]), "prompt": s["prompt"], "target": s["target"]})
    for _ in range(600):
        s = render_bangla_doc_page(tr_rng, fonts, paras)
        train_items.append({"task": s["task"], "image_path": _save_img(s["image"]), "prompt": s["prompt"], "target": s["target"]})

    eval_rx_rng = random.Random(99001)
    for _ in range(35):
        s = render_prescription_page(eval_rx_rng, fonts)
        eval_sets["bd_prescription_test"].append({"task": s["task"], "image_path": _save_img(s["image"]), "prompt": s["prompt"], "target": s["target"], "meta": s["meta"]})

    eval_pt_rng = random.Random(99002)
    for _ in range(35):
        s = render_porcha_table_page(eval_pt_rng, fonts)
        eval_sets["porcha_table_test"].append({"task": s["task"], "image_path": _save_img(s["image"]), "prompt": s["prompt"], "target": s["target"], "meta": s["meta"]})

    random.Random(20261217).shuffle(train_items)
    manifest = {"train": train_items, "eval": eval_sets}
    manifest_p.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return manifest


def evaluate_doc(model, processor, eval_sets: dict[str, list[dict[str, Any]]], *, device: str) -> dict[str, Any]:
    import jiwer
    import torch
    from PIL import Image
    from shobdo_v3.pharma_bd import verify_and_ground_medicine

    model.eval()
    was_cache = getattr(model.config, "use_cache", False)
    model.config.use_cache = True
    metrics: dict[str, Any] = {}
    sample_preds: list[dict[str, Any]] = []

    def _infer(img_path: str, prompt: str, max_new: int = 512) -> str:
        im = Image.open(img_path).convert("RGB")
        msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": prompt}]}]
        txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[txt], images=[im], return_tensors="pt", padding=True).to(device)
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
        gen = out[0, inputs["input_ids"].shape[1] :]
        return processor.decode(gen, skip_special_tokens=True).strip()

    # Track 1: Real BN-HTRd
    if eval_sets["bn_htrd_real_test"]:
        refs, hyps = [], []
        for idx, it in enumerate(eval_sets["bn_htrd_real_test"][:40]):
            pred = _infer(it["image_path"], it["prompt"], max_new=384)
            r = _norm_text(it["target"])
            h = _norm_text(pred) or "<empty>"
            refs.append(r)
            hyps.append(h)
            if idx < 2:
                sample_preds.append({"track": "bn_htrd_real_test", "gold": r[:240], "pred": h[:240]})
        metrics["bn_htrd_real_test"] = {
            "cer_pct": round(float(jiwer.cer(refs, hyps)) * 100.0, 2),
            "wer_pct": round(float(jiwer.wer(refs, hyps)) * 100.0, 2),
            "n": len(refs),
        }

    # Track 2: Porcha HTML tables
    if eval_sets["porcha_table_test"]:
        refs, hyps, f1s = [], [], []
        for idx, it in enumerate(eval_sets["porcha_table_test"][:25]):
            pred = _infer(it["image_path"], it["prompt"], max_new=512)
            r = _norm_text(it["target"])
            h = _norm_text(pred) or "<empty>"
            refs.append(r)
            hyps.append(h)
            f1s.append(_multiset_f1(_extract_html_cells(pred), _extract_html_cells(it["target"])))
            if idx < 2:
                sample_preds.append({"track": "porcha_table_test", "gold": r[:260], "pred": h[:260]})
        metrics["porcha_table_test"] = {
            "cer_pct": round(float(jiwer.cer(refs, hyps)) * 100.0, 2),
            "cell_f1": round(sum(f1s) / max(len(f1s), 1), 4),
            "n": len(refs),
        }

    # Track 3: BD Prescription JSON + Brand F1 + Dosage Accuracy
    if eval_sets["bd_prescription_test"]:
        valid_json, brand_f1s, dosage_accs = 0, [], []
        for idx, it in enumerate(eval_sets["bd_prescription_test"][:25]):
            pred = _infer(it["image_path"], it["prompt"], max_new=640)
            gold_meds = it["meta"]["medicines"]
            gold_brands = [m["brand"].lower() for m in gold_meds]
            gold_dosages = [m["dosage"].strip() for m in gold_meds]

            pred_brands: list[str] = []
            pred_dosages: list[str] = []
            parsed = None
            m_json = re.search(r"\{.*\}", pred, flags=re.S)
            if m_json:
                try:
                    parsed = json.loads(m_json.group(0))
                except Exception:
                    parsed = None
            if isinstance(parsed, dict) and isinstance(parsed.get("medicines"), list):
                valid_json += 1
                for pm in parsed["medicines"]:
                    if isinstance(pm, dict):
                        raw_b = str(pm.get("brand") or pm.get("name") or "").strip()
                        gr = verify_and_ground_medicine(raw_b)
                        pred_brands.append((gr["entry"]["brand"] if gr["matched"] else raw_b).lower())
                        pred_dosages.append(str(pm.get("dosage") or "").strip())
            brand_f1s.append(_multiset_f1(pred_brands, gold_brands))
            dosage_accs.append(_multiset_f1(pred_dosages, gold_dosages))
            if idx < 2:
                sample_preds.append({"track": "bd_prescription_test", "gold": it["target"][:260], "pred": pred[:260]})
        n_rx = min(25, len(eval_sets["bd_prescription_test"]))
        metrics["bd_prescription_test"] = {
            "json_valid_pct": round(100.0 * valid_json / max(n_rx, 1), 2),
            "brand_f1": round(sum(brand_f1s) / max(len(brand_f1s), 1), 4),
            "dosage_f1": round(sum(dosage_accs) / max(len(dosage_accs), 1), 4),
            "n": n_rx,
        }

    model.config.use_cache = was_cache
    model.train()
    return {"metrics": metrics, "samples": sample_preds}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hf-repo", default="muhib-karim/shobdo-v3-doc")
    p.add_argument("--base-model", default="Qwen/Qwen3-VL-4B-Instruct")
    p.add_argument("--max-steps", type=int, default=1200)
    p.add_argument("--max-minutes", type=float, default=300.0)
    p.add_argument("--eval-every", type=int, default=200)
    args = p.parse_args()

    _ensure_deps()
    import torch
    from huggingface_hub import HfApi
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from PIL import Image
    from transformers import AutoProcessor, BitsAndBytesConfig, get_cosine_schedule_with_warmup

    try:
        from transformers import Qwen3VLForConditionalGeneration as VLMCls
    except Exception:
        from transformers import AutoModelForImageTextToText as VLMCls

    t_start = time.monotonic()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = bool(device == "cuda" and torch.cuda.is_bf16_supported())
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if device == "cuda" else 0.0
    max_pixels = (1024 * 1024) if vram_gb >= 38 else ((768 * 768) if vram_gb >= 22 else (448 * 448))
    grad_accum = 4 if vram_gb >= 38 else 8
    print(f"[doc-v3] device={device} vram={vram_gb:.1f}GB compute_dtype={compute_dtype} max_pixels={max_pixels} grad_accum={grad_accum}", flush=True)

    cache_dir = Path("/content/v3_doc_cache")
    out_dir = Path("/content/v3_out")
    ckpt_dir = out_dir / "checkpoint"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    manifest = build_datasets(cache_dir)
    train_items = list(manifest["train"])
    eval_sets = manifest["eval"]
    print(f"[doc-v3] Dataset ready: train={len(train_items)}, eval={ {k: len(v) for k, v in eval_sets.items()} }", flush=True)

    processor = AutoProcessor.from_pretrained(args.base_model, min_pixels=256 * 256, max_pixels=max_pixels)
    bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=compute_dtype)
    base = VLMCls.from_pretrained(args.base_model, quantization_config=bnb_cfg, device_map="auto", attn_implementation="sdpa")
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)

    api = HfApi()
    resumed_step = 0
    try:
        rfiles = set(api.list_repo_files(args.hf_repo))
        if "adapter_config.json" in rfiles:
            from huggingface_hub import snapshot_download
            snap = snapshot_download(args.hf_repo, local_dir=str(ckpt_dir / "resume"))
            model = PeftModel.from_pretrained(base, snap, is_trainable=True)
            if (Path(snap) / "eval_metrics.json").is_file():
                resumed_step = int(json.loads((Path(snap) / "eval_metrics.json").read_text()).get("step", 0))
            print(f"[doc-v3] Resumed QLoRA adapter at step={resumed_step}", flush=True)
        else:
            raise FileNotFoundError("no adapter")
    except Exception:
        lcfg = LoraConfig(r=24, lora_alpha=48, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], lora_dropout=0.05, bias="none", task_type="CAUSAL_LM")
        model = get_peft_model(base, lcfg)

    model.config.use_cache = False

    def _upload_state(step: int, history: list[dict[str, Any]], samples: list[dict[str, Any]]) -> None:
        payload = {
            "track": "doc",
            "base_model": args.base_model,
            "step": step,
            "latest": history[-1] if history else {},
            "history": history,
            "sample_predictions": samples,
        }
        (out_dir / "eval_metrics.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        save_dir = ckpt_dir / "latest"
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(save_dir)
        processor.save_pretrained(save_dir)
        (save_dir / "eval_metrics.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        api.upload_folder(folder_path=str(save_dir), repo_id=args.hf_repo, commit_message=f"shobdo-v3-doc step {step}")
        print(f"[doc-v3] Pushed checkpoint + metrics to {args.hf_repo} at step={step}", flush=True)

    history: list[dict[str, Any]] = []
    ev0 = evaluate_doc(model, processor, eval_sets, device=device)
    print(f"[doc-v3] STEP 0 BASELINE: {json.dumps(ev0['metrics'], ensure_ascii=False)}", flush=True)
    history.append({"step": resumed_step, "elapsed_s": round(time.monotonic() - t_start, 1), "metrics": ev0["metrics"]})
    _upload_state(resumed_step, history, ev0["samples"])

    try:
        import bitsandbytes as bnb
        optimizer = bnb.optim.PagedAdamW8bit([p_ for p_ in model.parameters() if p_.requires_grad], lr=2e-4, weight_decay=0.01)
    except Exception:
        optimizer = torch.optim.AdamW([p_ for p_ in model.parameters() if p_.requires_grad], lr=2e-4, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=min(80, args.max_steps // 10), num_training_steps=args.max_steps)

    rng = random.Random(20261217 + resumed_step)
    model.train()
    step = resumed_step
    running_loss = 0.0
    optimizer.zero_grad(set_to_none=True)

    while step < args.max_steps and ((time.monotonic() - t_start) / 60.0) < args.max_minutes:
        step += 1
        for _ in range(grad_accum):
            it = train_items[rng.randrange(len(train_items))]
            im = Image.open(it["image_path"]).convert("RGB")
            target = str(it["target"])[:1400]
            prompt_msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": it["prompt"]}]}]
            full_msgs = prompt_msgs + [{"role": "assistant", "content": [{"type": "text", "text": target}]}]

            prompt_txt = processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
            full_txt = processor.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
            p_in = processor(text=[prompt_txt], images=[im], return_tensors="pt")
            f_in = processor(text=[full_txt], images=[im], return_tensors="pt")

            seq_len = int(f_in["input_ids"].shape[1])
            plen = min(int(p_in["input_ids"].shape[1]), seq_len - 1)
            if seq_len > 1536:
                f_in["input_ids"] = f_in["input_ids"][:, :1536]
                f_in["attention_mask"] = f_in["attention_mask"][:, :1536]
            labels = f_in["input_ids"].clone()
            labels[:, :plen] = -100
            if (labels != -100).sum().item() == 0:
                continue

            f_in = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in f_in.items()}
            labels = labels.to(device)
            with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(device == "cuda")):
                out = model(**f_in, labels=labels)
                loss = out.loss / grad_accum
            loss.backward()
            running_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_([p_ for p_ in model.parameters() if p_.requires_grad], 1.0)
        optimizer.step()
        sched.step()
        optimizer.zero_grad(set_to_none=True)

        if step % 20 == 0:
            print(f"[doc-v3] step={step}/{args.max_steps} loss={running_loss/20.0:.4f} lr={sched.get_last_lr()[0]:.2e} elapsed={time.monotonic()-t_start:.0f}s", flush=True)
            running_loss = 0.0

        if step % args.eval_every == 0 or step >= args.max_steps or ((time.monotonic() - t_start) / 60.0) >= args.max_minutes:
            ev = evaluate_doc(model, processor, eval_sets, device=device)
            print(f"[doc-v3] EVAL step={step}: {json.dumps(ev['metrics'], ensure_ascii=False)}", flush=True)
            history.append({"step": step, "elapsed_s": round(time.monotonic() - t_start, 1), "metrics": ev["metrics"]})
            _upload_state(step, history, ev["samples"])

    print("[doc-v3] DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
