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


def _hf_write_token() -> str | None:
    for fp in (os.environ.get("SHOBDO_HF_TOKEN_FILE", ""), str(Path.home() / ".cache" / "huggingface" / "token")):
        if fp and Path(fp).is_file():
            tok = Path(fp).read_text(encoding="utf-8").strip()
            if tok:
                return tok
    return os.environ.get("HF_TOKEN") or None


def _ensure_deps() -> None:
    subprocess.run(["bash", "-lc", "apt-get update -qq && apt-get install -y -qq fonts-noto-core fonts-beng"], check=False)
    pkgs = ["transformers>=4.57.0,<5", "qwen-vl-utils", "peft", "accelerate", "bitsandbytes", "pyarrow", "Pillow", "jiwer", "huggingface_hub"]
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


def _doc_composite_score(metrics: dict[str, Any]) -> float:
    """Compute composite Doc VLM validation score (higher is better, bounded in [0, 1])."""
    if not isinstance(metrics, dict):
        return 0.0
    rx = metrics.get("bd_prescription_test") or {}
    pt = metrics.get("porcha_table_test") or {}
    ht = metrics.get("bn_htrd_real_test") or {}
    cer_raw = ht.get("cer_pct", 100.0)
    cer_val = float(cer_raw) if cer_raw is not None else 100.0
    return (
        0.40 * float(rx.get("brand_f1", 0.0) or 0.0)
        + 0.25 * float(rx.get("dosage_f1", 0.0) or 0.0)
        + 0.25 * float(pt.get("cell_f1", 0.0) or 0.0)
        + 0.10 * max(0.0, 1.0 - cer_val / 100.0)
    )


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


def _load_bn_htrd_lines_from_zip(
    zip_path: Path,
    *,
    max_lines: int,
    held_texts: set[str],
    save_img_fn,
    pil_image_mod,
) -> list[dict[str, Any]]:
    """Extract cropped Bengali handwritten line image-text pairs from BN-HTRd_Split.zip."""
    import csv
    import zipfile

    out: list[dict[str, Any]] = []
    seen_members: set[str] = set()
    if max_lines <= 0 or not zip_path.is_file():
        return out
    bn_re = re.compile(r"[\u0980-\u09ff]")
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        img_by_stem: dict[str, list[str]] = {}
        img_by_name: dict[str, str] = {}
        txt_by_stem: dict[str, str] = {}
        csv_rows: dict[str, str] = {}

        for nm in names:
            low = nm.lower()
            p = Path(nm)
            if low.endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                img_by_stem.setdefault(p.stem, []).append(nm)
                img_by_name[p.name] = nm
                img_by_name[nm] = nm
            elif low.endswith(".txt"):
                txt_by_stem.setdefault(p.stem, nm)
            elif low.endswith((".csv", ".tsv")):
                try:
                    raw_s = zf.read(nm).decode("utf-8-sig", errors="replace")
                    delim = "\t" if low.endswith(".tsv") else ","
                    for row in csv.DictReader(io.StringIO(raw_s), delimiter=delim):
                        fn = str(row.get("filename") or row.get("file_name") or row.get("image") or row.get("path") or "").strip()
                        lbl = str(row.get("label") or row.get("text") or row.get("transcription") or row.get("gt") or "").strip()
                        if fn and lbl and bn_re.search(lbl):
                            csv_rows[Path(fn).name] = lbl
                            csv_rows[Path(fn).stem] = lbl
                except Exception:
                    continue

        def _try_add(img_member: str, raw_lbl: str) -> None:
            if len(out) >= max_lines or img_member in seen_members:
                return
            t = _norm_text(raw_lbl)
            if not t or len(t) < 3 or len(t) > 400 or bn_re.search(t) is None or t in held_texts:
                return
            try:
                im = pil_image_mod.open(io.BytesIO(zf.read(img_member))).convert("RGB")
                seen_members.add(img_member)
                out.append({
                    "task": "htrd_real",
                    "image_path": save_img_fn(im),
                    "prompt": "Transcribe the handwritten Bangla line in this image accurately in Unicode.",
                    "target": t,
                })
            except Exception:
                return

        if csv_rows:
            for key_name, raw_lbl in csv_rows.items():
                if len(out) >= max_lines:
                    break
                im_m = img_by_name.get(key_name) or (img_by_stem.get(key_name) or [None])[0]
                if im_m:
                    _try_add(im_m, raw_lbl)

        if len(out) < max_lines:
            for stem, txt_member in sorted(txt_by_stem.items()):
                if len(out) >= max_lines:
                    break
                im_cands = img_by_stem.get(stem) or []
                if not im_cands:
                    continue
                try:
                    raw_lbl = zf.read(txt_member).decode("utf-8-sig", errors="replace")
                except Exception:
                    continue
                if bn_re.search(raw_lbl) is None:
                    continue
                # Pick image sharing closest directory prefix if multiple exist
                t_parts = Path(txt_member).parts
                im_best = max(im_cands, key=lambda c: len(os.path.commonprefix([list(Path(c).parts), list(t_parts)])))
                _try_add(im_best, raw_lbl)
    return out


def build_datasets(
    cache_dir: Path,
    *,
    max_htrd_shards: int = 6,
    max_bong_shards: int = 2,
    max_chaos_shards: int = 4,
    max_printed: int = 600,
    max_htrd_lines: int = 0,
    n_rx: int = 450,
    n_porcha: int = 450,
    n_doc: int = 200,
    eval_n: int = 15,
) -> dict[str, Any]:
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

    build_args = {
        "max_htrd_shards": int(max_htrd_shards),
        "max_bong_shards": int(max_bong_shards),
        "max_chaos_shards": int(max_chaos_shards),
        "max_printed": int(max_printed),
        "max_htrd_lines": int(max_htrd_lines),
        "n_rx": int(n_rx),
        "n_porcha": int(n_porcha),
        "n_doc": int(n_doc),
        "eval_n": int(eval_n),
    }
    manifest_p = cache_dir / "manifest.json"
    if manifest_p.is_file():
        cached_manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        if cached_manifest.get("build_args") == build_args:
            return cached_manifest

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

    # 1. Real full-page handwritten BN-HTRd, Bongabdo & Chaos from Reza2kn/bangla-ocr-double-benchmark
    api = HfApi()
    try:
        rfiles = sorted(f for f in api.list_repo_files("Reza2kn/bangla-ocr-double-benchmark", repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet"))
        htrd_files = [f for f in rfiles if "bn_htrd-" in f][:max_htrd_shards]
        bong_files = [f for f in rfiles if "bongabdo-" in f][:max_bong_shards]
        chaos_files = [f for f in rfiles if "chaos-" in f][:max_chaos_shards]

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
                if len(eval_sets["bn_htrd_real_test"]) < eval_n and sid_s not in held_sids:
                    if sid_s:
                        held_sids.add(sid_s)
                    held_texts.add(_norm_text(txt))
                    eval_sets["bn_htrd_real_test"].append({
                        "task": "htrd_real",
                        "image_path": _save_img(im),
                        "prompt": "Transcribe the complete handwritten Bangla text in this document image accurately in Unicode.",
                        "target": txt,
                    })
                elif (not sid_s or sid_s not in held_sids) and _norm_text(txt) not in held_texts:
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

        def _load_reza_train_split(files: list[str], task_name: str) -> None:
            for rel in files:
                lp = Path(hf_hub_download("Reza2kn/bangla-ocr-double-benchmark", rel, repo_type="dataset", local_dir=str(raw_dir)))
                schema_names = set(pq.read_schema(lp).names)
                id_col = next((c for c in ("source_id", "writer_id", "id") if c in schema_names), None)
                cols = [c for c in ("image", "label", id_col) if c]
                tbl = pq.read_table(lp, columns=cols)
                imgs = tbl.column("image").to_pylist()
                lbls = tbl.column("label").to_pylist()
                sids = tbl.column(id_col).to_pylist() if id_col else [""] * len(lbls)
                for ic, lbl, sid in zip(imgs, lbls, sids):
                    raw_b = ic.get("bytes") if isinstance(ic, dict) else None
                    txt = unicodedata.normalize("NFC", str(lbl or "")).strip()
                    sid_s = str(sid or "").strip()
                    if not raw_b or len(txt) < 12 or len(txt) > 1200 or _norm_text(txt) in held_texts or (sid_s and sid_s in held_sids):
                        continue
                    im = Image.open(io.BytesIO(raw_b)).convert("RGB")
                    train_items.append({
                        "task": task_name,
                        "image_path": _save_img(im),
                        "prompt": "Transcribe the complete Bangla text in this document image accurately in Unicode.",
                        "target": txt,
                    })
                del tbl
                lp.unlink(missing_ok=True)
                pa.default_memory_pool().release_unused()
                gc.collect()

        _load_reza_train_split(bong_files, "bongabdo")
        _load_reza_train_split(chaos_files, "chaos_real")
        print(
            f"[doc-v3] Real HTRd eval={len(eval_sets['bn_htrd_real_test'])}, train_after_real={len(train_items)} "
            f"(htrd={len(htrd_files)}, bong={len(bong_files)}, chaos={len(chaos_files)} shards)",
            flush=True,
        )
    except Exception as e:
        print(f"[doc-v3] Reza2kn load warning: {e}", flush=True)

    # 1b. Optional cropped real handwritten lines from shaoncsecu/BN-HTRd_Splitted (14,383 lines)
    if max_htrd_lines > 0:
        zip_lp: Path | None = None
        try:
            zip_lp = Path(hf_hub_download("shaoncsecu/BN-HTRd_Splitted", "BN-HTRd_Split.zip", repo_type="dataset", local_dir=str(raw_dir)))
            added_lines = _load_bn_htrd_lines_from_zip(
                zip_lp,
                max_lines=max_htrd_lines,
                held_texts=held_texts,
                save_img_fn=_save_img,
                pil_image_mod=Image,
            )
            train_items.extend(added_lines)
            print(f"[doc-v3] BN-HTRd cropped lines added={len(added_lines)} (total={len(train_items)})", flush=True)
        except Exception as le:
            print(f"[doc-v3] BN-HTRd_Splitted warning: {le}", flush=True)
        finally:
            if zip_lp is not None:
                zip_lp.unlink(missing_ok=True)

    # 2. Clean printed line OCR from rifathridoy/bengali-ocr-synthetic
    if max_printed > 0:
        try:
            lp = Path(hf_hub_download("rifathridoy/bengali-ocr-synthetic", "data/train-00000-of-00001.parquet", repo_type="dataset", local_dir=str(raw_dir)))
            tbl = pq.read_table(lp, columns=["image", "text"])
            added_syn = 0
            for ic, txt in zip(tbl.column("image").to_pylist(), tbl.column("text").to_pylist()):
                if added_syn >= max_printed:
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
            pa.default_memory_pool().release_unused()
            gc.collect()
            print(f"[doc-v3] Printed synthetic OCR added={added_syn}", flush=True)
        except Exception as e:
            print(f"[doc-v3] Printed syn warning: {e}", flush=True)

    # 3. Realistic full-page Prescriptions, Porcha/Khatian HTML Tables & Bangla Docs
    fonts = discover_bangla_fonts()
    paras = _load_sangraha_paragraphs(cache_dir, limit=800) if n_doc > 0 else []
    tr_rng = random.Random(20261217)
    for _ in range(n_rx):
        s = render_prescription_page(tr_rng, fonts)
        train_items.append({"task": s["task"], "image_path": _save_img(s["image"]), "prompt": s["prompt"], "target": s["target"]})
    for _ in range(n_porcha):
        s = render_porcha_table_page(tr_rng, fonts)
        train_items.append({"task": s["task"], "image_path": _save_img(s["image"]), "prompt": s["prompt"], "target": s["target"]})
    for _ in range(n_doc):
        s = render_bangla_doc_page(tr_rng, fonts, paras)
        train_items.append({"task": s["task"], "image_path": _save_img(s["image"]), "prompt": s["prompt"], "target": s["target"]})

    eval_rx_rng = random.Random(99001)
    for _ in range(eval_n):
        s = render_prescription_page(eval_rx_rng, fonts)
        eval_sets["bd_prescription_test"].append({"task": s["task"], "image_path": _save_img(s["image"]), "prompt": s["prompt"], "target": s["target"], "meta": s["meta"]})

    eval_pt_rng = random.Random(99002)
    for _ in range(eval_n):
        s = render_porcha_table_page(eval_pt_rng, fonts)
        eval_sets["porcha_table_test"].append({"task": s["task"], "image_path": _save_img(s["image"]), "prompt": s["prompt"], "target": s["target"], "meta": s["meta"]})

    random.Random(20261217).shuffle(train_items)
    manifest = {"train": train_items, "eval": eval_sets, "build_args": build_args}
    manifest_p.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return manifest


def evaluate_doc(
    model,
    processor,
    eval_sets: dict[str, list[dict[str, Any]]],
    *,
    device: str,
    eval_n: int = 15,
    eval_max_tokens: int = 640,
) -> dict[str, Any]:
    import jiwer
    import torch
    from PIL import Image
    from shobdo_v3.pharma_bd import verify_and_ground_medicine

    model.eval()
    was_cache = getattr(model.config, "use_cache", False)
    was_gc = bool(getattr(model, "is_gradient_checkpointing", False))
    if was_gc:
        try:
            model.gradient_checkpointing_disable()
        except Exception:
            pass
    model.config.use_cache = True
    metrics: dict[str, Any] = {}
    sample_preds: list[dict[str, Any]] = []

    def _infer(img_path: str, prompt: str, max_new: int = 640) -> str:
        im = Image.open(img_path).convert("RGB")
        msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": prompt}]}]
        txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[txt], images=[im], return_tensors="pt", padding=True).to(device)
        tok_cap = max(64, int(max_new))
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=tok_cap, do_sample=False, use_cache=True)
        gen = out[0, inputs["input_ids"].shape[1] :]
        return processor.decode(gen, skip_special_tokens=True).strip()

    eval_tok = int(eval_max_tokens)
    try:
        # Track 1: Real BN-HTRd
        if eval_sets.get("bn_htrd_real_test"):
            refs, hyps = [], []
            for idx, it in enumerate(eval_sets["bn_htrd_real_test"][:eval_n]):
                pred = _infer(it["image_path"], it["prompt"], max_new=max(384, min(512, eval_tok)))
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
            print(f"[doc-v3] eval bn_htrd_real_test: {json.dumps(metrics['bn_htrd_real_test'], ensure_ascii=False)}", flush=True)

        # Track 2: Porcha HTML tables
        if eval_sets.get("porcha_table_test"):
            refs, hyps, f1s = [], [], []
            for idx, it in enumerate(eval_sets["porcha_table_test"][:eval_n]):
                pred = _infer(it["image_path"], it["prompt"], max_new=max(512, eval_tok))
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
            print(f"[doc-v3] eval porcha_table_test: {json.dumps(metrics['porcha_table_test'], ensure_ascii=False)}", flush=True)

        # Track 3: BD Prescription JSON + Brand F1 + Dosage Accuracy
        if eval_sets.get("bd_prescription_test"):
            valid_json, brand_f1s, dosage_accs = 0, [], []
            for idx, it in enumerate(eval_sets["bd_prescription_test"][:eval_n]):
                pred = _infer(it["image_path"], it["prompt"], max_new=max(640, eval_tok))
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
            n_rx = min(eval_n, len(eval_sets["bd_prescription_test"]))
            metrics["bd_prescription_test"] = {
                "json_valid_pct": round(100.0 * valid_json / max(n_rx, 1), 2),
                "brand_f1": round(sum(brand_f1s) / max(len(brand_f1s), 1), 4),
                "dosage_f1": round(sum(dosage_accs) / max(len(dosage_accs), 1), 4),
                "n": n_rx,
            }
            print(f"[doc-v3] eval bd_prescription_test: {json.dumps(metrics['bd_prescription_test'], ensure_ascii=False)}", flush=True)
    finally:
        model.config.use_cache = was_cache
        if was_gc:
            try:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except Exception:
                try:
                    model.gradient_checkpointing_enable()
                except Exception:
                    pass
        model.train()

    return {"metrics": metrics, "samples": sample_preds}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hf-repo", default="muhib-karim/shobdo-v3-doc")
    p.add_argument("--base-model", default="Qwen/Qwen3-VL-4B-Instruct")
    p.add_argument("--max-steps", type=int, default=300)
    p.add_argument("--max-minutes", type=float, default=75.0)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--max-htrd-shards", type=int, default=6)
    p.add_argument("--max-bong-shards", type=int, default=2)
    p.add_argument("--max-chaos-shards", type=int, default=4)
    p.add_argument("--max-printed", type=int, default=600)
    p.add_argument("--max-htrd-lines", type=int, default=0, help="Max cropped handwritten Bangla lines from shaoncsecu/BN-HTRd_Splitted.")
    p.add_argument("--n-rx", type=int, default=450)
    p.add_argument("--n-porcha", type=int, default=450)
    p.add_argument("--n-doc", type=int, default=200)
    p.add_argument("--eval-n", type=int, default=15)
    p.add_argument("--eval-max-tokens", type=int, default=640)
    p.add_argument("--lora-r", type=int, default=24)
    p.add_argument("--max-pixels", type=int, default=0)
    p.add_argument("--lr", type=float, default=0.0)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--hf-subdir", default="")
    p.add_argument("--no-hf-upload", action="store_true")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--skip-step0-eval", action="store_true", help="Skip slow Step-0 eval and seed baseline from baselines_v3.json if available (or continue immediately on resume).")
    p.add_argument("--task-balanced", action="store_true", help="Sample training steps balanced across handwriting, porcha, prescription, and other.")
    p.add_argument("--htrd-weight", type=float, default=0.55, help="Sampling weight for real handwriting tasks when --task-balanced is enabled.")
    p.add_argument("--warm-start-root", action="store_true", help="When --hf-subdir has no adapter yet, branch from HF repo root adapter.")
    return p.parse_args(argv)


def _enable_doc_grad_checkpointing(model: Any) -> dict[str, bool]:
    """Enable input-require-grads and non-reentrant gradient checkpointing across PEFT/VL wrappers."""
    candidates: list[Any] = []
    seen_ids: set[int] = set()
    bfs = [model]
    while bfs:
        cur = bfs.pop(0)
        if cur is None or id(cur) in seen_ids:
            continue
        seen_ids.add(id(cur))
        candidates.append(cur)
        for attr in ("base_model", "model", "language_model", "visual"):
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
            if mod_name.endswith("embed_tokens"):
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


def main() -> int:
    args = parse_args()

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
    use_bf16 = bool(device == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8)
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if device == "cuda" else 0.0
    if "8b" in str(args.base_model).lower() and vram_gb < 20.0:
        print(f"[doc-v3] Auto-fallback 8B -> 4B on {vram_gb:.1f}GB GPU", flush=True)
        args.base_model = "Qwen/Qwen3-VL-4B-Instruct"
    auto_pixels = (1024 * 1024) if vram_gb >= 38 else ((768 * 768) if (vram_gb >= 22 or args.eval_only) else (560 * 560))
    max_pixels = int(args.max_pixels) if int(args.max_pixels) > 0 else auto_pixels
    max_seq = 2304 if vram_gb >= 22 else (2048 if (int(args.max_pixels) > 0 and max_pixels >= 400000 and not args.eval_only) else 1920)
    grad_accum = 4 if vram_gb >= 38 else 8
    print(f"[doc-v3] device={device} vram={vram_gb:.1f}GB compute_dtype={compute_dtype} max_pixels={max_pixels} max_seq={max_seq} grad_accum={grad_accum}", flush=True)

    cache_dir = Path("/content/v3_doc_cache")
    out_dir = Path("/content/v3_out")
    ckpt_dir = out_dir / "checkpoint"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    manifest = build_datasets(
        cache_dir,
        max_htrd_shards=args.max_htrd_shards,
        max_bong_shards=args.max_bong_shards,
        max_chaos_shards=args.max_chaos_shards,
        max_printed=args.max_printed,
        max_htrd_lines=args.max_htrd_lines,
        n_rx=args.n_rx,
        n_porcha=args.n_porcha,
        n_doc=args.n_doc,
        eval_n=args.eval_n,
    )
    gc.collect()
    train_items = list(manifest["train"])
    eval_sets = manifest["eval"]
    print(f"[doc-v3] Dataset ready: train={len(train_items)}, eval={ {k: len(v) for k, v in eval_sets.items()} }", flush=True)

    processor = AutoProcessor.from_pretrained(args.base_model, min_pixels=256 * 256, max_pixels=max_pixels)
    if args.eval_only:
        base = VLMCls.from_pretrained(args.base_model, torch_dtype=compute_dtype, device_map="auto", attn_implementation="sdpa", low_cpu_mem_usage=True)
    else:
        bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=compute_dtype)
        base = VLMCls.from_pretrained(args.base_model, quantization_config=bnb_cfg, device_map="auto", attn_implementation="sdpa", low_cpu_mem_usage=True)
        try:
            base = prepare_model_for_kbit_training(
                base,
                use_gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False},
            )
        except TypeError:
            base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)

    hf_tok = _hf_write_token()
    api = HfApi(token=hf_tok)
    subdir = args.hf_subdir.strip("/")
    prefix = f"{subdir}/" if subdir else ""
    resumed_step = 0
    resumed_from_hf = False
    branched_from_root = False
    history: list[dict[str, Any]] = []
    best_score = 0.0
    has_trained_adapter = False
    model = None

    if not args.fresh:
        try:
            rfiles = set(api.list_repo_files(args.hf_repo))
            has_sub = f"{prefix}adapter_config.json" in rfiles
            has_root = bool(subdir) and args.warm_start_root and ("adapter_config.json" in rfiles)
            if has_sub or has_root:
                from huggingface_hub import snapshot_download
                dl_dir = ckpt_dir / ("resume" if has_sub else "resume_root")
                dl_kwargs: dict[str, Any] = {"local_dir": str(dl_dir), "token": hf_tok}
                if has_sub and subdir:
                    dl_kwargs["allow_patterns"] = [f"{subdir}/*"]
                elif has_root:
                    dl_kwargs["allow_patterns"] = [f for f in rfiles if "/" not in f and not f.endswith(".md")]
                snap = Path(snapshot_download(args.hf_repo, **dl_kwargs))
                load_dir = (snap / subdir) if (has_sub and subdir) else snap
                model = PeftModel.from_pretrained(base, str(load_dir), is_trainable=(not args.eval_only))
                if has_sub:
                    resumed_from_hf = True
                    has_trained_adapter = True
                    metrics_src = load_dir / "eval_metrics.json"
                    if f"{prefix}eval_metrics.json" in rfiles and metrics_src.is_file():
                        prev = json.loads(metrics_src.read_text(encoding="utf-8"))
                        history = list(prev.get("history") or [])
                        resumed_step = int(prev.get("step", 0))
                        best_score = max([_doc_composite_score(h.get("metrics") or {}) for h in history] + [0.0])
                    print(
                        f"[doc-v3] Resumed QLoRA adapter from {args.hf_repo}/{prefix or ''} at step={resumed_step} best_score={best_score:.4f} (history={len(history)})",
                        flush=True,
                    )
                else:
                    branched_from_root = True
                    print(
                        f"[doc-v3] Warm-started QLoRA challenger {prefix} from {args.hf_repo} root",
                        flush=True,
                    )
        except Exception as exc:
            print(f"[doc-v3] Resume skipped ({exc}); initializing fresh LoRA", flush=True)
            resumed_from_hf = False

    if model is None:
        lora_r = max(4, int(args.lora_r))
        lcfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_r * 2,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base, lcfg)
        print(f"[doc-v3] Initialized fresh QLoRA adapter r={lora_r} alpha={lora_r * 2}", flush=True)

    model.config.use_cache = bool(args.eval_only)
    if not args.eval_only:
        n_trainable = sum(p_.numel() for p_ in model.parameters() if p_.requires_grad)
        if n_trainable == 0:
            for nm_, p_ in model.named_parameters():
                if "lora_" in nm_:
                    p_.requires_grad_(True)
            n_trainable = sum(p_.numel() for p_ in model.parameters() if p_.requires_grad)
        gc_info = _enable_doc_grad_checkpointing(model)
        print(
            f"[doc-v3] Trainable LoRA params={n_trainable:,} | grad_ckpt={gc_info['grad_ckpt']} input_grads={gc_info['input_grads']}",
            flush=True,
        )

    def _upload_state(step: int, history_list: list[dict[str, Any]], samples: list[dict[str, Any]], *, upload_weights: bool = True) -> None:
        payload = {
            "track": "doc",
            "base_model": args.base_model,
            "hf_subdir": subdir,
            "branched_from_root": branched_from_root,
            "step": step,
            "best_score": round(best_score, 4),
            "latest": history_list[-1] if history_list else {},
            "history": history_list,
            "sample_predictions": samples,
        }
        metrics_json = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
        metrics_fp = out_dir / "eval_metrics.json"
        metrics_fp.write_text(metrics_json, encoding="utf-8")

        if upload_weights:
            save_dir = ckpt_dir / "best"
            save_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(save_dir)
            processor.save_pretrained(save_dir)
            (save_dir / "eval_metrics.json").write_text(metrics_json, encoding="utf-8")
            if args.no_hf_upload:
                print(f"[doc-v3] Saved local best checkpoint to {save_dir} at step={step} (--no-hf-upload)", flush=True)
                return
            upload_kwargs: dict[str, Any] = {
                "folder_path": str(save_dir),
                "repo_id": args.hf_repo,
                "commit_message": f"shobdo-v3-doc step {step} (score={best_score:.4f})",
            }
            if subdir:
                upload_kwargs["path_in_repo"] = subdir
            api.upload_folder(**upload_kwargs)
            print(f"[doc-v3] Pushed best checkpoint + metrics to {args.hf_repo}/{prefix or ''} at step={step}", flush=True)
            return

        if args.no_hf_upload:
            print(f"[doc-v3] Wrote local metrics {metrics_fp} at step={step} (--no-hf-upload)", flush=True)
            return
        api.upload_file(
            path_or_fileobj=str(metrics_fp),
            path_in_repo=f"{prefix}eval_metrics.json",
            repo_id=args.hf_repo,
            commit_message=f"shobdo-v3-doc step {step} metrics",
        )
        print(f"[doc-v3] Pushed metrics to {args.hf_repo}/{prefix}eval_metrics.json at step={step}", flush=True)

    if args.eval_only:
        ev = evaluate_doc(model, processor, eval_sets, device=device, eval_n=args.eval_n, eval_max_tokens=args.eval_max_tokens)
        cur_score = _doc_composite_score(ev["metrics"])
        best_score = max(best_score, cur_score)
        print(f"[doc-v3] EVAL_ONLY step={resumed_step} score={cur_score:.4f}: {json.dumps(ev['metrics'], ensure_ascii=False)}", flush=True)
        history.append({"step": resumed_step, "elapsed_s": round(time.monotonic() - t_start, 1), "metrics": ev["metrics"], "eval_only": True})
        _upload_state(resumed_step, history, ev["samples"], upload_weights=False)
        return 0

    if args.skip_step0_eval and resumed_step > 0:
        print(f"[doc-v3] Resumed at step={resumed_step}; skipping Step-0 eval and continuing from step {resumed_step + 1}", flush=True)
    elif args.skip_step0_eval and resumed_step == 0:
        seeded = False
        try:
            from huggingface_hub import hf_hub_download
            from shobdo_v3 import HF_REPOS

            bp = Path(hf_hub_download(HF_REPOS["asr"], "baselines_v3.json", force_download=True))
            bdata = json.loads(bp.read_text(encoding="utf-8"))
            doc_base = (bdata.get("doc") or {}).get(args.base_model) or {}
            if doc_base.get("status") == "ok" and isinstance(doc_base.get("metrics"), dict):
                history.append({"step": 0, "elapsed_s": 0.0, "metrics": doc_base["metrics"], "source": "baselines_v3.json"})
                best_score = max(best_score, _doc_composite_score(doc_base["metrics"]))
                _upload_state(0, history, doc_base.get("samples") or [], upload_weights=False)
                print(f"[doc-v3] Seeded Step-0 baseline from baselines_v3.json: {json.dumps(doc_base['metrics'], ensure_ascii=False)}", flush=True)
                seeded = True
        except Exception as exc:
            print(f"[doc-v3] Step-0 baseline seed skipped ({exc}); starting cleanly at step 1", flush=True)
        if not seeded:
            print("[doc-v3] Skipping Step-0 eval; starting training at step 1", flush=True)
    else:
        ev0 = evaluate_doc(model, processor, eval_sets, device=device, eval_n=args.eval_n, eval_max_tokens=args.eval_max_tokens)
        print(f"[doc-v3] STEP {resumed_step} BASELINE: {json.dumps(ev0['metrics'], ensure_ascii=False)}", flush=True)
        history.append({"step": resumed_step, "elapsed_s": round(time.monotonic() - t_start, 1), "metrics": ev0["metrics"]})
        best_score = max(best_score, _doc_composite_score(ev0["metrics"]))
        _upload_state(resumed_step, history, ev0["samples"], upload_weights=False)

    lr = float(args.lr) if float(args.lr) > 0.0 else (1.0e-4 if resumed_from_hf else 2.0e-4)
    remaining_steps = max(1, int(args.max_steps) - resumed_step)
    print(f"[doc-v3] Optimizer config: lr={lr:.2e} resumed_step={resumed_step} remaining_steps={remaining_steps}", flush=True)

    try:
        import bitsandbytes as bnb
        optimizer = bnb.optim.PagedAdamW8bit([p_ for p_ in model.parameters() if p_.requires_grad], lr=lr, weight_decay=0.01)
    except Exception:
        optimizer = torch.optim.AdamW([p_ for p_ in model.parameters() if p_.requires_grad], lr=lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=min(60, max(10, remaining_steps // 10)),
        num_training_steps=remaining_steps,
    )

    rng = random.Random(20261217 + resumed_step)
    task_groups: dict[str, list[int]] = {"handwriting": [], "porcha": [], "prescription": [], "other": []}
    for idx_t, item_t in enumerate(train_items):
        tname = str(item_t.get("task") or "")
        if tname in ("htrd_real", "bongabdo", "chaos_real"):
            task_groups["handwriting"].append(idx_t)
        elif tname == "porcha_table":
            task_groups["porcha"].append(idx_t)
        elif tname == "prescription":
            task_groups["prescription"].append(idx_t)
        else:
            task_groups["other"].append(idx_t)
    hw = max(0.10, min(0.85, float(args.htrd_weight)))
    rem_scale = (1.0 - hw) / 0.45
    group_weights_raw = {
        "handwriting": hw,
        "porcha": round(0.20 * rem_scale, 4),
        "prescription": round(0.20 * rem_scale, 4),
        "other": round(0.05 * rem_scale, 4),
    }
    active_groups = [g for g, idxs_g in task_groups.items() if idxs_g]
    active_weights = [group_weights_raw[g] for g in active_groups]

    def _pick_train_item() -> dict[str, Any]:
        if args.task_balanced and active_groups:
            chosen_g = rng.choices(active_groups, weights=active_weights, k=1)[0]
            bucket = task_groups[chosen_g]
            return train_items[bucket[rng.randrange(len(bucket))]]
        return train_items[rng.randrange(len(train_items))]

    model.train()
    step = resumed_step
    running_loss = 0.0
    optimizer.zero_grad(set_to_none=True)

    while step < args.max_steps and ((time.monotonic() - t_start) / 60.0) < args.max_minutes:
        step += 1
        micro_ok = 0
        for _ in range(grad_accum):
            it = _pick_train_item()
            im = Image.open(it["image_path"]).convert("RGB")
            target = str(it["target"])[:1600]
            prompt_msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": it["prompt"]}]}]
            full_msgs = prompt_msgs + [{"role": "assistant", "content": [{"type": "text", "text": target}]}]

            prompt_txt = processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
            full_txt = processor.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
            p_in = processor(text=[prompt_txt], images=[im], return_tensors="pt")
            f_in = processor(text=[full_txt], images=[im], return_tensors="pt")

            seq_len = int(f_in["input_ids"].shape[1])
            plen = int(p_in["input_ids"].shape[1])
            if plen >= (max_seq - 160) or plen >= seq_len:
                continue
            if seq_len > max_seq:
                for k_seq in ("input_ids", "attention_mask", "token_type_ids", "mm_token_type_ids"):
                    if k_seq in f_in and isinstance(f_in[k_seq], torch.Tensor) and f_in[k_seq].ndim == 2 and f_in[k_seq].shape[1] == seq_len:
                        f_in[k_seq] = f_in[k_seq][:, :max_seq]
            labels = f_in["input_ids"].clone()
            labels[:, :plen] = -100
            if (labels != -100).sum().item() == 0:
                continue

            try:
                f_in = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in f_in.items()}
                labels = labels.to(device)
                with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(device == "cuda")):
                    out = model(**f_in, labels=labels)
                    loss = out.loss / grad_accum
                if not torch.isfinite(loss):
                    print(f"[doc-v3] Non-finite loss at step={step}; skipping microbatch", flush=True)
                    continue
                loss.backward()
                micro_ok += 1
                running_loss += float(loss.item())
            except torch.cuda.OutOfMemoryError:
                print(f"[doc-v3] CUDA OOM at step={step} (seq={seq_len}); clearing cache & skipping step", flush=True)
                optimizer.zero_grad(set_to_none=True)
                micro_ok = 0
                if device == "cuda":
                    torch.cuda.empty_cache()
                gc.collect()
                break

        if micro_ok == 0:
            optimizer.zero_grad(set_to_none=True)
            continue

        trainable_doc = [p_ for p_ in model.parameters() if p_.requires_grad]
        total_norm = torch.nn.utils.clip_grad_norm_(trainable_doc, 1.0)
        if torch.isfinite(total_norm):
            optimizer.step()
            sched.step()
        else:
            print(f"[doc-v3] Non-finite grad_norm at step={step}; skipping step", flush=True)
        optimizer.zero_grad(set_to_none=True)

        if step % 20 == 0:
            print(f"[doc-v3] step={step}/{args.max_steps} loss={running_loss/20.0:.4f} lr={sched.get_last_lr()[0]:.2e} elapsed={time.monotonic()-t_start:.0f}s", flush=True)
            running_loss = 0.0

        if step % args.eval_every == 0 or step >= args.max_steps or ((time.monotonic() - t_start) / 60.0) >= args.max_minutes:
            ev = evaluate_doc(model, processor, eval_sets, device=device, eval_n=args.eval_n, eval_max_tokens=args.eval_max_tokens)
            cur_score = _doc_composite_score(ev["metrics"])
            print(f"[doc-v3] EVAL step={step} score={cur_score:.4f} (prev_best={best_score:.4f}): {json.dumps(ev['metrics'], ensure_ascii=False)}", flush=True)
            history.append({"step": step, "elapsed_s": round(time.monotonic() - t_start, 1), "metrics": ev["metrics"]})
            should_upload_weights = (cur_score > best_score) or (not has_trained_adapter)
            if cur_score > best_score:
                best_score = cur_score
            if should_upload_weights:
                has_trained_adapter = True
            _upload_state(step, history, ev["samples"], upload_weights=should_upload_weights)

    print("[doc-v3] DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
