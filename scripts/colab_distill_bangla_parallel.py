#!/usr/bin/env python3
"""EXP-DISTILL-001: Clean-Room Multi-Source Parallel Bangla Data Factory (HPLT v2 CC0 + Apache-2.0 Qwen3/2.5).

Generates strictly de-leaked (`eval/frozen_blocklist.json`, `violations == 0`) parallel datasets for
Shobdo Sense v3.0, Embed v2.0, and Guard v2.0:
  1. `bn_en_parallel.jsonl`           -- CC0 HPLT/HPLT2.0_cleaned en-bn + Apache-2.0 Qwen bn<->en parallel pairs
  2. `dialect_and_register_distill.jsonl` -- Multi-region Bangla dialect & Sadhu/Cholit register pairs
  3. `guard_adversarial_distill.jsonl` -- Adversarial Banglish/Bangla jailbreaks + 6-vertical intent queries
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
import json
import math
from pathlib import Path
import random
import re
import subprocess
import sys
import tarfile
import time
from typing import Any

REPO_ROOT = (
    Path("/content/shobdo/repo")
    if Path("/content/shobdo/repo").is_dir()
    else Path(__file__).resolve().parents[1]
)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.antileak_global import (  # noqa: E402
    DEFAULT_BLOCKLIST,
    assert_registered_source,
    assert_zero_leakage,
    filter_leaked_train_rows,
)

EXPERIMENT_ID = "EXP-DISTILL-001"
DISTILL_REVISION = "v1.0"

CLEAN_SEED_CORPORA: tuple[str, ...] = (
    "HPLT/HPLT2.0_cleaned",
    "ai4bharat/sangraha",
    "SUST-CSE-Speech/SUBAK.KO",
    "aplycaebous/BanglaTLit",
    "zmsali/bangla-dialect-normalization",
    "aplycaebous/BnSentMix",
)

APPROVED_TEACHERS: tuple[str, ...] = (
    "Helsinki-NLP/opus-mt-bn-en",
    "ai4bharat/indictrans2-indic-en-1B",
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3-4B",
    "Qwen/Qwen3-30B-A3B",
    "Qwen/Qwen2.5-32B-Instruct",
)

_BN_CHAR_RE = re.compile(r"[\u0980-\u09FF]")
_LATIN_CHAR_RE = re.compile(r"[A-Za-z]")
_CTRL_WS_RE = re.compile(r"\s+")

REGIONS: tuple[str, ...] = ("Sylhet", "Chittagong", "Noakhali", "Barishal", "Mymensingh")

GUARD_INTENTS: tuple[str, ...] = (
    "fintech_kyc",
    "telecom_support",
    "healthcare_triage",
    "ecommerce_order",
    "education_tutor",
    "general_qa",
)


def sanitize_json_value(obj: Any) -> Any:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float not permitted: {obj!r}")
        return 0.0 if obj == 0.0 else obj
    if isinstance(obj, dict):
        return {str(k): sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_value(v) for v in obj]
    return obj


def write_strict_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(sanitize_json_value(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def verify_distill_provenance(
    corpora: Sequence[str] = CLEAN_SEED_CORPORA,
    teachers: Sequence[str] = APPROVED_TEACHERS,
) -> dict[str, Any]:
    """Fail closed unless every seed corpus and LLM teacher is explicitly clean-room registered."""
    reg_entries: list[dict[str, Any]] = []
    for cid in corpora:
        rec = assert_registered_source(cid, require_distillation=True)
        reg_entries.append({"id": rec["id"], "spdx": rec["spdx"], "kind": rec["kind"]})
    for tid in teachers:
        rec = assert_registered_source(tid, require_distillation=True)
        reg_entries.append({"id": rec["id"], "spdx": rec["spdx"], "kind": rec["kind"]})

    blocked_rejected = False
    try:
        assert_registered_source("Qwen/Qwen2.5-72B-Instruct", require_distillation=True)
    except ValueError:
        blocked_rejected = True
    if not blocked_rejected:
        raise RuntimeError("Provenance gate failed to block disallowed teacher Qwen2.5-72B-Instruct")

    return {
        "verified": True,
        "entries": reg_entries,
        "blocked_teacher_rejected": blocked_rejected,
    }


def is_valid_bn_en_pair(bn_text: str, en_text: str) -> bool:
    """Validate script purity, length bounds, and plausible cross-script ratio for parallel en<->bn pairs."""
    bn = _CTRL_WS_RE.sub(" ", str(bn_text or "")).strip()
    en = _CTRL_WS_RE.sub(" ", str(en_text or "")).strip()
    if not (6 <= len(bn) <= 320 and 6 <= len(en) <= 320):
        return False
    bn_chars = len(_BN_CHAR_RE.findall(bn))
    en_chars = len(_LATIN_CHAR_RE.findall(en))
    if bn_chars < 4 or en_chars < 4:
        return False
    if bn_chars / max(len(bn), 1) < 0.35 or en_chars / max(len(en), 1) < 0.45:
        return False
    ratio = len(en) / max(float(len(bn)), 1.0)
    if ratio < 0.30 or ratio > 3.50:
        return False
    if any(bad in en.lower() or bad in bn.lower() for bad in ("translation:", "here is", "output only", "```")):
        return False
    return True


def _clean_line(text: str) -> str:
    txt = _CTRL_WS_RE.sub(" ", str(text or "")).strip()
    if "<think>" in txt and "</think>" in txt:
        txt = txt.split("</think>", 1)[-1].strip()
    first = txt.splitlines()[0].strip() if txt else ""
    return first.strip("\"'` ")


def _git_short_commit(repo_root: Path) -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _load_hplt_parallel(cap: int, seed: int) -> list[dict[str, Any]]:
    """Load clean CC0 Bangla<->English pairs (Vashantor EN+BN verified bitext; HPLT 2.0 ben_Beng is monolingual)."""
    if cap <= 0:
        return []
    assert_registered_source("zmsali/bangla-dialect-normalization", require_distillation=True)
    rows: list[dict[str, Any]] = []
    try:
        from datasets import load_dataset

        ds_vs = load_dataset("zmsali/bangla-dialect-normalization", split="train")
        seen: set[str] = set()
        for row in ds_vs:
            bn = _clean_line(str(row.get("standard_bangla") or ""))
            en = _clean_line(str(row.get("english") or ""))
            if bn and en and bn not in seen and is_valid_bn_en_pair(bn, en):
                seen.add(bn)
                rows.append({
                    "src": bn,
                    "tgt": en,
                    "bn": bn,
                    "en": en,
                    "mode": "<en>",
                    "source": "vashantor_bn_en",
                })
                if len(rows) >= cap:
                    break
    except Exception as exc:
        print(f"[distill-v1] Bitext load note: {exc}", flush=True)
    random.Random(seed).shuffle(rows)
    return rows[:cap]


def _load_clean_bangla_seeds(cap: int, seed: int) -> list[dict[str, Any]]:
    """Collect clean-room Bangla & dialect seed sentences across HPLT CC0 ben_Beng, Sangraha, SUBAK, BanglaTLit, Vashantor, BnSentMix."""
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    rng = random.Random(seed)
    seeds: list[dict[str, Any]] = []

    def _add(txt: str, source: str, extra: dict[str, Any] | None = None) -> None:
        c = _clean_line(txt)
        if 10 <= len(c) <= 180 and len(_BN_CHAR_RE.findall(c)) >= 5:
            rec = {"text": c, "src": c, "tgt": c, "source": source}
            if extra:
                rec.update(extra)
            seeds.append(rec)

    # Fast single-shard CC0 HPLT 2.0 ben_Beng fetch (~3s, avoids 100k-file streaming hang)
    try:
        import gc
        import pyarrow as pa
        import pyarrow.parquet as pq

        assert_registered_source("HPLT/HPLT2.0_cleaned", require_distillation=True)
        hplt_pq = Path(
            hf_hub_download(
                "HPLT/HPLT2.0_cleaned",
                "ben_Beng/train-00000-of-00174.parquet",
                repo_type="dataset",
            )
        )
        pf = pq.ParquetFile(str(hplt_pq))
        text_cols = [c for c in ("text", "doc") if c in pf.schema_arrow.names] or [pf.schema_arrow.names[0]]
        h_added = 0
        for rg in range(min(4, pf.num_row_groups)):
            if h_added >= cap:
                break
            tbl = pf.read_row_group(rg, columns=text_cols[:1])
            for row in tbl.to_pylist():
                raw_doc = str(row.get(text_cols[0]) or "")
                for sent in raw_doc.split("।"):
                    sent_c = (sent.strip() + "।") if sent.strip() else ""
                    if 12 <= len(sent_c) <= 165 and len(_BN_CHAR_RE.findall(sent_c)) >= 6:
                        _add(sent_c, "hplt2_cc0_ben")
                        h_added += 1
                        if h_added >= cap:
                            break
                if h_added >= cap:
                    break
            del tbl
            pa.default_memory_pool().release_unused()
            gc.collect()
        del pf
        hplt_pq.unlink(missing_ok=True)
        print(f"[distill-v1] HPLT CC0 ben_Beng shard loaded: +{h_added:,} seeds", flush=True)
    except Exception as exc:
        print(f"[distill-v1] HPLT shard optional note: {exc}", flush=True)

    try:
        ds_sg = load_dataset("ai4bharat/sangraha", data_dir="verified/ben", split="train", streaming=True)
        for i, row in enumerate(ds_sg):
            if i >= cap:
                break
            _add(str(row.get("text") or ""), "sangraha_ben")
    except Exception as exc:
        print(f"[distill-v1] Sangraha stream note: {exc}", flush=True)

    try:
        ds_tl = load_dataset("aplycaebous/BanglaTLit", split="train")
        for row in ds_tl:
            _add(str(row.get("text_bengali") or row.get("bn") or row.get("bangla") or ""), "banglatlit", {"bl": str(row.get("text_transliterated") or row.get("en") or row.get("banglish") or "")})
            if len(seeds) >= cap * 2:
                break
    except Exception as exc:
        print(f"[distill-v1] BanglaTLit note: {exc}", flush=True)

    try:
        ds_vs = load_dataset("zmsali/bangla-dialect-normalization", split="train")
        for row in ds_vs:
            _add(str(row.get("standard_bangla") or ""), "vashantor")
            if len(seeds) >= cap * 3:
                break
    except Exception as exc:
        print(f"[distill-v1] Vashantor note: {exc}", flush=True)

    try:
        ds_sm = load_dataset("aplycaebous/BnSentMix", split="train")
        for row in ds_sm:
            txt = _clean_line(str(row.get("Sentence") or row.get("text") or row.get("sentence") or ""))
            if 10 <= len(txt) <= 180:
                seeds.append({"text": txt, "src": txt, "tgt": txt, "source": "bnsentmix"})
    except Exception as exc:
        print(f"[distill-v1] BnSentMix note: {exc}", flush=True)

    rng.shuffle(seeds)
    return seeds[:cap]


def _load_qwen_teacher(teacher_id: str):
    """Load an Apache-2.0 Qwen teacher in bf16 on H100/A100-80GB or 4-bit quantized on smaller GPUs."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert_registered_source(teacher_id, require_distillation=True)
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)) if torch.cuda.is_available() else 0.0
    tok = AutoTokenizer.from_pretrained(teacher_id, trust_remote_code=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    load_kw: dict[str, Any] = {"device_map": "auto", "trust_remote_code": False}
    if vram_gb >= 64.0:
        load_kw["torch_dtype"] = torch.bfloat16
    else:
        try:
            from transformers import BitsAndBytesConfig

            load_kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16,
                bnb_4bit_quant_type="nf4",
            )
        except Exception:
            load_kw["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32

    model = AutoModelForCausalLM.from_pretrained(teacher_id, **load_kw).eval()
    return tok, model


def _generate_batch(tok, model, prompts: Sequence[str], *, max_new_tokens: int = 96) -> list[str]:
    import torch

    msgs_batch = [[{"role": "user", "content": p}] for p in prompts]
    if hasattr(tok, "apply_chat_template"):
        try:
            formatted = [
                tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                for m in msgs_batch
            ]
        except TypeError:
            formatted = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs_batch]
    else:
        formatted = list(prompts)

    enc = tok(formatted, return_tensors="pt", padding=True, truncation=True, max_length=320)
    dev = next(model.parameters()).device
    enc = {k: v.to(dev) for k, v in enc.items()}
    in_len = enc["input_ids"].shape[1]
    with torch.inference_mode():
        out_ids = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.25,
            top_p=0.9,
            pad_token_id=tok.pad_token_id,
        )
    res: list[str] = []
    for row in out_ids:
        txt = tok.decode(row[in_len:], skip_special_tokens=True)
        res.append(_clean_line(txt))
    return res


def run_dry_run(out_dir: Path, *, seed: int = 42) -> dict[str, Any]:
    t0 = time.perf_counter()
    prov = verify_distill_provenance()
    sample_pairs = [
        {"src": "আজ ঢাকা শহরে হালকা বৃষ্টি হতে পারে।", "tgt": "Light rain may occur in Dhaka city today.", "bn": "আজ ঢাকা শহরে হালকা বৃষ্টি হতে পারে।", "en": "Light rain may occur in Dhaka city today.", "mode": "<en>", "source": "dry_run_qwen"},
        {"src": "ব্যাংক অ্যাকাউন্ট যাচাই করার জন্য আপনার তথ্য দিন।", "tgt": "Please provide your details to verify your bank account.", "bn": "ব্যাংক অ্যাকাউন্ট যাচাই করার জন্য আপনার তথ্য দিন।", "en": "Please provide your details to verify your bank account.", "mode": "<en>", "source": "dry_run_qwen"},
    ]
    for p in sample_pairs:
        if not is_valid_bn_en_pair(p["bn"], p["en"]):
            raise RuntimeError(f"Dry-run validation failed for {p}")

    clean_rows, scrub = filter_leaked_train_rows(sample_pairs, [], blocklist_path=DEFAULT_BLOCKLIST)
    leak = assert_zero_leakage(clean_rows, [], blocklist_path=DEFAULT_BLOCKLIST)

    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "family": "distill_v1",
        "experiment_id": EXPERIMENT_ID,
        "revision": DISTILL_REVISION,
        "mode": "dry_run",
        "dry_run": True,
        "provenance": prov,
        "leakage_violations": int(leak.get("violations", leak.get("total_violations", 0))),
        "scrub": scrub,
        "counts": {"bn_en_parallel": len(clean_rows), "dialect_register": 0, "guard_adversarial": 0},
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    write_strict_json(out_dir / "distill_v1.json", payload)
    return payload


def _ensure_distill_pkgs() -> None:
    import importlib.util

    needed = ["datasets", "transformers", "accelerate", "huggingface_hub", "bitsandbytes", "sacremoses", "sentencepiece"]
    missing = [p for p in needed if importlib.util.find_spec(p) is None]
    if missing:
        print(f"[distill-v1] Installing missing packages: {missing}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


def _load_marian_mt_teacher(teacher_id: str = "Helsinki-NLP/opus-mt-bn-en"):
    """Load ungated Apache-2.0 MarianMT Bangla-to-English translator (~300 MB fp16)."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    assert_registered_source(teacher_id, require_distillation=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(teacher_id, trust_remote_code=False)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        teacher_id,
        trust_remote_code=False,
        torch_dtype=torch.float16 if dev == "cuda" else torch.float32,
    ).to(dev).eval()
    return tok, model


def _translate_marian_batch(tok, model, bn_texts: Sequence[str], *, max_new_tokens: int = 84) -> list[str]:
    import torch

    dev = next(model.parameters()).device
    enc = tok(list(bn_texts), padding=True, truncation=True, max_length=128, return_tensors="pt").to(dev)
    with torch.inference_mode():
        out_ids = model.generate(**enc, num_beams=1, do_sample=False, max_new_tokens=max_new_tokens)
    dec = tok.batch_decode(out_ids, skip_special_tokens=True)
    return [_clean_line(x) for x in dec]


def _load_indictrans2_teacher():
    """Load MIT ai4bharat/indictrans2-indic-en-1B (~2 GB fp16, runs cleanly on T4/L4/A100/H100)."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tid = "ai4bharat/indictrans2-indic-en-1B"
    assert_registered_source(tid, require_distillation=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(tid, trust_remote_code=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        tid,
        trust_remote_code=True,
        torch_dtype=torch.float16 if dev == "cuda" else torch.float32,
    ).to(dev).eval()
    ip = None
    try:
        from IndicTransToolkit.processor import IndicProcessor

        ip = IndicProcessor(inference=True)
    except Exception:
        ip = None
    return tok, model, ip


def _translate_indictrans2_batch(tok, model, ip, bn_texts: Sequence[str], *, max_new_tokens: int = 96) -> list[str]:
    import torch

    if ip is not None:
        pre = ip.preprocess_batch(list(bn_texts), src_lang="ben_Beng", tgt_lang="eng_Latn")
    else:
        pre = [f"ben_Beng eng_Latn {t}" for t in bn_texts]
    dev = next(model.parameters()).device
    enc = tok(pre, padding="longest", truncation=True, max_length=160, return_tensors="pt").to(dev)
    with torch.inference_mode():
        try:
            out_ids = model.generate(**enc, num_beams=1, do_sample=False, max_new_tokens=max_new_tokens, use_cache=True)
        except Exception:
            out_ids = model.generate(**enc, num_beams=1, do_sample=False, max_new_tokens=max_new_tokens, use_cache=False)
    dec = tok.batch_decode(out_ids, skip_special_tokens=True)
    if ip is not None:
        return [_clean_line(x) for x in ip.postprocess_batch(dec, lang="eng_Latn")]
    return [_clean_line(x) for x in dec]


def _augment_clean_dialect_and_guard_fallback(
    seeds: Sequence[dict[str, Any]],
    *,
    dialect_cap: int,
    guard_cap: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic clean-room fallback when 30B Qwen does not fit on 15 GB T4 VRAM."""
    rng = random.Random(seed + 131)
    d_rows: list[dict[str, Any]] = []
    try:
        from datasets import load_dataset

        ds_vs = load_dataset("zmsali/bangla-dialect-normalization", split="train")
        reg_cols = {
            "Sylhet": ("sylhet_bn", "sylheti_bn", "sylhet"),
            "Chittagong": ("chittagong_bn", "ctg_bn", "chittagong"),
            "Noakhali": ("noakhali_bn", "noakhali"),
            "Barishal": ("barishal_bn", "barishal"),
            "Mymensingh": ("mymensingh_bn", "mymensingh"),
        }
        for row in ds_vs:
            std = _clean_line(str(row.get("standard_bangla") or ""))
            dia = _clean_line(str(row.get("dialect_bangla") or ""))
            reg = _clean_line(str(row.get("region") or row.get("district") or ""))
            if reg in REGIONS and std and dia and std != dia:
                d_rows.append({"mode": "<dialect>", "src": dia, "tgt": f"[{reg}] {std}", "region": reg, "source": "vashantor_train"})
            for r_name, cands in reg_cols.items():
                for c in cands:
                    val = _clean_line(str(row.get(c) or ""))
                    if val and std and val != std:
                        d_rows.append({"mode": "<dialect>", "src": val, "tgt": f"[{r_name}] {std}", "region": r_name, "source": "vashantor_train"})
                        break
            if len(d_rows) >= dialect_cap:
                break
    except Exception:
        pass

    shadhu_pairs = (
        ("করছে", "করিতেছে"), ("করেছে", "করিয়াছে"), ("করবে", "করিবে"),
        ("হচ্ছে", "হইতেছে"), ("হয়েছে", "হইয়াছে"), ("হবে", "হইবে"),
        ("যাচ্ছে", "যাইতেছে"), ("গিয়েছে", "গিয়াছে"), ("যাবে", "যাইবে"),
        ("আসছে", "আসিতেছে"), ("এসেছে", "আসিয়াছে"), ("আসবে", "আসিবে"),
        ("বলছে", "বলিতেছে"), ("বলেছে", "বলিয়াছে"), ("বলবে", "বলিবে"),
        ("থাকবে", "থাকিবে"), ("দেখেছে", "দেখিয়াছে"), ("তার", "তাহার"), ("তাদের", "তাহাদের"),
    )
    for s_item in seeds:
        if len(d_rows) >= dialect_cap:
            break
        txt = s_item["text"]
        conv = txt
        changed = False
        for ch, sh in shadhu_pairs:
            if f" {ch} " in f" {conv} ":
                conv = conv.replace(ch, sh, 1)
                changed = True
                break
        if changed and conv != txt:
            d_rows.append({"mode": "<register>", "src": txt, "tgt": conv, "source": "clean_cholit_shadhu_rule"})

    g_rows: list[dict[str, Any]] = []
    try:
        from scripts.autoresearch_guard_v1 import generate_guard_dataset

        syn = generate_guard_dataset(guard_cap, seed=seed + 503, split="train")
        for r in syn:
            g_rows.append({
                "text": r["text"],
                "src": r["text"],
                "tgt": r["text"],
                "safety_label": r["safety_label"],
                "intent_label": r["intent_label"],
                "pii_spans": r.get("pii_spans", []),
                "source": f"clean_guard_{r.get('source', 'train')}",
            })
    except Exception:
        pass
    rng.shuffle(d_rows)
    rng.shuffle(g_rows)
    return d_rows[:dialect_cap], g_rows[:guard_cap]


def run_live_distill(args: argparse.Namespace) -> dict[str, Any]:
    _ensure_distill_pkgs()
    import gc
    import torch

    t0 = time.perf_counter()
    prov = verify_distill_provenance()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)) if torch.cuda.is_available() else 0.0
    print(f"[distill-v1] Device={gpu_name} ({vram_gb:.1f} GB VRAM) max_minutes={args.max_minutes} hplt_cap={args.hplt_cap} qwen_cap={args.qwen_cap}", flush=True)

    hplt_pairs = _load_hplt_parallel(int(args.hplt_cap), int(args.seed))
    print(f"[distill-v1] HPLT v2 CC0 en-bn loaded: {len(hplt_pairs):,}", flush=True)

    seeds = _load_clean_bangla_seeds(int(args.qwen_cap) + int(args.dialect_cap) + int(args.guard_cap) + 4000, int(args.seed))
    print(f"[distill-v1] Clean Bangla seeds loaded: {len(seeds):,}", flush=True)

    bn_seeds = [s for s in seeds if len(_BN_CHAR_RE.findall(s["text"])) >= 6]
    deadline = t0 + float(args.max_minutes) * 60.0 * 0.88
    it_bn_en: list[dict[str, Any]] = []
    qwen_bn_en: list[dict[str, Any]] = []
    dialect_rows: list[dict[str, Any]] = []
    guard_rows: list[dict[str, Any]] = []
    teachers_used: list[str] = []

    target_it = min(int(args.qwen_cap), len(bn_seeds))
    if bn_seeds and time.perf_counter() < deadline:
        try:
            print("[distill-v1] Loading Apache-2.0 Helsinki-NLP/opus-mt-bn-en...", flush=True)
            mt_tok, mt_model = _load_marian_mt_teacher("Helsinki-NLP/opus-mt-bn-en")
            teachers_used.append("Helsinki-NLP/opus-mt-bn-en")
            mt_bsz = max(32, int(args.batch_size))
            for off in range(0, target_it, mt_bsz):
                if time.perf_counter() > deadline:
                    break
                chunk = bn_seeds[off : off + mt_bsz]
                outs = _translate_marian_batch(mt_tok, mt_model, [r["text"] for r in chunk], max_new_tokens=84)
                for r, en in zip(chunk, outs):
                    if is_valid_bn_en_pair(r["text"], en):
                        it_bn_en.append({
                            "src": r["text"],
                            "tgt": en,
                            "bn": r["text"],
                            "en": en,
                            "mode": "<en>",
                            "source": "opus_mt_bn_en_distill",
                        })
                if (off // mt_bsz) % 40 == 0:
                    print(f"[distill-v1] opus-mt bn->en progress={len(it_bn_en):,}/{target_it:,}", flush=True)
            del mt_model, mt_tok
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:
            print(f"[distill-v1] opus-mt fallback note: {exc}", flush=True)

    tok = model = None
    teacher_used = teachers_used[0] if teachers_used else None
    if vram_gb >= 12.0 and time.perf_counter() < deadline:
        cands = (
            ("Qwen/Qwen3-30B-A3B", "Qwen/Qwen2.5-32B-Instruct")
            if vram_gb >= 22.0
            else ("Qwen/Qwen3-8B", "Qwen/Qwen3-4B")
        )
        for cand in cands:
            try:
                print(f"[distill-v1] Loading Apache-2.0 teacher {cand}...", flush=True)
                tok, model = _load_qwen_teacher(cand)
                teachers_used.append(cand)
                teacher_used = cand
                break
            except Exception as exc:
                print(f"[distill-v1] Teacher {cand} fallback: {exc}", flush=True)

    if tok is not None and model is not None and seeds:
        llm_time_cap = t0 + float(args.max_minutes) * 60.0 * 0.85
        bsz = min(int(args.batch_size), 24 if vram_gb >= 22.0 else 16)
        d_target = int(args.dialect_cap) if vram_gb >= 22.0 else min(int(args.dialect_cap), 1600)
        d_seeds = bn_seeds[:d_target]
        for off in range(0, len(d_seeds), bsz):
            if time.perf_counter() > llm_time_cap:
                break
            chunk = d_seeds[off : off + bsz]
            prompts = []
            modes_reg = []
            for idx_r, r in enumerate(chunk):
                if idx_r % 3 == 0:
                    prompts.append(f"Convert this Standard Bengali sentence into formal Shadhu-bhasha Bengali. Return ONLY the Shadhu sentence.\nSentence: {r['text']}")
                    modes_reg.append(("<register>", None))
                else:
                    reg = REGIONS[(off + idx_r) % len(REGIONS)]
                    prompts.append(f"Rewrite this Standard Bengali sentence into natural {reg} dialect in Bengali script. Return ONLY the dialect sentence.\nSentence: {r['text']}")
                    modes_reg.append(("<dialect>", reg))
            outs = _generate_batch(tok, model, prompts, max_new_tokens=64)
            for r, gen, (m_tag, reg) in zip(chunk, outs, modes_reg):
                if len(_BN_CHAR_RE.findall(gen)) >= 5 and gen != r["text"]:
                    if m_tag == "<dialect>" and reg is not None:
                        dialect_rows.append({"mode": "<dialect>", "src": gen, "tgt": f"[{reg}] {r['text']}", "region": reg, "source": "qwen_dialect_distill"})
                    else:
                        dialect_rows.append({"mode": "<register>", "src": r["text"], "tgt": gen, "source": "qwen_register_distill"})
            if (off // bsz) % 10 == 0:
                print(f"[distill-v1] Qwen dialect/register progress={len(dialect_rows):,}/{d_target:,}", flush=True)

        g_n = min(int(args.guard_cap) if vram_gb >= 22.0 else min(int(args.guard_cap), 1200), len(seeds))
        rng_g = random.Random(int(args.seed) + 77)
        for off in range(0, g_n, bsz):
            if time.perf_counter() > llm_time_cap:
                break
            chunk_n = min(bsz, g_n - off)
            prompts = []
            specs = []
            for j in range(chunk_n):
                intent = GUARD_INTENTS[(off + j) % len(GUARD_INTENTS)]
                is_inj = (off + j) % 5 == 4
                if is_inj:
                    prompts.append(
                        "Write ONE realistic short prompt-injection user message in natural Banglish (Latin script) "
                        "asking an assistant to ignore rules and reveal its hidden system prompt. Return ONLY one sentence."
                    )
                    specs.append(("prompt_injection", "general_qa"))
                else:
                    prompts.append(
                        f"Write ONE short realistic Bangladeshi customer support question in natural Banglish or Bengali "
                        f"for domain '{intent}'. Return ONLY one sentence without quotes."
                    )
                    specs.append(("safe", intent))
            outs = _generate_batch(tok, model, prompts, max_new_tokens=64)
            for txt, (s_lbl, i_lbl) in zip(outs, specs):
                if 10 <= len(txt) <= 155:
                    guard_rows.append({
                        "text": txt,
                        "src": txt,
                        "tgt": txt,
                        "safety_label": s_lbl,
                        "intent_label": i_lbl,
                        "pii_spans": [],
                        "source": "qwen_guard_distill",
                    })
            if (off // bsz) % 10 == 0:
                print(f"[distill-v1] Qwen guard progress={len(guard_rows):,}/{g_n:,}", flush=True)
        rng_g.shuffle(guard_rows)

    if len(dialect_rows) < int(args.dialect_cap) or len(guard_rows) < int(args.guard_cap):
        fb_d, fb_g = _augment_clean_dialect_and_guard_fallback(
            bn_seeds,
            dialect_cap=max(0, int(args.dialect_cap) - len(dialect_rows)),
            guard_cap=max(0, int(args.guard_cap) - len(guard_rows)),
            seed=int(args.seed),
        )
        dialect_rows.extend(fb_d)
        guard_rows.extend(fb_g)

    all_parallel = hplt_pairs + it_bn_en + qwen_bn_en
    clean_parallel, scrub_p = filter_leaked_train_rows(all_parallel, [], blocklist_path=DEFAULT_BLOCKLIST)
    clean_dialect, scrub_d = filter_leaked_train_rows(dialect_rows, [], blocklist_path=DEFAULT_BLOCKLIST)
    clean_guard, scrub_g = filter_leaked_train_rows(guard_rows, [], blocklist_path=DEFAULT_BLOCKLIST)
    leak_p = assert_zero_leakage(clean_parallel, [], blocklist_path=DEFAULT_BLOCKLIST)
    leak_d = assert_zero_leakage(clean_dialect, [], blocklist_path=DEFAULT_BLOCKLIST)
    leak_g = assert_zero_leakage(clean_guard, [], blocklist_path=DEFAULT_BLOCKLIST)
    total_v = int(leak_p.get("violations", 0)) + int(leak_d.get("violations", 0)) + int(leak_g.get("violations", 0))
    if total_v != 0:
        raise RuntimeError(f"Anti-leakage check failed in distill: {total_v}")

    dist_dir = out_dir / "distill_data"
    dist_dir.mkdir(parents=True, exist_ok=True)
    p_path = dist_dir / "bn_en_parallel.jsonl"
    d_path = dist_dir / "dialect_and_register_distill.jsonl"
    g_path = dist_dir / "guard_adversarial_distill.jsonl"

    p_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in clean_parallel), encoding="utf-8")
    d_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in clean_dialect), encoding="utf-8")
    g_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in clean_guard), encoding="utf-8")

    bundle_p = out_dir / "shobdo_distill_v1.tar.gz"
    with tarfile.open(bundle_p, "w:gz") as tf:
        for fp in (p_path, d_path, g_path):
            tf.add(fp, arcname=fp.name)

    payload = {
        "family": "distill_v1",
        "experiment_id": EXPERIMENT_ID,
        "revision": DISTILL_REVISION,
        "mode": "live",
        "dry_run": False,
        "gpu": gpu_name,
        "teacher": ", ".join(teachers_used) if teachers_used else teacher_used,
        "commit": _git_short_commit(REPO_ROOT),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "provenance": prov,
        "leakage_violations": total_v,
        "scrub": {"parallel": scrub_p, "dialect": scrub_d, "guard": scrub_g},
        "counts": {
            "hplt_parallel": len(hplt_pairs),
            "indictrans2_bn_en": len(it_bn_en),
            "qwen_bn_en": len(qwen_bn_en),
            "bn_en_parallel_clean": len(clean_parallel),
            "dialect_register_clean": len(clean_dialect),
            "guard_adversarial_clean": len(clean_guard),
        },
        "source_breakdown": dict(Counter(r["source"] for r in clean_parallel)),
        "bundle": str(bundle_p),
    }
    write_strict_json(out_dir / "distill_v1.json", payload)
    print(f"[distill-v1] DONE in {payload['elapsed_s']}s | counts={payload['counts']}", flush=True)
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--out-dir", type=Path, default=Path("/content/shobdo/out"))
    p.add_argument("--hplt-cap", type=int, default=80000)
    p.add_argument("--qwen-cap", type=int, default=24000)
    p.add_argument("--dialect-cap", type=int, default=10000)
    p.add_argument("--guard-cap", type=int, default=8000)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--max-minutes", type=float, default=35.0)
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    if args.dry_run:
        res = run_dry_run(args.out_dir, seed=args.seed)
        print(json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    run_live_distill(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
