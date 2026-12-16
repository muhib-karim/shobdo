#!/usr/bin/env python3
"""EXP-DISTILL-001: Clean-Room Multi-Source Parallel Bangla Data Factory (HPLT v2 CC0 + Apache-2.0 Qwen3/2.5)."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
import json
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

REPO_ROOT = Path("/content/shobdo/repo") if Path("/content/shobdo/repo").is_dir() else Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts._train_core import (  # noqa: E402
    assert_finite_json,
    ensure_pkgs,
    git_short_commit as _core_git_short_commit,
    sanitize_json_value as _core_sanitize_json,
    write_strict_json as _core_write_strict_json,
    write_tar_gz_from_dir,
)
from scripts.antileak_global import (  # noqa: E402
    DEFAULT_BLOCKLIST,
    assert_registered_source,
    assert_zero_leakage,
    filter_leaked_train_rows,
)

EXPERIMENT_ID = "EXP-DISTILL-001"
DISTILL_REVISION = "v1.0"

CLEAN_SEED_CORPORA: tuple[str, ...] = (
    "HPLT/HPLT2.0_cleaned", "ai4bharat/sangraha", "SUST-CSE-Speech/SUBAK.KO",
    "aplycaebous/BanglaTLit", "zmsali/bangla-dialect-normalization", "aplycaebous/BnSentMix",
)
APPROVED_TEACHERS: tuple[str, ...] = (
    "Helsinki-NLP/opus-mt-bn-en", "ai4bharat/indictrans2-indic-en-1B",
    "Qwen/Qwen3-8B", "Qwen/Qwen3-4B", "Qwen/Qwen3-30B-A3B", "Qwen/Qwen2.5-32B-Instruct",
)
REGIONS: tuple[str, ...] = ("Sylhet", "Chittagong", "Noakhali", "Barishal", "Mymensingh")
GUARD_INTENTS: tuple[str, ...] = ("fintech_kyc", "telecom_support", "healthcare_triage", "ecommerce_order", "education_tutor", "general_qa")

_BN_CHAR_RE = re.compile(r"[\u0980-\u09FF]")
_LATIN_CHAR_RE = re.compile(r"[A-Za-z]")
_CTRL_WS_RE = re.compile(r"\s+")


def sanitize_json_value(obj: Any) -> Any:
    assert_finite_json(obj)
    return _core_sanitize_json(obj)


def write_strict_json(path: Path, payload: dict[str, Any]) -> None:
    _core_write_strict_json(path, sanitize_json_value(payload), sanitize=False)


def verify_distill_provenance(corpora: Sequence[str] = CLEAN_SEED_CORPORA, teachers: Sequence[str] = APPROVED_TEACHERS) -> dict[str, Any]:
    """Fail closed unless every seed corpus and LLM teacher is explicitly clean-room registered."""
    reg_entries = [{"id": (rec := assert_registered_source(cid, require_distillation=True))["id"], "spdx": rec["spdx"], "kind": rec["kind"]} for cid in (*corpora, *teachers)]
    blocked_rejected = False
    try:
        assert_registered_source("Qwen/Qwen2.5-72B-Instruct", require_distillation=True)
    except ValueError:
        blocked_rejected = True
    if not blocked_rejected:
        raise RuntimeError("Provenance gate failed to block disallowed teacher Qwen2.5-72B-Instruct")
    return {"verified": True, "entries": reg_entries, "blocked_teacher_rejected": blocked_rejected}


def is_valid_bn_en_pair(bn_text: str, en_text: str) -> bool:
    """Validate script purity, length bounds, and plausible cross-script ratio for parallel en<->bn pairs."""
    bn, en = _CTRL_WS_RE.sub(" ", str(bn_text or "")).strip(), _CTRL_WS_RE.sub(" ", str(en_text or "")).strip()
    if not (6 <= len(bn) <= 320 and 6 <= len(en) <= 320):
        return False
    bn_c, en_c = len(_BN_CHAR_RE.findall(bn)), len(_LATIN_CHAR_RE.findall(en))
    if bn_c < 4 or en_c < 4 or bn_c / max(len(bn), 1) < 0.35 or en_c / max(len(en), 1) < 0.45:
        return False
    if not (0.30 <= len(en) / max(float(len(bn)), 1.0) <= 3.50):
        return False
    return not any(bad in en.lower() or bad in bn.lower() for bad in ("translation:", "here is", "output only", "```"))


def _clean_line(text: str) -> str:
    txt = _CTRL_WS_RE.sub(" ", str(text or "")).strip()
    if "<think>" in txt and "</think>" in txt:
        txt = txt.split("</think>", 1)[-1].strip()
    return (txt.splitlines()[0].strip() if txt else "").strip("\"'` ")


def _git_short_commit(repo_root: Path) -> str:
    res = _core_git_short_commit(repo_root)
    return "unknown" if res == "HEAD" else res


def _load_hplt_parallel(cap: int, seed: int) -> list[dict[str, Any]]:
    """Load clean CC0 Bangla<->English pairs (Vashantor EN+BN verified bitext; HPLT 2.0 ben_Beng is monolingual)."""
    if cap <= 0:
        return []
    assert_registered_source("zmsali/bangla-dialect-normalization", require_distillation=True)
    rows: list[dict[str, Any]] = []
    try:
        from datasets import load_dataset
        seen: set[str] = set()
        for row in load_dataset("zmsali/bangla-dialect-normalization", split="train"):
            bn, en = _clean_line(str(row.get("standard_bangla") or "")), _clean_line(str(row.get("english") or ""))
            if bn and en and bn not in seen and is_valid_bn_en_pair(bn, en):
                seen.add(bn)
                rows.append({"src": bn, "tgt": en, "bn": bn, "en": en, "mode": "<en>", "source": "vashantor_bn_en"})
                if len(rows) >= cap:
                    break
    except Exception as exc:
        print(f"[distill-v1] Bitext load note: {exc}", flush=True)
    random.Random(seed).shuffle(rows)
    return rows[:cap]


def _load_clean_bangla_seeds(cap: int, seed: int) -> list[dict[str, Any]]:
    """Collect clean-room Bangla & dialect seed sentences across HPLT CC0, Sangraha, BanglaTLit, Vashantor, BnSentMix."""
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    seeds: list[dict[str, Any]] = []
    def _add(txt: str, source: str, extra: dict[str, Any] | None = None) -> None:
        if 10 <= len(c := _clean_line(txt)) <= 180 and len(_BN_CHAR_RE.findall(c)) >= 5:
            seeds.append({"text": c, "src": c, "tgt": c, "source": source, **(extra or {})})

    try:
        import gc, pyarrow as pa, pyarrow.parquet as pq
        assert_registered_source("HPLT/HPLT2.0_cleaned", require_distillation=True)
        hplt_pq = Path(hf_hub_download("HPLT/HPLT2.0_cleaned", "ben_Beng/train-00000-of-00174.parquet", repo_type="dataset"))
        pf = pq.ParquetFile(str(hplt_pq))
        tcols = [c for c in ("text", "doc") if c in pf.schema_arrow.names] or [pf.schema_arrow.names[0]]
        h_added = 0
        for rg in range(min(4, pf.num_row_groups)):
            if h_added >= cap:
                break
            tbl = pf.read_row_group(rg, columns=tcols[:1])
            for row in tbl.to_pylist():
                for sent in str(row.get(tcols[0]) or "").split("।"):
                    if sent.strip() and 12 <= len(sc := sent.strip() + "।") <= 165 and len(_BN_CHAR_RE.findall(sc)) >= 6:
                        _add(sc, "hplt2_cc0_ben")
                        h_added += 1
                        if h_added >= cap:
                            break
                if h_added >= cap:
                    break
            del tbl; pa.default_memory_pool().release_unused(); gc.collect()
        del pf; hplt_pq.unlink(missing_ok=True)
        print(f"[distill-v1] HPLT CC0 ben_Beng shard loaded: +{h_added:,} seeds", flush=True)
    except Exception as exc:
        print(f"[distill-v1] HPLT shard optional note: {exc}", flush=True)

    for label, ds_id, ds_kw, limit, fn in (
        ("Sangraha stream", "ai4bharat/sangraha", {"data_dir": "verified/ben", "split": "train", "streaming": True}, cap, lambda r: _add(str(r.get("text") or ""), "sangraha_ben")),
        ("BanglaTLit", "aplycaebous/BanglaTLit", {"split": "train"}, cap * 2, lambda r: _add(str(r.get("text_bengali") or r.get("bn") or r.get("bangla") or ""), "banglatlit", {"bl": str(r.get("text_transliterated") or r.get("en") or r.get("banglish") or "")})),
        ("Vashantor", "zmsali/bangla-dialect-normalization", {"split": "train"}, cap * 3, lambda r: _add(str(r.get("standard_bangla") or ""), "vashantor")),
    ):
        try:
            for i, row in enumerate(load_dataset(ds_id, **ds_kw)):
                fn(row)
                if (i + 1 if label == "Sangraha stream" else len(seeds)) >= limit:
                    break
        except Exception as exc:
            print(f"[distill-v1] {label} note: {exc}", flush=True)
    try:
        for row in load_dataset("aplycaebous/BnSentMix", split="train"):
            if 10 <= len(txt := _clean_line(str(row.get("Sentence") or row.get("text") or row.get("sentence") or ""))) <= 180:
                seeds.append({"text": txt, "src": txt, "tgt": txt, "source": "bnsentmix"})
    except Exception as exc:
        print(f"[distill-v1] BnSentMix note: {exc}", flush=True)

    random.Random(seed).shuffle(seeds)
    return seeds[:cap]


def _load_qwen_teacher(teacher_id: str):
    """Load an Apache-2.0 Qwen teacher in bf16 on H100/A100-80GB or 4-bit quantized on smaller GPUs."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert_registered_source(teacher_id, require_distillation=True)
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)) if torch.cuda.is_available() else 0.0
    tok = AutoTokenizer.from_pretrained(teacher_id, trust_remote_code=False)
    tok.pad_token = tok.pad_token or tok.eos_token
    tok.padding_side = "left"
    load_kw: dict[str, Any] = {"device_map": "auto", "trust_remote_code": False}
    if vram_gb >= 64.0:
        load_kw["torch_dtype"] = torch.bfloat16
    else:
        try:
            from transformers import BitsAndBytesConfig
            load_kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16, bnb_4bit_quant_type="nf4")
        except Exception:
            load_kw["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32
    return tok, AutoModelForCausalLM.from_pretrained(teacher_id, **load_kw).eval()


def _generate_batch(tok, model, prompts: Sequence[str], *, max_new_tokens: int = 96) -> list[str]:
    import torch
    msgs = [[{"role": "user", "content": p}] for p in prompts]
    if hasattr(tok, "apply_chat_template"):
        try:
            formatted = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False) for m in msgs]
        except TypeError:
            formatted = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
    else:
        formatted = list(prompts)
    dev = next(model.parameters()).device
    enc = {k: v.to(dev) for k, v in tok(formatted, return_tensors="pt", padding=True, truncation=True, max_length=320).items()}
    in_len = enc["input_ids"].shape[1]
    with torch.inference_mode():
        out_ids = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.25, top_p=0.9, pad_token_id=tok.pad_token_id)
    return [_clean_line(tok.decode(row[in_len:], skip_special_tokens=True)) for row in out_ids]


def run_dry_run(out_dir: Path, *, seed: int = 42) -> dict[str, Any]:
    t0, prov = time.perf_counter(), verify_distill_provenance()
    pairs = [
        {"src": "আজ ঢাকা শহরে হালকা বৃষ্টি হতে পারে।", "tgt": "Light rain may occur in Dhaka city today.", "bn": "আজ ঢাকা শহরে হালকা বৃষ্টি হতে পারে।", "en": "Light rain may occur in Dhaka city today.", "mode": "<en>", "source": "dry_run_qwen"},
        {"src": "ব্যাংক অ্যাকাউন্ট যাচাই করার জন্য আপনার তথ্য দিন।", "tgt": "Please provide your details to verify your bank account.", "bn": "ব্যাংক অ্যাকাউন্ট যাচাই করার জন্য আপনার তথ্য দিন।", "en": "Please provide your details to verify your bank account.", "mode": "<en>", "source": "dry_run_qwen"},
    ]
    for p in pairs:
        if not is_valid_bn_en_pair(p["bn"], p["en"]):
            raise RuntimeError(f"Dry-run validation failed for {p}")
    clean_rows, scrub = filter_leaked_train_rows(pairs, [], blocklist_path=DEFAULT_BLOCKLIST)
    leak = assert_zero_leakage(clean_rows, [], blocklist_path=DEFAULT_BLOCKLIST)
    payload = {"family": "distill_v1", "experiment_id": EXPERIMENT_ID, "revision": DISTILL_REVISION, "mode": "dry_run", "dry_run": True, "provenance": prov, "leakage_violations": int(leak.get("violations", leak.get("total_violations", 0))), "scrub": scrub, "counts": {"bn_en_parallel": len(clean_rows), "dialect_register": 0, "guard_adversarial": 0}, "elapsed_s": round(time.perf_counter() - t0, 3)}
    write_strict_json(Path(out_dir) / "distill_v1.json", payload)
    return payload


def _ensure_distill_pkgs() -> None:
    ensure_pkgs(["datasets", "transformers", "accelerate", "huggingface_hub", "bitsandbytes", "sacremoses", "sentencepiece"], tag="distill-v1")


def _load_marian_mt_teacher(teacher_id: str = "Helsinki-NLP/opus-mt-bn-en"):
    """Load ungated Apache-2.0 MarianMT Bangla-to-English translator (~300 MB fp16)."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    assert_registered_source(teacher_id, require_distillation=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return AutoTokenizer.from_pretrained(teacher_id, trust_remote_code=False), AutoModelForSeq2SeqLM.from_pretrained(teacher_id, trust_remote_code=False, torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()


def _translate_marian_batch(tok, model, bn_texts: Sequence[str], *, max_new_tokens: int = 84) -> list[str]:
    import torch
    enc = tok(list(bn_texts), padding=True, truncation=True, max_length=128, return_tensors="pt").to(next(model.parameters()).device)
    with torch.inference_mode():
        out_ids = model.generate(**enc, num_beams=1, do_sample=False, max_new_tokens=max_new_tokens)
    return [_clean_line(x) for x in tok.batch_decode(out_ids, skip_special_tokens=True)]


def _load_indictrans2_teacher():
    """Load MIT ai4bharat/indictrans2-indic-en-1B (~2 GB fp16)."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    tid = "ai4bharat/indictrans2-indic-en-1B"
    assert_registered_source(tid, require_distillation=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(tid, trust_remote_code=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(tid, trust_remote_code=True, torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
    try:
        from IndicTransToolkit.processor import IndicProcessor
        ip = IndicProcessor(inference=True)
    except Exception:
        ip = None
    return tok, model, ip


def _translate_indictrans2_batch(tok, model, ip, bn_texts: Sequence[str], *, max_new_tokens: int = 96) -> list[str]:
    import torch
    pre = ip.preprocess_batch(list(bn_texts), src_lang="ben_Beng", tgt_lang="eng_Latn") if ip is not None else [f"ben_Beng eng_Latn {t}" for t in bn_texts]
    enc = tok(pre, padding="longest", truncation=True, max_length=160, return_tensors="pt").to(next(model.parameters()).device)
    with torch.inference_mode():
        try:
            out_ids = model.generate(**enc, num_beams=1, do_sample=False, max_new_tokens=max_new_tokens, use_cache=True)
        except Exception:
            out_ids = model.generate(**enc, num_beams=1, do_sample=False, max_new_tokens=max_new_tokens, use_cache=False)
    dec = tok.batch_decode(out_ids, skip_special_tokens=True)
    return [_clean_line(x) for x in (ip.postprocess_batch(dec, lang="eng_Latn") if ip is not None else dec)]


def _augment_clean_dialect_and_guard_fallback(seeds: Sequence[dict[str, Any]], *, dialect_cap: int, guard_cap: int, seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic clean-room fallback when 30B Qwen does not fit on 15 GB T4 VRAM."""
    rng, d_rows, g_rows = random.Random(seed + 131), [], []
    reg_cols = {"Sylhet": ("sylhet_bn", "sylheti_bn", "sylhet"), "Chittagong": ("chittagong_bn", "ctg_bn", "chittagong"), "Noakhali": ("noakhali_bn", "noakhali"), "Barishal": ("barishal_bn", "barishal"), "Mymensingh": ("mymensingh_bn", "mymensingh")}
    try:
        from datasets import load_dataset
        for row in load_dataset("zmsali/bangla-dialect-normalization", split="train"):
            std, dia, reg = _clean_line(str(row.get("standard_bangla") or "")), _clean_line(str(row.get("dialect_bangla") or "")), _clean_line(str(row.get("region") or row.get("district") or ""))
            if reg in REGIONS and std and dia and std != dia:
                d_rows.append({"mode": "<dialect>", "src": dia, "tgt": f"[{reg}] {std}", "region": reg, "source": "vashantor_train"})
            for r_name, cands in reg_cols.items():
                if (val := next((v for c in cands if (v := _clean_line(str(row.get(c) or "")))), "")) and std and val != std:
                    d_rows.append({"mode": "<dialect>", "src": val, "tgt": f"[{r_name}] {std}", "region": r_name, "source": "vashantor_train"})
            if len(d_rows) >= dialect_cap:
                break
    except Exception:
        pass
    shadhu = (("করছে", "করিতেছে"), ("করেছে", "করিয়াছে"), ("করবে", "করিবে"), ("হচ্ছে", "হইতেছে"), ("হয়েছে", "হইয়াছে"), ("হবে", "হইবে"), ("যাচ্ছে", "যাইতেছে"), ("গিয়েছে", "গিয়াছে"), ("যাবে", "যাইবে"), ("আসছে", "আসিতেছে"), ("এসেছে", "আসিয়াছে"), ("আসবে", "আসিবে"), ("বলছে", "বলিতেছে"), ("বলেছে", "বলিয়াছে"), ("বলবে", "বলিবে"), ("থাকবে", "থাকিবে"), ("দেখেছে", "দেখিয়াছে"), ("তার", "তাহার"), ("তাদের", "তাহাদের"))
    for s_item in seeds:
        if len(d_rows) >= dialect_cap:
            break
        txt = s_item["text"]
        for ch, sh in shadhu:
            if f" {ch} " in f" {txt} " and (conv := txt.replace(ch, sh, 1)) != txt:
                d_rows.append({"mode": "<register>", "src": txt, "tgt": conv, "source": "clean_cholit_shadhu_rule"})
                break
    try:
        from scripts.autoresearch_guard_v1 import generate_guard_dataset
        for r in generate_guard_dataset(guard_cap, seed=seed + 503, split="train"):
            g_rows.append({"text": r["text"], "src": r["text"], "tgt": r["text"], "safety_label": r["safety_label"], "intent_label": r["intent_label"], "pii_spans": r.get("pii_spans", []), "source": f"clean_guard_{r.get('source', 'train')}"})
    except Exception:
        pass
    rng.shuffle(d_rows); rng.shuffle(g_rows)
    return d_rows[:dialect_cap], g_rows[:guard_cap]


def run_live_distill(args: argparse.Namespace) -> dict[str, Any]:
    _ensure_distill_pkgs()
    import gc, torch
    t0, prov, out_dir = time.perf_counter(), verify_distill_provenance(), Path(args.out_dir)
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
    it_bn_en, qwen_bn_en, dialect_rows, guard_rows, teachers_used = [], [], [], [], []
    if bn_seeds and time.perf_counter() < deadline:
        try:
            print("[distill-v1] Loading Apache-2.0 Helsinki-NLP/opus-mt-bn-en...", flush=True)
            mt_tok, mt_model = _load_marian_mt_teacher("Helsinki-NLP/opus-mt-bn-en")
            teachers_used.append("Helsinki-NLP/opus-mt-bn-en")
            mt_bsz, target_it = max(32, int(args.batch_size)), min(int(args.qwen_cap), len(bn_seeds))
            for off in range(0, target_it, mt_bsz):
                if time.perf_counter() > deadline:
                    break
                chunk = bn_seeds[off : off + mt_bsz]
                for r, en in zip(chunk, _translate_marian_batch(mt_tok, mt_model, [r["text"] for r in chunk], max_new_tokens=84)):
                    if is_valid_bn_en_pair(r["text"], en):
                        it_bn_en.append({"src": r["text"], "tgt": en, "bn": r["text"], "en": en, "mode": "<en>", "source": "opus_mt_bn_en_distill"})
                if (off // mt_bsz) % 40 == 0:
                    print(f"[distill-v1] opus-mt bn->en progress={len(it_bn_en):,}/{target_it:,}", flush=True)
            del mt_model, mt_tok; gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:
            print(f"[distill-v1] opus-mt fallback note: {exc}", flush=True)

    tok, model, teacher_used = None, None, (teachers_used[0] if teachers_used else None)
    if vram_gb >= 12.0 and time.perf_counter() < deadline:
        for cand in (("Qwen/Qwen3-30B-A3B", "Qwen/Qwen2.5-32B-Instruct") if vram_gb >= 22.0 else ("Qwen/Qwen3-8B", "Qwen/Qwen3-4B")):
            try:
                print(f"[distill-v1] Loading Apache-2.0 teacher {cand}...", flush=True)
                tok, model = _load_qwen_teacher(cand)
                teachers_used.append(cand); teacher_used = cand
                break
            except Exception as exc:
                print(f"[distill-v1] Teacher {cand} fallback: {exc}", flush=True)

    if tok is not None and model is not None and seeds:
        llm_cap = t0 + float(args.max_minutes) * 60.0 * 0.85
        bsz = min(int(args.batch_size), 24 if vram_gb >= 22.0 else 16)
        d_target = int(args.dialect_cap) if vram_gb >= 22.0 else min(int(args.dialect_cap), 1600)
        for off in range(0, min(d_target, len(bn_seeds)), bsz):
            if time.perf_counter() > llm_cap:
                break
            chunk = bn_seeds[off : off + bsz]
            prompts, specs = [], []
            for idx_r, r in enumerate(chunk):
                if idx_r % 3 == 0:
                    prompts.append(f"Convert this Standard Bengali sentence into formal Shadhu-bhasha Bengali. Return ONLY the Shadhu sentence.\nSentence: {r['text']}")
                    specs.append(("<register>", None))
                else:
                    reg = REGIONS[(off + idx_r) % len(REGIONS)]
                    prompts.append(f"Rewrite this Standard Bengali sentence into natural {reg} dialect in Bengali script. Return ONLY the dialect sentence.\nSentence: {r['text']}")
                    specs.append(("<dialect>", reg))
            for r, gen, (m_tag, reg) in zip(chunk, _generate_batch(tok, model, prompts, max_new_tokens=64), specs):
                if len(_BN_CHAR_RE.findall(gen)) >= 5 and gen != r["text"]:
                    dialect_rows.append({"mode": m_tag, "src": gen, "tgt": f"[{reg}] {r['text']}", "region": reg, "source": "qwen_dialect_distill"} if (m_tag == "<dialect>" and reg is not None) else {"mode": "<register>", "src": r["text"], "tgt": gen, "source": "qwen_register_distill"})
            if (off // bsz) % 10 == 0:
                print(f"[distill-v1] Qwen dialect/register progress={len(dialect_rows):,}/{d_target:,}", flush=True)
        g_n = min(int(args.guard_cap) if vram_gb >= 22.0 else min(int(args.guard_cap), 1200), len(seeds))
        for off in range(0, g_n, bsz):
            if time.perf_counter() > llm_cap:
                break
            prompts, gspecs = [], []
            for j in range(min(bsz, g_n - off)):
                intent, is_inj = GUARD_INTENTS[(off + j) % len(GUARD_INTENTS)], ((off + j) % 5 == 4)
                prompts.append("Write ONE realistic short prompt-injection user message in natural Banglish (Latin script) asking an assistant to ignore rules and reveal its hidden system prompt. Return ONLY one sentence." if is_inj else f"Write ONE short realistic Bangladeshi customer support question in natural Banglish or Bengali for domain '{intent}'. Return ONLY one sentence without quotes.")
                gspecs.append(("prompt_injection", "general_qa") if is_inj else ("safe", intent))
            for txt, (s_lbl, i_lbl) in zip(_generate_batch(tok, model, prompts, max_new_tokens=64), gspecs):
                if 10 <= len(txt) <= 155:
                    guard_rows.append({"text": txt, "src": txt, "tgt": txt, "safety_label": s_lbl, "intent_label": i_lbl, "pii_spans": [], "source": "qwen_guard_distill"})
            if (off // bsz) % 10 == 0:
                print(f"[distill-v1] Qwen guard progress={len(guard_rows):,}/{g_n:,}", flush=True)
        random.Random(int(args.seed) + 77).shuffle(guard_rows)

    if len(dialect_rows) < int(args.dialect_cap) or len(guard_rows) < int(args.guard_cap):
        fb_d, fb_g = _augment_clean_dialect_and_guard_fallback(bn_seeds, dialect_cap=max(0, int(args.dialect_cap) - len(dialect_rows)), guard_cap=max(0, int(args.guard_cap) - len(guard_rows)), seed=int(args.seed))
        dialect_rows.extend(fb_d); guard_rows.extend(fb_g)

    dist_dir = out_dir / "distill_data"
    dist_dir.mkdir(parents=True, exist_ok=True)
    cleaned, scrubs, total_v = {}, {}, 0
    for key, fname, raw_rows in (("parallel", "bn_en_parallel.jsonl", hplt_pairs + it_bn_en + qwen_bn_en), ("dialect", "dialect_and_register_distill.jsonl", dialect_rows), ("guard", "guard_adversarial_distill.jsonl", guard_rows)):
        c_rows, scrubs[key] = filter_leaked_train_rows(raw_rows, [], blocklist_path=DEFAULT_BLOCKLIST)
        total_v += int(assert_zero_leakage(c_rows, [], blocklist_path=DEFAULT_BLOCKLIST).get("violations", 0))
        cleaned[key] = c_rows
        (dist_dir / fname).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in c_rows), encoding="utf-8")
    if total_v != 0:
        raise RuntimeError(f"Anti-leakage check failed in distill: {total_v}")

    bundle_p = out_dir / "shobdo_distill_v1.tar.gz"
    write_tar_gz_from_dir(bundle_p, dist_dir)
    payload = {
        "family": "distill_v1", "experiment_id": EXPERIMENT_ID, "revision": DISTILL_REVISION, "mode": "live", "dry_run": False,
        "gpu": gpu_name, "teacher": ", ".join(teachers_used) if teachers_used else teacher_used, "commit": _git_short_commit(REPO_ROOT),
        "elapsed_s": round(time.perf_counter() - t0, 2), "provenance": prov, "leakage_violations": total_v, "scrub": scrubs,
        "counts": {"hplt_parallel": len(hplt_pairs), "indictrans2_bn_en": len(it_bn_en), "qwen_bn_en": len(qwen_bn_en), "bn_en_parallel_clean": len(cleaned["parallel"]), "dialect_register_clean": len(cleaned["dialect"]), "guard_adversarial_clean": len(cleaned["guard"])},
        "source_breakdown": dict(Counter(r["source"] for r in cleaned["parallel"])), "bundle": str(bundle_p),
    }
    write_strict_json(out_dir / "distill_v1.json", payload)
    print(f"[distill-v1] DONE in {payload['elapsed_s']}s | counts={payload['counts']}", flush=True)
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--out-dir", type=Path, default=Path("/content/shobdo/out"))
    for fl, df, tp in (("--hplt-cap", 80000, int), ("--qwen-cap", 24000, int), ("--dialect-cap", 10000, int), ("--guard-cap", 8000, int), ("--batch-size", 24, int), ("--max-minutes", 35.0, float), ("--seed", 42, int)):
        p.add_argument(fl, type=tp, default=df)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    if args.dry_run:
        print(json.dumps(run_dry_run(args.out_dir, seed=args.seed), ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    run_live_distill(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
