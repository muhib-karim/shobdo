#!/usr/bin/env python3
"""Shobdo-GER-v4: Clean-room Qwen/Qwen3-0.6B Bangla ASR Generative Error Corrector (LoRA)."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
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

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE_MODEL = "Qwen/Qwen3-0.6B"
DEFAULT_HF_REPO = "muhib-karim/shobdo-v3-rescorer"
DEFAULT_HF_SUBDIR = "ger_qwen3_06b"
DEFAULT_CORPUS_REPO = "muhib-karim/shobdo-v3-asr-corpus"
DEFAULT_GEC_REPO = "nahid-hub/BanglaGEC"
DEFAULT_PR_REPO = "mehedihasanbijoy/BanglaPRCorpus"

_BANGLA_RE = re.compile(r"[\u0980-\u09ff]")
_PUNCT_WS_RE = re.compile(r"[।,;:!?\"'()\[\]{}<>|/\\_=+*#@~`]+")
_MULTI_WS_RE = re.compile(r"\s+")

_CHAR_CONFUSIONS: tuple[tuple[str, str], ...] = (
    ("ড়", "র"),
    ("র", "ড়"),
    ("ঢ়", "ঢ"),
    ("ঢ", "ঢ়"),
    ("য়", "য"),
    ("য", "য়"),
    ("শ", "স"),
    ("ষ", "শ"),
    ("স", "শ"),
    ("ি", "ী"),
    ("ী", "ি"),
    ("ু", "ূ"),
    ("ূ", "ু"),
    ("ন", "ণ"),
    ("ণ", "ন"),
    ("ঁ", ""),
)


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _hf_write_token() -> str | None:
    for env_k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        tok = (os.environ.get(env_k) or "").strip()
        if tok:
            return tok
    for fp in (
        os.environ.get("SHOBDO_HF_TOKEN_FILE", ""),
        str(Path.home() / ".cache" / "huggingface" / "token"),
        "/home/ubuntu/.cache/huggingface/token",
    ):
        try:
            if fp and Path(fp).is_file():
                tok = Path(fp).read_text(encoding="utf-8").strip()
                if tok:
                    return tok
        except OSError:
            continue
    return None


def _normalize_bn(text: str) -> str:
    s = unicodedata.normalize("NFC", str(text or ""))
    s = s.replace("\u200c", "").replace("\u200d", "").replace("\ufeff", "")
    s = _PUNCT_WS_RE.sub(" ", s)
    return _MULTI_WS_RE.sub(" ", s).strip()


def _levenshtein(seq_a: Any, seq_b: Any) -> int:
    la, lb = len(seq_a), len(seq_b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    if la < lb:
        seq_a, seq_b = seq_b, seq_a
        la, lb = lb, la
    prev = list(range(lb + 1))
    for i, ca in enumerate(seq_a, start=1):
        cur = [i] + [0] * lb
        for j, cb in enumerate(seq_b, start=1):
            cost = 0 if ca == cb else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[lb]


def _wer_pct(refs: list[str], hyps: list[str]) -> float:
    total_ref = 0
    total_ed = 0
    for r_raw, h_raw in zip(refs, hyps):
        rw = _normalize_bn(r_raw).split()
        hw = _normalize_bn(h_raw).split()
        if not rw:
            continue
        total_ref += len(rw)
        total_ed += _levenshtein(rw, hw)
    if total_ref == 0:
        return 0.0
    return round(100.0 * total_ed / total_ref, 2)


def synthesize_bangla_asr_corruptions(text: str, rng: random.Random) -> str:
    """Apply deterministic Bangla ASR-like orthography, nukta, diacritic, and boundary corruptions."""
    clean = _normalize_bn(text)
    if not clean:
        return clean

    out = clean
    candidates = [(src, dst) for src, dst in _CHAR_CONFUSIONS if src in out]
    if candidates:
        n_edits = 1 if len(clean) < 18 else min(3, rng.randint(1, 2 + (1 if len(clean) > 45 else 0)))
        for _ in range(n_edits):
            live = [(src, dst) for src, dst in _CHAR_CONFUSIONS if src in out]
            if not live:
                break
            src, dst = rng.choice(live)
            hits = [m.start() for m in re.finditer(re.escape(src), out)]
            if not hits:
                continue
            pos = rng.choice(hits)
            out = out[:pos] + dst + out[pos + len(src):]

    words = out.split()
    if len(words) >= 3 and rng.random() < 0.25:
        idx = rng.randrange(0, len(words) - 1)
        if len(words[idx]) + len(words[idx + 1]) <= 14:
            words[idx : idx + 2] = [words[idx] + words[idx + 1]]
    elif len(words) >= 1 and rng.random() < 0.20:
        long_idxs = [i for i, w in enumerate(words) if len(w) >= 6]
        if long_idxs:
            idx = rng.choice(long_idxs)
            w = words[idx]
            cut = rng.randint(2, len(w) - 2)
            words[idx : idx + 1] = [w[:cut], w[cut:]]

    corrupted = _MULTI_WS_RE.sub(" ", " ".join(words)).strip()
    return corrupted if corrupted else clean


def format_ger_prompt(noisy_text: str) -> str:
    """Format compact Bangla generative error-correction prompt."""
    clean = _normalize_bn(noisy_text)
    return f"সঠিক বাংলা বানান ও শব্দ সংশোধন করো:\nইনপুট: {clean}\nসঠিক: "


def apply_ger_guard(
    raw_hyp: str,
    ger_hyp: str,
    *,
    max_char_edit_ratio: float = 0.28,
    min_len_ratio: float = 0.65,
    max_len_ratio: float = 1.40,
) -> tuple[str, bool]:
    """Reject LLM hallucinations, truncations, or non-Bangla drift; otherwise accept correction."""
    raw_c = _normalize_bn(raw_hyp)
    ger_c = _normalize_bn(ger_hyp)
    if not raw_c:
        return raw_c, False
    if not ger_c:
        return raw_c, False
    if ger_c == raw_c:
        return raw_c, True
    if _BANGLA_RE.search(raw_c) is not None and _BANGLA_RE.search(ger_c) is None:
        return raw_c, False

    raw_len = max(1, len(raw_c))
    len_ratio = len(ger_c) / raw_len
    if len_ratio < min_len_ratio or len_ratio > max_len_ratio:
        return raw_c, False

    raw_w = max(1, len(raw_c.split()))
    ger_w = len(ger_c.split())
    word_ratio = ger_w / raw_w
    if word_ratio < min_len_ratio or word_ratio > max_len_ratio:
        return raw_c, False

    char_ed = _levenshtein(raw_c, ger_c)
    if (char_ed / raw_len) > max_char_edit_ratio:
        return raw_c, False

    return ger_c, True


def _write_json_strict(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")


def _ensure_deps() -> None:
    pkgs = ["peft", "transformers", "accelerate", "jiwer", "pyarrow", "huggingface_hub"]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=False)


def _hf_call_retry(fn, *args: Any, max_attempts: int = 6, label: str = "hf", **kwargs: Any):
    for attempt in range(1, max_attempts + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            msg = f"{type(exc).__name__} {exc}".lower()
            retryable = any(tok in msg for tok in ("429", "too many", "timed out", "connection", "502", "503", "504"))
            if attempt >= max_attempts or not retryable:
                raise
            delay = min(60.0, float(5 * (2 ** (attempt - 1))))
            print(f"[ger-v4] HF {label} retry {attempt}/{max_attempts} in {delay:.0f}s: {type(exc).__name__}", flush=True)
            time.sleep(delay)
    raise RuntimeError(f"Unreachable HF retry state for {label}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hf-repo", default=DEFAULT_HF_REPO)
    p.add_argument("--hf-subdir", default=DEFAULT_HF_SUBDIR)
    p.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    p.add_argument("--corpus-repo", default=DEFAULT_CORPUS_REPO)
    p.add_argument("--out-dir", type=Path, default=Path("/content/v3_out"))
    p.add_argument("--work-dir", type=Path, default=Path("/content/v4_ger_work"))
    p.add_argument("--max-steps", type=int, default=3500)
    p.add_argument("--max-minutes", type=float, default=180.0)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--max-gec-rows", type=int, default=120000)
    p.add_argument("--real-nbest-file", default="ger_real_nbest.parquet", help="Optional real ASR harvest parquet in --hf-repo.")
    p.add_argument("--max-real-nbest", type=int, default=80000)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--no-hf-upload", action="store_true")
    return p


def _run_dry_run(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    rng = random.Random(20261219)
    sample_refs = [
        "আমি আজ বাড়ি যাচ্ছি",
        "চাঁদের আলোয় নদীর জল চিকচিক করে",
        "রোগীকে প্রতিদিন সকালে একটি ট্যাবলেট দিন",
        "বাংলাদেশের গ্রামাঞ্চলে বর্ষাকাল খুবই সুন্দর",
    ]
    raw_hyps = [synthesize_bangla_asr_corruptions(s, rng) for s in sample_refs]
    raw_wer = _wer_pct(sample_refs, raw_hyps)
    guarded = [apply_ger_guard(rh, ref) for rh, ref in zip(raw_hyps, sample_refs)]
    ger_hyps = [g[0] for g in guarded]
    accepted = sum(1 for g in guarded if g[1])
    ger_wer = _wer_pct(sample_refs, ger_hyps)
    payload = {
        "track": "asr_ger",
        "dry_run": True,
        "base_model": args.base_model,
        "hf_repo": args.hf_repo,
        "hf_subdir": args.hf_subdir,
        "step": 0,
        "raw_wer_pct": raw_wer,
        "ger_wer_pct": ger_wer,
        "ger_wer_reduction_pp": round(raw_wer - ger_wer, 2),
        "ger_composite_wer_pct": ger_wer,
        "guard_accept_rate": round(accepted / max(1, len(guarded)), 4),
        "n_eval": len(sample_refs),
        "generated_at_utc": _now_utc(),
    }
    _write_json_strict(out_dir / "eval_metrics.json", payload)
    print(f"[ger-v4] Dry-run OK -> {out_dir / 'eval_metrics.json'} (raw={raw_wer:.2f}% ger={ger_wer:.2f}%)", flush=True)
    return 0


def _collect_datasets(
    *,
    api: Any,
    corpus_repo: str,
    raw_dir: Path,
    max_gec_rows: int,
    hf_tok: str | None,
    hf_repo: str = "",
    real_nbest_file: str = "",
    max_real_nbest: int = 80000,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    raw_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261219)
    held_texts: set[str] = set()
    eval_pairs: list[tuple[str, str]] = []

    cfiles = sorted(_hf_call_retry(api.list_repo_files, corpus_repo, repo_type="dataset", label=f"list {corpus_repo}"))
    eval_files = [f for f in cfiles if f.startswith("eval/") and f.endswith(".parquet")]
    for rel in eval_files:
        ep = Path(_hf_call_retry(hf_hub_download, repo_id=corpus_repo, filename=rel, repo_type="dataset", token=hf_tok, local_dir=str(raw_dir), label=rel))
        tbl = pq.read_table(ep, columns=["text", "norm"])
        for row in tbl.to_pylist():
            gold = _normalize_bn(str(row.get("norm") or row.get("text") or ""))
            if not gold or len(gold) < 4:
                continue
            held_texts.add(gold)
            noisy = synthesize_bangla_asr_corruptions(gold, rng)
            if noisy and noisy != gold and len(eval_pairs) < 500:
                eval_pairs.append((noisy, gold))
        del tbl
        ep.unlink(missing_ok=True)

    print(f"[ger-v4] Locked eval leak-guard={len(held_texts)} eval_pairs={len(eval_pairs)}", flush=True)

    train_pairs: list[tuple[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()

    def _add_train(noisy_s: str, clean_s: str, *, allow_identity: bool = False) -> bool:
        n_c = _normalize_bn(noisy_s)
        g_c = _normalize_bn(clean_s)
        if not n_c or not g_c or len(g_c) < 5 or len(g_c) > 260:
            return False
        if _BANGLA_RE.search(g_c) is None or g_c in held_texts or n_c in held_texts:
            return False
        if not allow_identity and n_c == g_c:
            return False
        if not allow_identity:
            ratio = _levenshtein(n_c, g_c) / max(1, len(g_c))
            if ratio <= 0.0 or ratio > 0.35:
                return False
        key = (n_c, g_c)
        if key in seen_pairs:
            return False
        seen_pairs.add(key)
        train_pairs.append(key)
        return True

    # 0. Real ASR harvested error pairs (prioritized before synthetic corruptions)
    real_added = 0
    if hf_repo and real_nbest_file and max_real_nbest > 0:
        rp_nb: Path | None = None
        try:
            rp_nb = Path(_hf_call_retry(hf_hub_download, repo_id=hf_repo, filename=real_nbest_file, repo_type="model", token=hf_tok, local_dir=str(raw_dir), label=real_nbest_file))
            rtbl = pq.read_table(rp_nb, columns=["raw_hyp", "gold"])
            for raw_h, gold_s in zip(rtbl.column("raw_hyp").to_pylist(), rtbl.column("gold").to_pylist()):
                if real_added >= max_real_nbest:
                    break
                n_s = str(raw_h or "")
                g_s = str(gold_s or "")
                if _add_train(n_s, g_s, allow_identity=(_normalize_bn(n_s) == _normalize_bn(g_s))):
                    real_added += 1
            del rtbl
        except Exception as exc_rn:
            print(f"[ger-v4] Real ASR harvest ({real_nbest_file}) skipped: {exc_rn}", flush=True)
        finally:
            if rp_nb is not None:
                rp_nb.unlink(missing_ok=True)
    print(f"[ger-v4] Real ASR harvest pairs added={real_added}", flush=True)

    # 1. nahid-hub/BanglaGEC train.csv
    gec_added = 0
    try:
        gp = Path(_hf_call_retry(hf_hub_download, repo_id=DEFAULT_GEC_REPO, filename="train.csv", repo_type="dataset", token=hf_tok, local_dir=str(raw_dir), label="BanglaGEC"))
        with gp.open("r", encoding="utf-8", errors="replace") as fh:
            for row in csv.DictReader(fh):
                if gec_added >= max_gec_rows:
                    break
                src_s = row.get("source") or row.get("input") or row.get("incorrect") or row.get("noisy") or ""
                tgt_s = row.get("target") or row.get("correct") or row.get("output") or row.get("sentence") or ""
                if _add_train(src_s, tgt_s):
                    gec_added += 1
        gp.unlink(missing_ok=True)
    except Exception as exc:
        print(f"[ger-v4] BanglaGEC warning: {exc}", flush=True)
    print(f"[ger-v4] BanglaGEC added={gec_added}", flush=True)

    # 2. mehedihasanbijoy/BanglaPRCorpus (clean Bengali identity + synthetic ASR noise)
    pr_added = 0
    pr_cap = min(20000, max(5000, max_gec_rows // 4))
    try:
        pp = Path(_hf_call_retry(hf_hub_download, repo_id=DEFAULT_PR_REPO, filename="train.csv", repo_type="dataset", token=hf_tok, local_dir=str(raw_dir), label="BanglaPRCorpus"))
        with pp.open("r", encoding="utf-8", errors="replace") as fh:
            for row in csv.DictReader(fh):
                if pr_added >= pr_cap:
                    break
                txt = row.get("sentence") or row.get("target") or row.get("text") or ""
                if not txt:
                    continue
                if rng.random() < 0.18:
                    if _add_train(txt, txt, allow_identity=True):
                        pr_added += 1
                else:
                    if _add_train(synthesize_bangla_asr_corruptions(txt, rng), txt):
                        pr_added += 1
        pp.unlink(missing_ok=True)
    except Exception as exc:
        print(f"[ger-v4] BanglaPRCorpus warning: {exc}", flush=True)
    print(f"[ger-v4] BanglaPRCorpus added={pr_added}", flush=True)

    # 3. Packed ASR corpus train transcripts (exact acoustic-domain vocabulary & dialects)
    asr_added = 0
    asr_cap = min(60000, max(10000, max_gec_rows // 2))
    train_files = [f for f in cfiles if f.startswith("train/") and f.endswith(".parquet")]
    for rel in train_files:
        if asr_added >= asr_cap:
            break
        tp = Path(_hf_call_retry(hf_hub_download, repo_id=corpus_repo, filename=rel, repo_type="dataset", token=hf_tok, local_dir=str(raw_dir), label=rel))
        tbl = pq.read_table(tp, columns=["text"])
        for t in tbl.column("text").to_pylist():
            if asr_added >= asr_cap:
                break
            s = str(t or "")
            if rng.random() < 0.15:
                if _add_train(s, s, allow_identity=True):
                    asr_added += 1
            else:
                if _add_train(synthesize_bangla_asr_corruptions(s, rng), s):
                    asr_added += 1
        del tbl
        tp.unlink(missing_ok=True)
    print(f"[ger-v4] ASR corpus transcript pairs added={asr_added} total_train={len(train_pairs)}", flush=True)

    rng.shuffle(train_pairs)
    return train_pairs, eval_pairs


def _evaluate_ger(model: Any, tokenizer: Any, eval_pairs: list[tuple[str, str]], device: str, dtype: Any, batch_size: int = 16) -> dict[str, Any]:
    import torch

    model.eval()
    refs = [g for _, g in eval_pairs]
    raw_hyps = [n for n, _ in eval_pairs]
    ger_hyps: list[str] = []
    accepted = 0
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        for i in range(0, len(eval_pairs), batch_size):
            batch_raw = raw_hyps[i : i + batch_size]
            prompts = [format_ger_prompt(r) for r in batch_raw]
            enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=256)
            enc = {k: v.to(device) for k, v in enc.items()}
            prompt_len = int(enc["input_ids"].shape[1])
            with torch.inference_mode():
                gen = model.generate(
                    **enc,
                    max_new_tokens=160,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            preds = tokenizer.batch_decode(gen[:, prompt_len:], skip_special_tokens=True)
            for rh, pr in zip(batch_raw, preds):
                pr_line = pr.splitlines()[0].strip() if pr.strip() else ""
                out_t, ok = apply_ger_guard(rh, pr_line)
                ger_hyps.append(out_t)
                if ok:
                    accepted += 1
    finally:
        tokenizer.padding_side = orig_padding_side

    raw_wer = _wer_pct(refs, raw_hyps)
    ger_wer = _wer_pct(refs, ger_hyps)
    return {
        "raw_wer_pct": raw_wer,
        "ger_wer_pct": ger_wer,
        "ger_wer_reduction_pp": round(raw_wer - ger_wer, 2),
        "ger_composite_wer_pct": ger_wer,
        "guard_accept_rate": round(accepted / max(1, len(eval_pairs)), 4),
        "n_eval": len(eval_pairs),
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        return _run_dry_run(args)

    _ensure_deps()
    import torch
    from huggingface_hub import HfApi
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    t_start = time.monotonic()
    hf_tok = _hf_write_token()
    api = HfApi(token=hf_tok)
    if not args.no_hf_upload:
        api.create_repo(args.hf_repo, repo_type="model", private=False, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = bool(device == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8)
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device == "cuda" else torch.float32)
    vram_gb = float(torch.cuda.get_device_properties(0).total_memory / 1e9) if device == "cuda" else 0.0
    train_bs = 16 if vram_gb >= 38.0 else (8 if vram_gb >= 20.0 else 4)
    grad_accum = max(1, 32 // train_bs)
    eval_bs = 24 if vram_gb >= 38.0 else 12
    print(f"[ger-v4] device={device} vram={vram_gb:.1f}GB dtype={dtype} bs={train_bs} grad_accum={grad_accum}", flush=True)

    work_dir = Path(args.work_dir)
    raw_dir = work_dir / "_raw"
    ckpt_dir = work_dir / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_pairs, eval_pairs = _collect_datasets(
        api=api,
        corpus_repo=args.corpus_repo,
        raw_dir=raw_dir,
        max_gec_rows=int(args.max_gec_rows),
        hf_tok=hf_tok,
        hf_repo=str(args.hf_repo or ""),
        real_nbest_file=str(args.real_nbest_file or ""),
        max_real_nbest=int(args.max_real_nbest),
    )
    if len(train_pairs) < 500 or not eval_pairs:
        raise RuntimeError(f"Insufficient GER dataset pairs: train={len(train_pairs)} eval={len(eval_pairs)}")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, token=hf_tok)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=dtype, token=hf_tok)
    lcfg = LoraConfig(
        r=int(args.lora_r),
        lora_alpha=int(args.lora_r) * 2,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lcfg).to(device)
    model.config.use_cache = False

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=float(args.lr), weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=min(100, max(20, int(args.max_steps) // 15)), num_training_steps=int(args.max_steps))
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and dtype == torch.float16))

    subdir = str(args.hf_subdir or "").strip("/")
    best_wer = 999.0
    history: list[dict[str, Any]] = []
    rng = random.Random(20261219)
    eos_tok = tokenizer.eos_token or ""

    def _save_and_upload(step: int, ev: dict[str, Any], *, upload_weights: bool) -> None:
        payload = {
            "track": "asr_ger",
            "dry_run": False,
            "base_model": args.base_model,
            "hf_repo": args.hf_repo,
            "hf_subdir": subdir,
            "lora_r": int(args.lora_r),
            "step": step,
            **ev,
            "history": history,
            "generated_at_utc": _now_utc(),
        }
        _write_json_strict(out_dir / "eval_metrics.json", payload)
        if args.no_hf_upload:
            return
        if upload_weights:
            save_d = ckpt_dir / "latest"
            shutil.rmtree(save_d, ignore_errors=True)
            save_d.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(save_d))
            tokenizer.save_pretrained(str(save_d))
            _write_json_strict(save_d / "eval_metrics.json", payload)
            kw: dict[str, Any] = {
                "folder_path": str(save_d),
                "repo_id": args.hf_repo,
                "commit_message": f"shobdo-ger-v4 step {step} (wer={ev['ger_wer_pct']:.2f}%)",
            }
            if subdir:
                kw["path_in_repo"] = subdir
            _hf_call_retry(api.upload_folder, label=f"upload {args.hf_repo}", **kw)
            print(f"[ger-v4] Pushed best adapter + metrics to {args.hf_repo}/{subdir} at step={step}", flush=True)
        else:
            mpath = f"{subdir}/eval_metrics.json" if subdir else "eval_metrics.json"
            _hf_call_retry(
                api.upload_file,
                path_or_fileobj=str(out_dir / "eval_metrics.json"),
                path_in_repo=mpath,
                repo_id=args.hf_repo,
                commit_message=f"shobdo-ger-v4 step {step} metrics",
                label=mpath,
            )

    ev0 = _evaluate_ger(model, tokenizer, eval_pairs, device, dtype, batch_size=eval_bs)
    best_wer = float(ev0["ger_wer_pct"])
    history.append({"step": 0, "elapsed_s": round(time.monotonic() - t_start, 1), **ev0})
    print(f"[ger-v4] STEP 0 BASELINE: {json.dumps(ev0, allow_nan=False)}", flush=True)
    _save_and_upload(0, ev0, upload_weights=False)

    step = 0
    cursor = 0
    running_loss = 0.0
    loss_n = 0
    model.train()

    while step < int(args.max_steps) and ((time.monotonic() - t_start) / 60.0) < float(args.max_minutes):
        optimizer.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            if cursor + train_bs > len(train_pairs):
                rng.shuffle(train_pairs)
                cursor = 0
            batch = train_pairs[cursor : cursor + train_bs]
            cursor += train_bs
            prompts = [format_ger_prompt(n) for n, _ in batch]
            full_texts = [format_ger_prompt(n) + g + eos_tok for n, g in batch]
            p_enc = tokenizer(prompts, add_special_tokens=True, truncation=True, max_length=256)
            f_enc = tokenizer(full_texts, return_tensors="pt", padding=True, truncation=True, max_length=320)
            input_ids = f_enc["input_ids"].to(device)
            attn_mask = f_enc["attention_mask"].to(device)
            labels = input_ids.clone()
            labels[attn_mask == 0] = -100
            for bi, p_ids in enumerate(p_enc["input_ids"]):
                plen = min(len(p_ids), int(labels.shape[1]))
                labels[bi, :plen] = -100
            with torch.amp.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
                out = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
                loss = out.loss / float(grad_accum)
            if not torch.isfinite(loss):
                continue
            scaler.scale(loss).backward()
            running_loss += float(loss.item()) * float(grad_accum)
            loss_n += 1

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        sched.step()
        step += 1

        if step % 50 == 0:
            avg_l = running_loss / max(1, loss_n)
            running_loss = 0.0
            loss_n = 0
            print(f"[ger-v4] step={step}/{args.max_steps} loss={avg_l:.4f} lr={sched.get_last_lr()[0]:.2e} elapsed={time.monotonic()-t_start:.0f}s", flush=True)

        is_final = step >= int(args.max_steps) or ((time.monotonic() - t_start) / 60.0) >= float(args.max_minutes)
        if step % int(args.eval_every) == 0 or is_final:
            ev = _evaluate_ger(model, tokenizer, eval_pairs, device, dtype, batch_size=eval_bs)
            history.append({"step": step, "elapsed_s": round(time.monotonic() - t_start, 1), **ev})
            print(f"[ger-v4] EVAL step={step}: {json.dumps(ev, allow_nan=False)}", flush=True)
            improved = float(ev["ger_wer_pct"]) <= best_wer
            if improved:
                best_wer = float(ev["ger_wer_pct"])
            _save_and_upload(step, ev, upload_weights=improved)
            model.train()

    print(f"[ger-v4] DONE step={step} best_wer={best_wer:.2f}%", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
