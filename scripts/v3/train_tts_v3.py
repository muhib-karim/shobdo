#!/usr/bin/env python3
"""Shobdo-TTS-v3: Qwen3-TTS Bangla + Bilingual Voice Cloning Training & Round-Trip Eval."""

from __future__ import annotations

import argparse
from functools import partial
import gc
import io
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

from shobdo_norm import normalize_text
from shobdo_v3.pharma_bd import schedule_to_spoken_bangla


def _hf_write_token() -> str | None:
    for fp in (os.environ.get("SHOBDO_HF_TOKEN_FILE", ""), str(Path.home() / ".cache" / "huggingface" / "token")):
        if fp and Path(fp).is_file():
            tok = Path(fp).read_text(encoding="utf-8").strip()
            if tok:
                return tok
    return os.environ.get("HF_TOKEN") or None


def _ensure_deps() -> Path:
    subprocess.run(["bash", "-lc", "apt-get update -qq && apt-get install -y -qq sox libsox-fmt-all ffmpeg git"], check=False)
    qwen_dir = Path("/content/Qwen3-TTS")
    if not qwen_dir.is_dir():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/QwenLM/Qwen3-TTS.git", str(qwen_dir)], check=True)
    pkgs = ["transformers==4.57.3", "accelerate==1.12.0", "peft", "bitsandbytes", "soundfile", "librosa", "pyarrow", "huggingface_hub", "jiwer", "einops", "sox", "safetensors", "onnxruntime"]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(qwen_dir)], check=True)
    import importlib
    for p_str in (str(qwen_dir), str(qwen_dir / "finetuning")):
        if p_str not in sys.path:
            sys.path.insert(0, p_str)
    prev_pp = os.environ.get("PYTHONPATH", "")
    os.environ["PYTHONPATH"] = f"{qwen_dir}:{qwen_dir / 'finetuning'}" + (f":{prev_pp}" if prev_pp else "")
    importlib.invalidate_caches()
    return qwen_dir


def _decode_24k(raw_bytes: bytes, min_sec: float = 1.2, max_sec: float = 12.0):
    import librosa
    import numpy as np
    import soundfile as sf

    try:
        arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
    except Exception:
        try:
            arr, sr = librosa.load(io.BytesIO(raw_bytes), sr=24000, mono=True)
        except Exception:
            return None, 0.0
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if sr != 24000 and len(arr) > 0:
        arr = librosa.resample(arr, orig_sr=sr, target_sr=24000)
    dur = len(arr) / 24000.0
    if dur < min_sec or dur > max_sec:
        return None, 0.0
    rms = float(np.sqrt(np.mean(arr ** 2)))
    if rms < 0.008:
        return None, 0.0
    peak = float(np.max(np.abs(arr)))
    if peak > 0:
        arr = (arr / peak * 0.89).astype(np.float32)
    return arr, dur


def _infer_speaker_key(row: dict[str, Any], prefix: str, uid: int) -> str:
    spk_raw = str(row.get("speaker_id") or row.get("speaker") or "").strip()
    if spk_raw:
        return f"{prefix}_{spk_raw}"
    fp_raw = str(row.get("file_path") or row.get("path") or "").strip()
    if "/" in fp_raw:
        parts = fp_raw.rsplit("/", 2)
        if len(parts) >= 2 and parts[-2]:
            return f"{prefix}_{parts[-2]}"
    stem = Path(fp_raw).stem if fp_raw else ""
    if "_" in stem:
        return f"{prefix}_{stem.split('_')[0]}"
    return f"{prefix}_solo_{uid}"


def _extract_eval_refs(cache_dir: Path, *, max_refs: int = 2) -> tuple[list[dict[str, str]], set[str]]:
    """Extract clean held-out BD reference clips from SUBAK.KO test split (never used in training)."""
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import HfApi, hf_hub_download

    ref_dir = cache_dir / "refs"
    raw_dir = cache_dir / "_raw"
    ref_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    sub_files = sorted(f for f in api.list_repo_files("SUST-CSE-Speech/SUBAK.KO", repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet"))
    eval_refs: list[dict[str, str]] = []
    held_norms: set[str] = set()
    test_p = Path(hf_hub_download("SUST-CSE-Speech/SUBAK.KO", [f for f in sub_files if "/test-" in f][0], repo_type="dataset", local_dir=str(raw_dir)))
    tbl = pq.read_table(test_p)
    for row in tbl.to_pylist():
        txt = normalize_text(str(row.get("transcription") or row.get("text") or ""))
        aud = row.get("audio")
        if txt and isinstance(aud, dict) and aud.get("bytes"):
            wav, _dur = _decode_24k(aud["bytes"], min_sec=3.2, max_sec=6.5)
            if wav is not None:
                rp = ref_dir / f"eval_bd_ref_{len(eval_refs)}.wav"
                sf.write(rp, wav, 24000, subtype="PCM_16")
                eval_refs.append({"path": str(rp), "ref_text": txt})
                held_norms.add(txt)
        if len(eval_refs) >= max_refs:
            break
    del tbl
    test_p.unlink(missing_ok=True)
    assert len(eval_refs) >= 1, "Failed to extract held-out BD reference audio"
    return eval_refs, held_norms


def build_tts_dataset(
    cache_dir: Path,
    *,
    qwen_dir: Path,
    max_subak: int = 1200,
    max_indictts: int = 400,
    max_subak_shards: int = 20,
) -> dict[str, Any]:
    import pyarrow as pa
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import HfApi, hf_hub_download

    codes_jsonl = cache_dir / "train_with_codes.jsonl"
    meta_json = cache_dir / "tts_meta.json"
    build_args = {
        "max_subak": int(max_subak),
        "max_indictts": int(max_indictts),
        "max_subak_shards": int(max_subak_shards),
    }
    if codes_jsonl.is_file() and meta_json.is_file():
        cached_meta = json.loads(meta_json.read_text(encoding="utf-8"))
        if cached_meta.get("build_args") == build_args:
            return cached_meta

    wav_dir = cache_dir / "wavs"
    raw_dir = cache_dir / "_raw"
    for d in (wav_dir, raw_dir):
        d.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    sub_files = sorted(f for f in api.list_repo_files("SUST-CSE-Speech/SUBAK.KO", repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet"))

    # 1. Extract 2 clean held-out BD reference speakers from SUBAK.KO test split (never in train)
    eval_refs, held_norms = _extract_eval_refs(cache_dir, max_refs=2)

    # 2. Extract training utterances from SUBAK.KO train shards + IndicTTS with per-speaker ref grouping
    rows_raw: list[dict[str, Any]] = []
    by_spk: dict[str, list[tuple[str, float]]] = {}
    uid = 0

    for rel in [f for f in sub_files if "/train-" in f][:max_subak_shards]:
        if len(rows_raw) >= max_subak:
            break
        lp = Path(hf_hub_download("SUST-CSE-Speech/SUBAK.KO", rel, repo_type="dataset", local_dir=str(raw_dir)))
        tbl = pq.read_table(lp)
        for row in tbl.to_pylist():
            if len(rows_raw) >= max_subak:
                break
            if "yt" in str(row.get("file_path") or "").lower():
                continue
            txt = normalize_text(str(row.get("transcription") or row.get("text") or ""))
            aud = row.get("audio")
            if len(txt) < 6 or txt in held_norms or not isinstance(aud, dict) or not aud.get("bytes"):
                continue
            wav, dur = _decode_24k(aud["bytes"])
            if wav is None:
                continue
            wp = wav_dir / f"bd_{uid:06d}.wav"
            spk_key = _infer_speaker_key(row, "bd", uid)
            uid += 1
            sf.write(wp, wav, 24000, subtype="PCM_16")
            by_spk.setdefault(spk_key, []).append((str(wp), dur))
            rows_raw.append({"audio": str(wp), "text": txt, "spk": spk_key})
        del tbl
        lp.unlink(missing_ok=True)
        pa.default_memory_pool().release_unused()
        gc.collect()
    print(f"[tts-v3] SUBAK.KO extracted: {len(rows_raw)} utts across {len(by_spk)} speaker keys", flush=True)

    ind_files = sorted(f for f in api.list_repo_files("SPRINGLab/IndicTTS_Bengali", repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet"))
    ind_added = 0
    for rel in ind_files:
        if ind_added >= max_indictts:
            break
        lp = Path(hf_hub_download("SPRINGLab/IndicTTS_Bengali", rel, repo_type="dataset", local_dir=str(raw_dir)))
        schema_names = set(pq.read_schema(lp).names)
        cols = ["text", "audio"] + [c for c in ("speaker_id", "speaker", "gender") if c in schema_names]
        tbl = pq.read_table(lp, columns=cols)
        for row in tbl.to_pylist():
            if ind_added >= max_indictts:
                break
            txt = normalize_text(str(row.get("text") or ""))
            aud = row.get("audio")
            if len(txt) < 6 or txt in held_norms or not isinstance(aud, dict) or not aud.get("bytes"):
                continue
            wav, dur = _decode_24k(aud["bytes"])
            if wav is None:
                continue
            wp = wav_dir / f"in_{uid:06d}.wav"
            spk_raw = str(row.get("speaker_id") or row.get("speaker") or row.get("gender") or "indictts")
            spk_key = f"in_{spk_raw}"
            uid += 1
            sf.write(wp, wav, 24000, subtype="PCM_16")
            by_spk.setdefault(spk_key, []).append((str(wp), dur))
            rows_raw.append({"audio": str(wp), "text": txt, "spk": spk_key})
            ind_added += 1
        del tbl
        lp.unlink(missing_ok=True)
        pa.default_memory_pool().release_unused()
        gc.collect()
    print(f"[tts-v3] IndicTTS extracted: {ind_added} (total={len(rows_raw)})", flush=True)

    # Assign same-speaker distinct ref_audio (preferring 2.5-8.0s clips) for genuine zero-shot cloning
    ref_rng = random.Random(20261217)
    raw_jsonl = cache_dir / "train_raw.jsonl"
    with raw_jsonl.open("w", encoding="utf-8") as fh:
        for r in rows_raw:
            pool = by_spk.get(r["spk"], [])
            others = [p for p, d in pool if p != r["audio"] and 2.5 <= d <= 8.0]
            if not others:
                others = [p for p, _ in pool if p != r["audio"]]
            ref_p = ref_rng.choice(others) if others else r["audio"]
            fh.write(json.dumps({"audio": r["audio"], "text": r["text"], "ref_audio": ref_p}, ensure_ascii=False) + "\n")

    print("[tts-v3] Encoding 12Hz audio codes via Qwen3-TTS-Tokenizer-12Hz...", flush=True)
    subprocess.run(
        [
            sys.executable,
            str(qwen_dir / "finetuning" / "prepare_data.py"),
            "--device", "cuda:0",
            "--tokenizer_model_path", "Qwen/Qwen3-TTS-Tokenizer-12Hz",
            "--input_jsonl", str(raw_jsonl),
            "--output_jsonl", str(codes_jsonl),
        ],
        check=True,
    )
    meta = {
        "num_samples": len(rows_raw),
        "eval_refs": eval_refs,
        "codes_jsonl": str(codes_jsonl),
        "build_args": build_args,
    }
    meta_json.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


_EVAL_PROMPTS: tuple[str, ...] = (
    "আমি বাংলায় কথা বলছি এবং এটি বাংলাদেশের মানুষের জন্য তৈরি কৃত্রিম কণ্ঠস্বর।",
    "আজ ঢাকায় হালকা বৃষ্টি হচ্ছে, তবে বিকেলে আবহাওয়া ভালো থাকবে।",
    "আপনার বিকাশ অ্যাকাউন্টের পাসওয়ার্ড কখনো কারও সাথে শেয়ার করবেন না।",
    normalize_text("৳১,২৫০ আগামী ২৬শে মার্চের মধ্যে পরিশোধ করতে হবে।"),
    schedule_to_spoken_bangla([
        {"brand": "Napa", "strength": "500mg", "dosage": "1+0+1", "timing": "খাওয়ার পর", "duration": "৫ দিন"},
        {"brand": "Sergel", "strength": "20mg", "dosage": "1+0+0", "timing": "খাওয়ার আগে", "duration": "১৪ দিন"},
    ]),
    "সিলেট ও চট্টগ্রামের আঞ্চলিক উচ্চারণ বুঝতে পারা এখন আরও সহজ হবে।",
)

_PUNCT_RE = re.compile(r"[।॥,.?!;:'\"`´‘’“”„‟«»()\[\]{}\-" + "\u2014" + r"–/\\]+")


def _clean_eval_text(s: str) -> str:
    return " ".join(_PUNCT_RE.sub(" ", unicodedata.normalize("NFC", s)).split()).strip()


def _load_dual_whisper():
    """Load Whisper-large-v3-turbo on CPU (float32) and optionally wrap with Shobdo-ASR-v3 LoRA."""
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    w_proc = WhisperProcessor.from_pretrained("openai/whisper-large-v3-turbo", language="bn", task="transcribe")
    w_base = WhisperForConditionalGeneration.from_pretrained(
        "openai/whisper-large-v3-turbo", torch_dtype=torch.float32
    ).to("cpu")
    w_base.generation_config.language = "bn"
    w_base.generation_config.task = "transcribe"
    w_base.generation_config.forced_decoder_ids = None

    has_shobdo_asr = False
    w_model = w_base
    try:
        from peft import PeftModel

        w_model = PeftModel.from_pretrained(w_base, "muhib-karim/shobdo-v3-asr", is_trainable=False).to(
            device="cpu", dtype=torch.float32
        )
        has_shobdo_asr = True
        print("[tts-v3] Loaded Shobdo-ASR-v3 adapter on CPU for dual round-trip eval", flush=True)
    except Exception as exc:
        print(f"[tts-v3] Shobdo-ASR-v3 adapter unavailable ({exc}); scoring with base Whisper only", flush=True)
    w_model.eval()
    return w_proc, w_model, has_shobdo_asr


def _score_wavs_with_whisper(
    gen_items: list[tuple[str, Any, int]],
    *,
    w_proc,
    w_model,
    has_shobdo_asr: bool = False,
) -> dict[str, Any]:
    import jiwer
    import librosa
    import torch

    w_dev = next(w_model.parameters()).device
    w_dtype = next(w_model.parameters()).dtype

    refs_t: list[str] = []
    hyps_base: list[str] = []
    hyps_asr: list[str] = []
    n_ok = 0

    for prompt, wav, sr in gen_items:
        refs_t.append(_clean_eval_text(prompt))
        if wav is None:
            hyps_base.append("<error>")
            if has_shobdo_asr:
                hyps_asr.append("<error>")
            continue
        n_ok += 1
        wav16 = librosa.resample(wav, orig_sr=sr, target_sr=16000) if sr != 16000 else wav
        feats = w_proc.feature_extractor(wav16, sampling_rate=16000, return_tensors="pt").input_features.to(
            device=w_dev, dtype=w_dtype
        )
        if has_shobdo_asr:
            with w_model.disable_adapter(), torch.inference_mode():
                g_base = w_model.generate(input_features=feats, language="bn", task="transcribe", max_new_tokens=440)
            with torch.inference_mode():
                g_asr = w_model.generate(input_features=feats, language="bn", task="transcribe", max_new_tokens=440)
            hyps_asr.append(_clean_eval_text(w_proc.batch_decode(g_asr, skip_special_tokens=True)[0]) or "<empty>")
        else:
            with torch.inference_mode():
                g_base = w_model.generate(input_features=feats, language="bn", task="transcribe", max_new_tokens=440)
        hyps_base.append(_clean_eval_text(w_proc.batch_decode(g_base, skip_special_tokens=True)[0]) or "<empty>")

    res: dict[str, Any] = {
        "roundtrip_wer_pct": round(float(jiwer.wer(refs_t, hyps_base)) * 100.0, 2),
        "roundtrip_cer_pct": round(float(jiwer.cer(refs_t, hyps_base)) * 100.0, 2),
        "n_samples": n_ok,
    }
    if has_shobdo_asr:
        res["shobdo_asr_wer_pct"] = round(float(jiwer.wer(refs_t, hyps_asr)) * 100.0, 2)
        res["shobdo_asr_cer_pct"] = round(float(jiwer.cer(refs_t, hyps_asr)) * 100.0, 2)
        res["pairs"] = [
            {"ref": r, "hyp": hb, "shobdo_asr_hyp": ha}
            for r, hb, ha in zip(refs_t, hyps_base, hyps_asr)
        ]
    else:
        res["pairs"] = [{"ref": r, "hyp": hb} for r, hb in zip(refs_t, hyps_base)]
    return res


def _generate_tts_samples(
    qwen3tts,
    eval_refs: list[dict[str, str]],
    sample_dir: Path,
    *,
    device: str,
    use_bf16: bool,
    max_new_tokens: int = 480,
) -> list[tuple[str, Any, int]]:
    import numpy as np
    import soundfile as sf
    import torch

    sample_dir.mkdir(parents=True, exist_ok=True)
    qwen3tts.model.eval()
    gen_items: list[tuple[str, Any, int]] = []
    # Always generate in bfloat16 when supported else float32 (never FP16) to avoid CUDA asserts on T4
    tts_autocast_dtype = torch.bfloat16 if use_bf16 else torch.float32
    for idx, prompt in enumerate(_EVAL_PROMPTS):
        ref = eval_refs[idx % len(eval_refs)]
        try:
            with torch.inference_mode(), torch.amp.autocast(
                "cuda", dtype=tts_autocast_dtype, enabled=(device == "cuda" and use_bf16)
            ):
                wavs, sr = qwen3tts.generate_voice_clone(
                    text=prompt,
                    language="Auto",
                    ref_audio=ref["path"],
                    x_vector_only_mode=True,
                    non_streaming_mode=True,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    repetition_penalty=1.08,
                )
            wav = np.asarray(wavs[0], dtype=np.float32)
            out_w = sample_dir / f"sample_{idx:02d}.wav"
            sf.write(out_w, wav, int(sr), subtype="PCM_16")
            gen_items.append((prompt, wav, int(sr)))
        except Exception as e:
            print(f"[tts-v3] Eval sample {idx} error: {e}", flush=True)
            gen_items.append((prompt, None, 24000))
    if device == "cuda":
        torch.cuda.empty_cache()
    return gen_items


def evaluate_tts(
    qwen3tts,
    eval_refs: list[dict[str, str]],
    sample_dir: Path,
    *,
    whisper_proc,
    whisper_model,
    device: str,
    has_shobdo_asr: bool = False,
) -> dict[str, Any]:
    import torch

    use_bf16 = bool(device == "cuda" and next(qwen3tts.model.parameters()).dtype == torch.bfloat16)
    gen_items = _generate_tts_samples(
        qwen3tts, eval_refs, sample_dir, device=device, use_bf16=use_bf16, max_new_tokens=512
    )
    res = _score_wavs_with_whisper(
        gen_items, w_proc=whisper_proc, w_model=whisper_model, has_shobdo_asr=has_shobdo_asr
    )
    qwen3tts.model.train()
    return res


def _eval_existing_hf(
    *,
    hf_repo: str,
    base_model: str,
    cache_dir: Path,
    out_dir: Path,
    device: str,
    use_bf16: bool,
    t_start: float,
    hf_subdir: str = "",
    no_hf_upload: bool = False,
) -> int:
    """Fast GPU round-trip eval comparing base model vs existing HF checkpoint with non_streaming_mode=True."""
    import torch
    from huggingface_hub import HfApi, snapshot_download
    from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel

    tts_dtype = torch.bfloat16 if use_bf16 else torch.float32
    eval_refs, _ = _extract_eval_refs(cache_dir, max_refs=2)

    def _generate_set(model_source: str, tag: str) -> list[tuple[str, Any, int]]:
        print(f"[tts-v3] Loading {model_source} ({tts_dtype}) for {tag}...", flush=True)
        torch.manual_seed(20261217)
        tts_m = Qwen3TTSModel.from_pretrained(model_source, torch_dtype=tts_dtype, attn_implementation="sdpa")
        tts_m.model.to(device)
        if hasattr(tts_m, "device"):
            tts_m.device = torch.device(device)
        gen_items = _generate_tts_samples(
            tts_m, eval_refs, out_dir / "samples" / tag, device=device, use_bf16=use_bf16, max_new_tokens=720
        )
        del tts_m
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        return gen_items

    base_local = Path("/content/v3_tts_eval_base")
    hf_local = Path("/content/v3_tts_eval_hf")
    snapshot_download(base_model, local_dir=str(base_local))
    snapshot_download(hf_repo, local_dir=str(hf_local), ignore_patterns=["samples/*", "*.md"], token=_hf_write_token())

    gen_base = _generate_set(str(base_local), "epoch_0_baseline")
    gen_hf = _generate_set(str(hf_local), "epoch_3")

    print("[tts-v3] Scoring 12 WAVs with CPU float32 dual Whisper evaluator...", flush=True)
    w_proc, w_model, has_shobdo_asr = _load_dual_whisper()

    ev0 = _score_wavs_with_whisper(gen_base, w_proc=w_proc, w_model=w_model, has_shobdo_asr=has_shobdo_asr)
    elapsed_0 = round(time.monotonic() - t_start, 1)
    ev3 = _score_wavs_with_whisper(gen_hf, w_proc=w_proc, w_model=w_model, has_shobdo_asr=has_shobdo_asr)
    elapsed_3 = round(time.monotonic() - t_start, 1)

    print(f"[tts-v3] EVAL_EXISTING epoch_0_baseline: CER={ev0['roundtrip_cer_pct']}% WER={ev0['roundtrip_wer_pct']}%", flush=True)
    print(f"[tts-v3] EVAL_EXISTING epoch_3: CER={ev3['roundtrip_cer_pct']}% WER={ev3['roundtrip_wer_pct']}%", flush=True)
    for tag, ev in (("epoch_0_baseline", ev0), ("epoch_3", ev3)):
        print(f"[tts-v3] PAIRS {tag}: {json.dumps(ev['pairs'], ensure_ascii=False)}", flush=True)

    history = [
        {"epoch": 0, "elapsed_s": elapsed_0, "metrics": ev0},
        {"epoch": 3, "elapsed_s": elapsed_3, "metrics": ev3},
    ]
    payload = {
        "track": "tts",
        "base_model": base_model,
        "eval_mode": "non_streaming_mode=True",
        "epoch": "epoch_3",
        "latest": history[-1],
        "history": history,
    }
    (out_dir / "eval_metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )

    improved = (ev3["roundtrip_cer_pct"] < ev0["roundtrip_cer_pct"]) or (ev3["roundtrip_wer_pct"] < ev0["roundtrip_wer_pct"])
    if "shobdo_asr_cer_pct" in ev0 and "shobdo_asr_cer_pct" in ev3:
        improved = improved or (ev3["shobdo_asr_cer_pct"] < ev0["shobdo_asr_cer_pct"])
    if improved and not no_hf_upload:
        up_dir = out_dir / "upload_eval_only"
        if up_dir.exists():
            shutil.rmtree(up_dir)
        up_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_dir / "eval_metrics.json", up_dir / "eval_metrics.json")
        for tag in ("epoch_0_baseline", "epoch_3"):
            shutil.copytree(out_dir / "samples" / tag, up_dir / "samples" / tag, dirs_exist_ok=True)
        subdir = hf_subdir.strip().strip("/")
        upload_kwargs: dict[str, Any] = {
            "folder_path": str(up_dir),
            "repo_id": hf_repo,
            "commit_message": "shobdo-v3-tts re-eval with non_streaming_mode=True",
        }
        if subdir:
            upload_kwargs["path_in_repo"] = subdir
        HfApi(token=_hf_write_token()).upload_folder(**upload_kwargs)
        print(f"[tts-v3] Pushed non_streaming_mode=True eval_metrics + samples to {hf_repo}", flush=True)
    else:
        print("[tts-v3] Skipped HF upload (no improvement or --no-hf-upload set)", flush=True)

    print("[tts-v3] DONE", flush=True)
    return 0


def _collate_tts(batch: list[dict[str, Any]], base_collate_fn) -> dict[str, Any]:
    """Preserve variable-length ref_mels as list[Tensor] so dataset.collate_fn works for bs > 1."""
    import torch

    ref_mels = [b["ref_mel"] for b in batch]
    dummy = torch.zeros((1, 1, 128), dtype=(ref_mels[0].dtype if ref_mels else torch.float32))
    patched = [{**b, "ref_mel": dummy} for b in batch]
    out = base_collate_fn(patched)
    out["ref_mels"] = ref_mels
    return out


def _compute_tts_losses(unw, batch: dict[str, Any]) -> tuple[Any, Any, Any]:
    """Compute aligned Talker + Code-Predictor losses without double label shifts or target leaks."""
    import torch
    import torch.nn.functional as F

    input_ids = batch["input_ids"]
    codec_ids = batch["codec_ids"]
    ref_mels = batch["ref_mels"]
    text_embedding_mask = batch["text_embedding_mask"]
    codec_embedding_mask = batch["codec_embedding_mask"]
    attention_mask = batch["attention_mask"]
    codec_0_labels = batch["codec_0_labels"]
    codec_mask = batch["codec_mask"]

    with torch.no_grad():
        spk_dtype = next(unw.speaker_encoder.parameters()).dtype
        spk_embeds = [unw.speaker_encoder(m.to(device=unw.device, dtype=spk_dtype)) for m in ref_mels]
        speaker_embedding = torch.cat(spk_embeds, dim=0).detach()

    input_text_ids = input_ids[:, :, 0]
    input_codec_ids = input_ids[:, :, 1]
    raw_text_embed = unw.talker.model.text_embedding(input_text_ids)
    if hasattr(unw.talker, "text_projection") and unw.talker.text_projection is not None:
        raw_text_embed = unw.talker.text_projection(raw_text_embed)
    input_text_embedding = raw_text_embed * text_embedding_mask
    input_codec_embedding = unw.talker.model.codec_embedding(input_codec_ids) * codec_embedding_mask
    input_codec_embedding[:, 6, :] = speaker_embedding.to(input_codec_embedding.dtype)
    input_embeddings = input_text_embedding + input_codec_embedding

    num_cg = int(getattr(unw.talker.config, "num_code_groups", 16))
    for i in range(1, num_cg):
        codec_i_embedding = unw.talker.code_predictor.get_input_embeddings()[i - 1](codec_ids[:, :, i])
        codec_i_embedding = codec_i_embedding * codec_mask.unsqueeze(-1)
        input_embeddings = input_embeddings + codec_i_embedding

    outputs = unw.talker(
        inputs_embeds=input_embeddings[:, :-1, :],
        attention_mask=attention_mask[:, :-1],
        labels=None,
        output_hidden_states=True,
    )
    talker_loss = F.cross_entropy(
        outputs.logits.reshape(-1, outputs.logits.size(-1)).float(),
        codec_0_labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )

    hidden_states = outputs.hidden_states[0][-1]
    talker_hidden_states = hidden_states[codec_mask[:, 1:]]
    talker_codec_ids = codec_ids[codec_mask]

    if talker_codec_ids.shape[0] > 0:
        cp_dtype = next(unw.talker.code_predictor.parameters()).dtype
        dev_type = talker_hidden_states.device.type
        with torch.amp.autocast(dev_type, enabled=(dev_type == "cuda" and cp_dtype == torch.bfloat16), dtype=cp_dtype):
            sub_embeds = [talker_hidden_states.to(cp_dtype).unsqueeze(1)]
            for i in range(num_cg - 1):
                if i == 0:
                    emb = unw.talker.get_input_embeddings()(talker_codec_ids[:, :1])
                else:
                    emb = unw.talker.code_predictor.get_input_embeddings()[i - 1](talker_codec_ids[:, i : i + 1])
                sub_embeds.append(emb.to(cp_dtype))
            sub_talker_inputs_embeds = torch.cat(sub_embeds, dim=1)
            sub_out = unw.talker.code_predictor.forward_finetune(inputs_embeds=sub_talker_inputs_embeds, labels=None)
        sub_talker_loss = F.cross_entropy(
            sub_out.logits.reshape(-1, sub_out.logits.size(-1)).float(),
            talker_codec_ids[:, 1:].reshape(-1),
        )
    else:
        sub_talker_loss = talker_loss.new_zeros(())

    loss = talker_loss + 0.3 * sub_talker_loss
    return loss, talker_loss, sub_talker_loss


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hf-repo", default="muhib-karim/shobdo-v3-tts")
    p.add_argument("--base-model", default="auto")
    p.add_argument("--num-epochs", type=int, default=3)
    p.add_argument("--max-minutes", type=float, default=75.0)
    p.add_argument("--max-subak", type=int, default=1200)
    p.add_argument("--max-subak-shards", type=int, default=20)
    p.add_argument("--max-indictts", type=int, default=400)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--warmup-ratio", type=float, default=0.06)
    p.add_argument("--grad-accum", type=int, default=0)
    p.add_argument("--hf-subdir", default="")
    p.add_argument("--no-hf-upload", action="store_true")
    p.add_argument("--eval-existing-hf", action="store_true", help="Fast re-eval of base vs existing HF repo with non_streaming_mode=True.")
    p.add_argument("--resume-hf", action="store_true", help="Warm-start Qwen3-TTS weights from --hf-repo (or --resume-subdir) instead of base model.")
    p.add_argument("--resume-subdir", default="", help="Optional HF subdirectory to resume weights from when --resume-hf is set.")
    p.add_argument("--eval-every-opt-steps", type=int, default=0, help="Optional mid-epoch round-trip evaluation every N optimizer steps.")
    args = p.parse_args()

    qwen_dir = _ensure_deps()

    import torch
    from accelerate import Accelerator
    from dataset import TTSDataset
    from huggingface_hub import HfApi, snapshot_download
    from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel
    from safetensors.torch import save_file
    from torch.utils.data import DataLoader
    from transformers import AutoConfig, get_cosine_schedule_with_warmup

    t_start = time.monotonic()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = bool(device == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8)
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if device == "cuda" else 0.0

    bm_arg = str(args.base_model or "auto").strip()
    if not bm_arg or bm_arg.lower() == "auto":
        base_model = "Qwen/Qwen3-TTS-12Hz-1.7B-Base" if vram_gb >= 38.0 else "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
    else:
        base_model = bm_arg
    if "1.7b" in base_model.lower() and vram_gb < 20.0:
        print(f"[tts-v3] Auto-fallback 1.7B -> 0.6B on {vram_gb:.1f}GB GPU", flush=True)
        base_model = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"

    bs = 4 if vram_gb >= 38 else (1 if ("1.7b" in base_model.lower() or vram_gb < 22) else 2)
    grad_accum = args.grad_accum if args.grad_accum > 0 else max(1, 16 // bs)
    print(
        f"[tts-v3] device={device} vram={vram_gb:.1f}GB bf16={use_bf16} base={base_model} "
        f"bs={bs} grad_accum={grad_accum} lr={args.lr:.2e}",
        flush=True,
    )

    cache_dir = Path("/content/v3_tts_cache")
    base_local = Path("/content/v3_tts_base") / re.sub(r"[^A-Za-z0-9._-]+", "_", base_model)
    out_dir = Path("/content/v3_out")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.eval_existing_hf:
        return _eval_existing_hf(
            hf_repo=args.hf_repo,
            base_model=base_model,
            cache_dir=cache_dir,
            out_dir=out_dir,
            device=device,
            use_bf16=use_bf16,
            t_start=t_start,
            hf_subdir=args.hf_subdir,
            no_hf_upload=args.no_hf_upload,
        )

    meta = build_tts_dataset(
        cache_dir,
        qwen_dir=qwen_dir,
        max_subak=args.max_subak,
        max_indictts=args.max_indictts,
        max_subak_shards=args.max_subak_shards,
    )
    train_data = [json.loads(line) for line in Path(meta["codes_jsonl"]).read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"[tts-v3] Encoded training items: {len(train_data)}", flush=True)

    snapshot_download(base_model, local_dir=str(base_local))
    # On T4 (no native bf16), load float32 master weights + fp16 mixed precision + AdamW8bit to avoid GradScaler FP16 unscale errors
    load_dtype = torch.bfloat16 if use_bf16 else torch.float32
    model_load_dir = base_local
    if args.resume_hf:
        try:
            rsub = args.resume_subdir.strip().strip("/")
            rprefix = f"{rsub}/" if rsub else ""
            resume_local = Path("/content/v3_tts_resume")
            shutil.rmtree(resume_local, ignore_errors=True)
            api_probe = HfApi(token=_hf_write_token())
            rfiles = set(api_probe.list_repo_files(args.hf_repo))
            if f"{rprefix}model.safetensors" in rfiles:
                allow_pat = [f"{rprefix}*"] if rsub else [f for f in rfiles if not f.startswith(("samples/", "challengers/")) and not f.endswith(".md")]
                snap = snapshot_download(
                    args.hf_repo,
                    local_dir=str(resume_local),
                    allow_patterns=allow_pat,
                    ignore_patterns=["samples/*", "challengers/*", "*.md"] if not rsub else ["samples/*", "*.md"],
                    token=_hf_write_token(),
                )
                cand_dir = (Path(snap) / rsub) if rsub else Path(snap)
                if not (cand_dir / "speech_tokenizer" / "config.json").is_file() and (base_local / "speech_tokenizer").is_dir():
                    shutil.copytree(base_local / "speech_tokenizer", cand_dir / "speech_tokenizer", dirs_exist_ok=True)
                if (cand_dir / "model.safetensors").is_file() and (cand_dir / "config.json").is_file():
                    model_load_dir = cand_dir
                    print(f"[tts-v3] Warm-starting weights from {args.hf_repo}/{rsub or 'root'}", flush=True)
        except Exception as exc:
            print(f"[tts-v3] --resume-hf skipped ({exc}); falling back to {base_model}", flush=True)

    qwen3tts = Qwen3TTSModel.from_pretrained(str(model_load_dir), torch_dtype=load_dtype, attn_implementation="sdpa")
    qwen3tts.model.to(device)
    if hasattr(qwen3tts, "device"):
        qwen3tts.device = torch.device(device)
    config = AutoConfig.from_pretrained(str(base_local))

    # Load Whisper + optional Shobdo-ASR-v3 evaluator cleanly on CPU (float32)
    w_proc, w_model, has_shobdo_asr = _load_dual_whisper()

    def _run_eval(tag: str) -> dict[str, Any]:
        gen_items = _generate_tts_samples(
            qwen3tts,
            meta["eval_refs"],
            out_dir / "samples" / tag,
            device=device,
            use_bf16=use_bf16,
            max_new_tokens=720,
        )
        res = _score_wavs_with_whisper(gen_items, w_proc=w_proc, w_model=w_model, has_shobdo_asr=has_shobdo_asr)
        qwen3tts.model.train()
        return res

    api = HfApi(token=_hf_write_token())
    history: list[dict[str, Any]] = []
    subdir = args.hf_subdir.strip().strip("/")
    best_dir = out_dir / "best"
    best_cer = float("inf")
    best_asr_cer: float | None = None

    def _upload(
        epoch_lbl: str,
        history_list: list[dict[str, Any]],
        *,
        include_weights: bool = True,
        save_best: bool = False,
    ) -> None:
        payload: dict[str, Any] = {
            "track": "tts",
            "base_model": base_model,
            "epoch": epoch_lbl,
            "best_cer_pct": best_cer,
            "latest": history_list[-1],
            "history": history_list,
        }
        if best_asr_cer is not None:
            payload["best_shobdo_asr_cer_pct"] = best_asr_cer
        if subdir:
            payload["hf_subdir"] = subdir

        metrics_fp = out_dir / "eval_metrics.json"
        metrics_fp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")

        if save_best:
            if best_dir.exists():
                shutil.rmtree(best_dir)
            shutil.copytree(base_local, best_dir, ignore=shutil.ignore_patterns(".cache", "*.lock"))
            sd = {
                k: v.detach().to("cpu", dtype=(torch.bfloat16 if use_bf16 else torch.float16))
                for k, v in qwen3tts.model.state_dict().items()
            }
            save_file(sd, str(best_dir / "model.safetensors"))
            print(f"[tts-v3] Saved best checkpoint to {best_dir} ({epoch_lbl})", flush=True)

        if args.no_hf_upload:
            print(f"[tts-v3] --no-hf-upload set; skipped HF upload ({epoch_lbl})", flush=True)
            return

        up_dir = out_dir / "upload_stage"
        if up_dir.exists():
            shutil.rmtree(up_dir)
        if include_weights:
            shutil.copytree(best_dir, up_dir)
        else:
            up_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(metrics_fp, up_dir / "eval_metrics.json")
        if (out_dir / "samples").is_dir():
            shutil.copytree(out_dir / "samples", up_dir / "samples", dirs_exist_ok=True)

        upload_kwargs: dict[str, Any] = {
            "folder_path": str(up_dir),
            "repo_id": args.hf_repo,
            "commit_message": f"shobdo-v3-tts {epoch_lbl}",
        }
        if subdir:
            upload_kwargs["path_in_repo"] = subdir
        api.upload_folder(**upload_kwargs)
        dest = f"{args.hf_repo}/{subdir}" if subdir else args.hf_repo
        print(
            f"[tts-v3] Pushed {'checkpoint + ' if include_weights else 'metrics + '}samples to {dest} ({epoch_lbl})",
            flush=True,
        )

    # Step 0 baseline
    ev0 = _run_eval("epoch_0_baseline")
    best_cer = float(ev0["roundtrip_cer_pct"])
    best_asr_cer = float(ev0["shobdo_asr_cer_pct"]) if "shobdo_asr_cer_pct" in ev0 else None
    asr_str0 = (
        f" shobdo_asr_CER={ev0['shobdo_asr_cer_pct']}% shobdo_asr_WER={ev0['shobdo_asr_wer_pct']}%"
        if "shobdo_asr_cer_pct" in ev0 else ""
    )
    print(
        f"[tts-v3] STEP 0 BASELINE: CER={ev0['roundtrip_cer_pct']}% WER={ev0['roundtrip_wer_pct']}%{asr_str0}",
        flush=True,
    )
    history.append({"epoch": 0, "elapsed_s": round(time.monotonic() - t_start, 1), "metrics": ev0})
    _upload("epoch_0_baseline", history, include_weights=False, save_best=False)

    if hasattr(qwen3tts.model, "speaker_encoder") and qwen3tts.model.speaker_encoder is not None:
        for p_ in qwen3tts.model.speaker_encoder.parameters():
            p_.requires_grad = False
    trainable_tts = [p_ for p_ in qwen3tts.model.parameters() if p_.requires_grad]

    dataset = TTSDataset(train_data, qwen3tts.processor, config)
    train_dataloader = DataLoader(
        dataset,
        batch_size=bs,
        shuffle=True,
        collate_fn=partial(_collate_tts, base_collate_fn=dataset.collate_fn),
    )
    accelerator = Accelerator(gradient_accumulation_steps=grad_accum, mixed_precision=("bf16" if use_bf16 else "fp16"))
    try:
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(trainable_tts, lr=args.lr, weight_decay=0.01)
    except Exception:
        optimizer = torch.optim.AdamW(trainable_tts, lr=args.lr, weight_decay=0.01)

    total_opt_steps = (
        max(1, min(args.max_steps, args.num_epochs * math.ceil(len(train_dataloader) / grad_accum)))
        if args.max_steps > 0
        else max(1, args.num_epochs * math.ceil(len(train_dataloader) / grad_accum))
    )
    warmup_steps = min(total_opt_steps, max(0, int(round(total_opt_steps * args.warmup_ratio))))
    sched = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps)

    model, optimizer, train_dataloader = accelerator.prepare(qwen3tts.model, optimizer, train_dataloader)

    # Step-0 Loss Sanity Gate (right after accelerator.prepare, before training)
    model.eval()
    s_t_losses: list[float] = []
    s_s_losses: list[float] = []
    s_tot_losses: list[float] = []
    for s_idx, s_batch in enumerate(train_dataloader):
        if s_idx >= 4:
            break
        with torch.no_grad(), accelerator.autocast():
            unw = accelerator.unwrap_model(model)
            s_tot, s_tl, s_sl = _compute_tts_losses(unw, s_batch)
        s_t_losses.append(float(s_tl.item()))
        s_s_losses.append(float(s_sl.item()))
        s_tot_losses.append(float(s_tot.item()))
    if not s_t_losses:
        raise RuntimeError("Step-0 loss sanity gate failed: train_dataloader yielded 0 batches")
    tl_mean = sum(s_t_losses) / len(s_t_losses)
    sl_mean = sum(s_s_losses) / len(s_s_losses)
    tot_mean = sum(s_tot_losses) / len(s_tot_losses)
    print(f"[tts-v3] SANITY step0 talker_loss={tl_mean:.4f} sub_loss={sl_mean:.4f} total={tot_mean:.4f}", flush=True)
    if not (math.isfinite(tl_mean) and math.isfinite(sl_mean)) or tl_mean >= 7.0 or sl_mean >= 7.0:
        raise RuntimeError(f"Step-0 loss sanity gate failed: talker_loss={tl_mean:.4f}, sub_loss={sl_mean:.4f}")

    model.train()
    opt_steps = 0

    for epoch in range(1, args.num_epochs + 1):
        if ((time.monotonic() - t_start) / 60.0) >= args.max_minutes:
            break
        if args.max_steps > 0 and opt_steps >= args.max_steps:
            break
        model.train()
        running = 0.0
        running_t = 0.0
        running_s = 0.0
        n_steps = 0
        for step, batch in enumerate(train_dataloader, 1):
            if ((time.monotonic() - t_start) / 60.0) >= args.max_minutes:
                break
            if args.max_steps > 0 and opt_steps >= args.max_steps:
                break
            did_opt_step = False
            with accelerator.accumulate(model):
                with accelerator.autocast():
                    unw = accelerator.unwrap_model(model)
                    loss, talker_loss, sub_talker_loss = _compute_tts_losses(unw, batch)

                if not torch.isfinite(loss):
                    optimizer.zero_grad(set_to_none=True)
                    continue
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), 1.0)
                    opt_steps += 1
                    did_opt_step = True
                optimizer.step()
                if accelerator.sync_gradients and not getattr(accelerator, "optimizer_step_was_skipped", False):
                    sched.step()
                optimizer.zero_grad(set_to_none=True)
                running += float(loss.item())
                running_t += float(talker_loss.item())
                running_s += float(sub_talker_loss.item())
                n_steps += 1
            if step % 50 == 0:
                print(
                    f"[tts-v3] epoch={epoch}/{args.num_epochs} step={step}/{len(train_dataloader)} "
                    f"opt_steps={opt_steps}/{total_opt_steps} loss={running/max(n_steps,1):.4f} "
                    f"talker_loss={running_t/max(n_steps,1):.4f} sub_loss={running_s/max(n_steps,1):.4f} "
                    f"lr={sched.get_last_lr()[0]:.2e} elapsed={time.monotonic()-t_start:.0f}s",
                    flush=True,
                )
                running, running_t, running_s, n_steps = 0.0, 0.0, 0.0, 0
            if (
                did_opt_step
                and args.eval_every_opt_steps > 0
                and opt_steps % args.eval_every_opt_steps == 0
                and step < len(train_dataloader)
                and not (args.max_steps > 0 and opt_steps >= args.max_steps)
            ):
                qwen3tts.model = accelerator.unwrap_model(model)
                mid_tag = f"e{epoch}_s{opt_steps}"
                ev_mid = _run_eval(mid_tag)
                cur_cer_m = float(ev_mid["roundtrip_cer_pct"])
                cur_asr_m = float(ev_mid["shobdo_asr_cer_pct"]) if "shobdo_asr_cer_pct" in ev_mid else None
                cer_imp_m = cur_cer_m < best_cer
                asr_imp_m = best_asr_cer is not None and cur_asr_m is not None and cur_asr_m < best_asr_cer
                imp_m = cer_imp_m or asr_imp_m
                if cer_imp_m:
                    best_cer = cur_cer_m
                if asr_imp_m:
                    best_asr_cer = cur_asr_m
                asr_str_m = (
                    f" shobdo_asr_CER={ev_mid['shobdo_asr_cer_pct']}% shobdo_asr_WER={ev_mid['shobdo_asr_wer_pct']}%"
                    if "shobdo_asr_cer_pct" in ev_mid else ""
                )
                print(
                    f"[tts-v3] EVAL {mid_tag}: CER={ev_mid['roundtrip_cer_pct']}% WER={ev_mid['roundtrip_wer_pct']}%{asr_str_m} "
                    f"improved={imp_m}",
                    flush=True,
                )
                ep_frac = round(epoch - 1 + min(0.95, step / float(max(1, len(train_dataloader)))), 3)
                history.append({"epoch": ep_frac, "sample_tag": mid_tag, "opt_steps": opt_steps, "elapsed_s": round(time.monotonic() - t_start, 1), "metrics": ev_mid})
                _upload(mid_tag, history, include_weights=imp_m, save_best=imp_m)

        qwen3tts.model = accelerator.unwrap_model(model)
        ev = _run_eval(f"epoch_{epoch}")
        cur_cer = float(ev["roundtrip_cer_pct"])
        cur_asr_cer = float(ev["shobdo_asr_cer_pct"]) if "shobdo_asr_cer_pct" in ev else None
        cer_improved = cur_cer < best_cer
        asr_improved = best_asr_cer is not None and cur_asr_cer is not None and cur_asr_cer < best_asr_cer
        improved = cer_improved or asr_improved
        if cer_improved:
            best_cer = cur_cer
        if asr_improved:
            best_asr_cer = cur_asr_cer

        asr_str = (
            f" shobdo_asr_CER={ev['shobdo_asr_cer_pct']}% shobdo_asr_WER={ev['shobdo_asr_wer_pct']}%"
            if "shobdo_asr_cer_pct" in ev else ""
        )
        print(
            f"[tts-v3] EVAL epoch={epoch}: CER={ev['roundtrip_cer_pct']}% WER={ev['roundtrip_wer_pct']}%{asr_str} "
            f"improved={improved}",
            flush=True,
        )
        history.append({"epoch": epoch, "elapsed_s": round(time.monotonic() - t_start, 1), "metrics": ev})
        _upload(f"epoch_{epoch}", history, include_weights=improved, save_best=improved)

    print("[tts-v3] DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
