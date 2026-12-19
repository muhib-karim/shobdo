#!/usr/bin/env python3
"""Standalone Colab/GPU baseline benchmark suite for Shobdo v3 (ASR + Doc/Prescription VLM)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import importlib
import importlib.util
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

DEFAULT_ASR_BASELINES = "openai/whisper-medium,openai/whisper-large-v3-turbo"
EXTRA_SOTA_BASELINES = "bangla-speech-processing/BanglaASR,bengaliAI/tugstugi_bengaliai-asr_whisper-medium,openai/whisper-large-v3,Qwen/Qwen3-ASR-1.7B"
DEFAULT_DOC_BASELINE = "Qwen/Qwen3-VL-4B-Instruct"
DEFAULT_HF_REPO = "muhib-karim/shobdo-v3-asr"
# Match train_asr_v3.py normalization without embedding a literal Unicode em-dash.
_PUNCT_RE = re.compile(r"[।॥,.?!;:'\"`´‘’“”„‟«»()\[\]{}\-\u2014\u2013/\\]+")


def normalize_eval_text(text: str) -> str:
    t = unicodedata.normalize("NFC", str(text or ""))
    t = _PUNCT_RE.sub(" ", t)
    return " ".join(t.split()).strip()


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


def _sanitize_finite(obj: Any, path: str = "root") -> Any:
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
        return obj
    if isinstance(obj, dict):
        return {str(k): _sanitize_finite(v, f"{path}.{k}") for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_finite(v, f"{path}[{idx}]") for idx, v in enumerate(obj)]
    if hasattr(obj, "item"):
        return _sanitize_finite(obj.item(), path)
    return obj


def _parse_major_minor(version_str: str) -> tuple[int, int]:
    nums = [int(x) for x in re.findall(r"\d+", version_str)[:2]]
    return (nums[0] if len(nums) > 0 else 0, nums[1] if len(nums) > 1 else 0)


def _ensure_deps(*, skip_doc: bool) -> None:
    """Install required packages gracefully when invoked standalone on Colab."""
    if not skip_doc:
        has_bn_fonts = False
        if shutil.which("fc-list"):
            try:
                out = subprocess.check_output(["fc-list", ":lang=bn", "-f", "%{file}\n"], text=True, timeout=5)
                has_bn_fonts = any(line.strip() and "unifont" not in line.lower() for line in out.splitlines())
            except Exception:
                has_bn_fonts = False
        if not has_bn_fonts and shutil.which("apt-get"):
            subprocess.run(
                ["bash", "-lc", "apt-get update -qq && apt-get install -y -qq fonts-noto-core fonts-beng"],
                check=False,
            )

    tf_spec = "transformers>=4.49,<5" if skip_doc else "transformers>=4.57.0,<5"
    core_reqs: list[tuple[str, str]] = [
        ("transformers", tf_spec),
        ("soundfile", "soundfile"),
        ("librosa", "librosa"),
        ("jiwer", "jiwer"),
        ("pyarrow", "pyarrow"),
        ("huggingface_hub", "huggingface_hub"),
        ("scipy", "scipy"),
        ("accelerate", "accelerate"),
    ]
    doc_reqs: list[tuple[str, str]] = [
        ("bitsandbytes", "bitsandbytes"),
        ("qwen_vl_utils", "qwen-vl-utils"),
        ("PIL", "Pillow"),
    ]

    def _missing(reqs: list[tuple[str, str]]) -> list[str]:
        import importlib.metadata

        pkgs_to_install: list[str] = []
        for mod_name, pip_spec in reqs:
            if mod_name == "transformers":
                try:
                    ver_str = importlib.metadata.version("transformers")
                    maj, min_v = _parse_major_minor(ver_str)
                    min_req = (4, 49) if skip_doc else (4, 57)
                    if (maj, min_v) < min_req or maj >= 5:
                        pkgs_to_install.append(pip_spec)
                except Exception:
                    pkgs_to_install.append(pip_spec)
            elif importlib.util.find_spec(mod_name) is None:
                pkgs_to_install.append(pip_spec)
        return pkgs_to_install

    missing_core = _missing(core_reqs)
    missing_doc = _missing(doc_reqs)
    if missing_core:
        print(f"[bench-v3] Installing core dependencies: {missing_core}", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing_core], check=True)
    if missing_doc:
        print(f"[bench-v3] Installing doc dependencies: {missing_doc}", flush=True)
        res = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing_doc], check=False)
        if res.returncode != 0 and not skip_doc:
            raise RuntimeError(f"Failed to install required doc packages: {missing_doc}")


def _decode_wav_bytes(raw_bytes: bytes, *, target_sr: int = 16000, max_sec: float = 20.0):
    import librosa
    import numpy as np
    import soundfile as sf

    arr = None
    sr = target_sr
    try:
        arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
    except Exception:
        try:
            arr, sr = librosa.load(io.BytesIO(raw_bytes), sr=target_sr, mono=True)
        except Exception:
            return None, 0.0
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if sr != target_sr and len(arr) > 0:
        arr = librosa.resample(arr, orig_sr=sr, target_sr=target_sr)
    if len(arr) == 0:
        return None, 0.0
    max_len = int(max_sec * target_sr)
    if len(arr) > max_len:
        arr = arr[:max_len]
    dur = len(arr) / float(target_sr)
    if dur < 0.8 or float(np.sqrt(np.mean(arr ** 2))) < 1e-4:
        return None, 0.0
    peak = float(np.max(np.abs(arr)))
    if peak > 0:
        arr = (arr / peak * 0.92).astype(np.float32)
    return arr, dur


def _apply_telephony_noise(wav, rng: random.Random, snr_db: float = 5.0):
    import numpy as np
    from scipy.signal import butter, sosfilt

    x = np.asarray(wav, dtype=np.float32)
    sos = butter(4, [300.0, 3400.0], btype="bandpass", fs=16000.0, output="sos")
    x = sosfilt(sos, x).astype(np.float32)
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    noise = np_rng.standard_normal(len(x)).astype(np.float32)
    sig_p = float(np.mean(x ** 2)) + 1e-9
    noi_p = float(np.mean(noise ** 2)) + 1e-9
    scale = (sig_p / (10.0 ** (snr_db / 10.0)) / noi_p) ** 0.5
    out = x + scale * noise
    peak = float(np.max(np.abs(out)))
    if peak > 0.95:
        out = out / peak * 0.95
    return out.astype(np.float32)


def _save_pcm16(path: Path, wav) -> None:
    import numpy as np

    pcm = np.clip(wav * 32767.0, -32768, 32767).astype(np.int16)
    np.save(path, pcm, allow_pickle=False)


def _load_pcm16(path: Path):
    import numpy as np

    p = Path(path)
    if p.suffix.lower() in (".flac", ".wav", ".ogg"):
        import soundfile as sf

        arr, _ = sf.read(str(p), dtype="float32", always_2d=False)
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        return arr
    return np.load(p, allow_pickle=False).astype(np.float32) / 32767.0


def build_asr_eval_sets(cache_dir: Path, *, eval_n: int = 100, include_all_splits: bool = False) -> dict[str, list[dict[str, Any]]]:
    """Build the exact zero-leakage ASR held-out splits matching train_asr_v3.py."""
    if include_all_splits:
        from scripts.v3.train_asr_v3 import build_datasets

        m = build_datasets(
            cache_dir / "asr_all5",
            max_subak_shards=0,
            max_ben10=0,
            max_cv=0,
            max_indictts=0,
            max_telecom=0,
            max_banglish=0,
            corpus_repo="muhib-karim/shobdo-v3-asr-corpus",
            eval_n=eval_n,
            eval_only=True,
        )
        return dict(m["eval"])
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    asr_dir = cache_dir / "asr"
    raw_tmp = asr_dir / "_raw"
    audio_dir = asr_dir / "pcm"
    manifest_path = asr_dir / "manifest.json"
    if manifest_path.is_file():
        cached = json.loads(manifest_path.read_text(encoding="utf-8"))
        cached_eval = cached.get("eval")
        if (
            int(cached.get("eval_n", -1)) >= eval_n
            and isinstance(cached_eval, dict)
            and all(
                len(cached_eval.get(k) or []) >= min(1, eval_n)
                and all(Path(it["path"]).is_file() for it in (cached_eval.get(k) or [])[:eval_n])
                for k in ("fleurs_bn_test", "subakko_bd_test", "subakko_noisy_5db")
            )
        ):
            return {k: list(cached_eval[k])[:eval_n] for k in ("fleurs_bn_test", "subakko_bd_test", "subakko_noisy_5db")}

    raw_tmp.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    eval_sets: dict[str, list[dict[str, Any]]] = {
        "fleurs_bn_test": [],
        "subakko_bd_test": [],
        "subakko_noisy_5db": [],
    }
    uid = 0

    def _add_item(dst: list[dict[str, Any]], wav, text: str, source: str, dur: float) -> None:
        nonlocal uid
        norm = normalize_eval_text(text)
        if not norm or len(norm) < 2:
            return
        fp = audio_dir / f"u_{uid:07d}.npy"
        uid += 1
        _save_pcm16(fp, wav)
        dst.append({
            "path": str(fp),
            "text": unicodedata.normalize("NFC", text.strip()),
            "norm": norm,
            "dur": round(dur, 4),
            "source": source,
        })

    # 1. Held-out FLEURS bn_in test
    print("[bench-v3] Loading google/fleurs bn_in test...", flush=True)
    try:
        fl_pq = Path(hf_hub_download("google/fleurs", "bn_in/test/0000.parquet", repo_type="dataset", revision="refs/convert/parquet", local_dir=str(raw_tmp)))
    except Exception:
        fl_pq = Path(hf_hub_download("google/fleurs", "parquet-data/bn_in/test-00000-of-00001.parquet", repo_type="dataset", local_dir=str(raw_tmp)))
    tbl = pq.read_table(fl_pq)
    tcol = next((c for c in ("transcription", "raw_transcription", "text") if c in tbl.column_names), "text")
    for row in tbl.to_pylist():
        txt, aud = str(row.get(tcol) or ""), row.get("audio")
        if txt and isinstance(aud, dict) and aud.get("bytes"):
            wav, dur = _decode_wav_bytes(aud["bytes"])
            if wav is not None:
                _add_item(eval_sets["fleurs_bn_test"], wav, txt, "fleurs_bn_test", dur)
        if len(eval_sets["fleurs_bn_test"]) >= eval_n:
            break
    del tbl
    fl_pq.unlink(missing_ok=True)
    print(f"[bench-v3] fleurs_bn_test: {len(eval_sets['fleurs_bn_test'])} utts", flush=True)

    # 2. SUBAK.KO test + noisy 5 dB telephony
    sub_files = sorted(
        f for f in api.list_repo_files("SUST-CSE-Speech/SUBAK.KO", repo_type="dataset")
        if f.startswith("data/") and f.endswith(".parquet")
    )
    test_shards = [f for f in sub_files if "/test-" in f][:1]
    noisy_rng = random.Random(20261217)
    for rel in test_shards:
        lp = Path(hf_hub_download("SUST-CSE-Speech/SUBAK.KO", rel, repo_type="dataset", local_dir=str(raw_tmp)))
        tbl = pq.read_table(lp)
        for row in tbl.to_pylist():
            if "yt" in str(row.get("file_path") or "").lower():
                continue
            txt, aud = str(row.get("transcription") or row.get("text") or ""), row.get("audio")
            if txt and isinstance(aud, dict) and aud.get("bytes"):
                wav, dur = _decode_wav_bytes(aud["bytes"])
                if wav is not None:
                    _add_item(eval_sets["subakko_bd_test"], wav, txt, "subakko_bd_test", dur)
                    nwav = _apply_telephony_noise(wav, noisy_rng, snr_db=5.0)
                    _add_item(eval_sets["subakko_noisy_5db"], nwav, txt, "subakko_noisy_5db", dur)
            if len(eval_sets["subakko_bd_test"]) >= eval_n:
                break
        del tbl
        lp.unlink(missing_ok=True)
    print(f"[bench-v3] subakko_bd_test: {len(eval_sets['subakko_bd_test'])} utts (+ noisy 5dB)", flush=True)

    for split_name, items in eval_sets.items():
        if not items:
            raise RuntimeError(f"ASR held-out split {split_name!r} built 0 items")

    manifest_path.write_text(
        json.dumps({"eval_n": eval_n, "eval": eval_sets}, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    return eval_sets


def _resolve_hf_token() -> str | None:
    for env_k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        val = os.environ.get(env_k, "").strip()
        if val:
            return val
    candidates = [
        os.environ.get("SHOBDO_HF_TOKEN_FILE", ""),
        str(Path.home() / ".cache" / "huggingface" / "token"),
        "/home/ubuntu/.cache/huggingface/token",
    ]
    for fp in candidates:
        if not fp:
            continue
        try:
            p = Path(fp)
            if p.is_file():
                tok = p.read_text(encoding="utf-8").strip()
                if tok:
                    return tok
        except OSError:
            continue
    return None


def _is_ctc_model_type(cfg_mt: str) -> bool:
    """Return True only when config model_type belongs to a CTC acoustic architecture."""
    mt = str(cfg_mt or "").lower()
    return any(tok in mt for tok in ("wav2vec2", "hubert", "wavlm", "data2vec"))


def _prepare_whisper_generation_kwargs(model, processor, *, max_new_tokens: int = 440) -> dict[str, Any]:
    """Build safe Whisper generate kwargs across both modern and legacy GenerationConfig objects."""
    gcfg = getattr(model, "generation_config", None)
    has_lang_map = bool(getattr(gcfg, "lang_to_id", None))
    is_multi = bool(getattr(gcfg, "is_multilingual", True))
    gen_kwargs: dict[str, Any] = {"max_new_tokens": int(max_new_tokens)}
    if gcfg is not None and has_lang_map and is_multi:
        try:
            gcfg.language = "bn"
            gcfg.task = "transcribe"
            gcfg.forced_decoder_ids = None
        except Exception:
            pass
        gen_kwargs["language"] = "bn"
        gen_kwargs["task"] = "transcribe"
        return gen_kwargs

    if gcfg is not None:
        try:
            gcfg.language = None
            gcfg.task = None
        except Exception:
            pass
    if processor is not None and hasattr(processor, "get_decoder_prompt_ids"):
        try:
            fids = processor.get_decoder_prompt_ids(language="bn", task="transcribe")
            if fids:
                if gcfg is not None:
                    gcfg.forced_decoder_ids = fids
                else:
                    gen_kwargs["forced_decoder_ids"] = fids
        except Exception:
            pass
    return gen_kwargs


def evaluate_asr_baseline(
    model_id: str,
    eval_sets: dict[str, list[dict[str, Any]]],
    *,
    device: str,
    dtype,
    batch_size: int,
) -> dict[str, Any]:
    """Evaluate Whisper, PEFT-Whisper, Wav2Vec2-CTC, or Qwen3-ASR models across held-out splits."""
    import jiwer
    import torch
    from huggingface_hub import HfApi
    from transformers import AutoConfig, AutoModel, AutoModelForCTC, AutoProcessor, WhisperForConditionalGeneration, WhisperProcessor

    t0 = time.monotonic()
    processor = None
    model = None
    qwen_wrapper = None
    try:
        if "indic-conformer" in model_id.lower():
            hf_tok = _resolve_hf_token()
            model = AutoModel.from_pretrained(model_id, trust_remote_code=True, token=hf_tok)
            split_results = {}
            for name, items in eval_sets.items():
                refs, hyps = [], []
                total_audio_s = sum(float(it.get("dur") or 0.0) for it in items)
                split_t0 = time.monotonic()
                for it in items:
                    wav = _load_pcm16(Path(it["path"]))
                    wav_t = torch.from_numpy(wav).unsqueeze(0).float()
                    try:
                        hyp = model(wav_t, "bn", "rnnt")
                    except Exception:
                        hyp = model(wav_t, "bn", "ctc")
                    refs.append(it["norm"])
                    hyps.append(normalize_eval_text(str(hyp or "")) or "<empty>")
                infer_s = max(1e-6, time.monotonic() - split_t0)
                split_results[name] = {
                    "wer_pct": round(float(jiwer.wer(refs, hyps)) * 100.0, 2),
                    "cer_pct": round(float(jiwer.cer(refs, hyps)) * 100.0, 2),
                    "rtf": round(infer_s / max(total_audio_s, 1e-6), 4),
                    "n": len(refs),
                }
            return {
                "status": "ok",
                "model_id": model_id,
                "dtype": "onnx-fp32",
                "elapsed_s": round(time.monotonic() - t0, 2),
                "metrics": split_results,
            }

        if "qwen3-asr" in model_id.lower():
            from scripts.v3.train_qwen3_asr_v3 import _load_qwen3_asr, evaluate_qwen3

            model, processor, qwen_wrapper = _load_qwen3_asr(model_id, dtype, None)
            model.to(device)
            split_results = evaluate_qwen3(model, processor, qwen_wrapper, eval_sets, device=device, dtype=dtype)
            return {
                "status": "ok",
                "model_id": model_id,
                "dtype": str(dtype),
                "elapsed_s": round(time.monotonic() - t0, 2),
                "metrics": split_results,
            }

        cfg_mt = ""
        try:
            cfg_mt = str(getattr(AutoConfig.from_pretrained(model_id), "model_type", "") or "").lower()
        except Exception:
            cfg_mt = ""
        if _is_ctc_model_type(cfg_mt):
            processor = AutoProcessor.from_pretrained(model_id)
            model = AutoModelForCTC.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
            split_results = {}
            for name, items in eval_sets.items():
                refs, hyps = [], []
                total_audio_s = sum(float(it.get("dur") or 0.0) for it in items)
                split_t0 = time.monotonic()
                for i in range(0, len(items), batch_size):
                    batch = items[i : i + batch_size]
                    wavs = [_load_pcm16(Path(it["path"])) for it in batch]
                    inp = processor(wavs, sampling_rate=16000, padding=True, return_tensors="pt")
                    with torch.inference_mode():
                        logits = model(inp.input_values.to(device=device, dtype=dtype)).logits
                    pred_ids = logits.argmax(dim=-1).cpu().tolist()
                    texts = processor.batch_decode(pred_ids)
                    for it, hyp in zip(batch, texts):
                        refs.append(it["norm"])
                        hyps.append(normalize_eval_text(hyp) or "<empty>")
                infer_s = max(1e-6, time.monotonic() - split_t0)
                split_results[name] = {
                    "wer_pct": round(float(jiwer.wer(refs, hyps)) * 100.0, 2),
                    "cer_pct": round(float(jiwer.cer(refs, hyps)) * 100.0, 2),
                    "rtf": round(infer_s / max(total_audio_s, 1e-6), 4),
                    "n": len(refs),
                }
            return {
                "status": "ok",
                "model_id": model_id,
                "dtype": str(dtype),
                "elapsed_s": round(time.monotonic() - t0, 2),
                "metrics": split_results,
            }

        try:
            processor = WhisperProcessor.from_pretrained(model_id, language="bn", task="transcribe")
        except Exception:
            processor = WhisperProcessor.from_pretrained(model_id)

        is_peft = False
        try:
            rfiles = set(HfApi().list_repo_files(model_id))
            is_peft = "adapter_config.json" in rfiles
        except Exception:
            is_peft = (Path(model_id) / "adapter_config.json").is_file()

        if is_peft:
            from peft import PeftConfig, PeftModel

            pcfg = PeftConfig.from_pretrained(model_id)
            base_id = pcfg.base_model_name_or_path
            base = WhisperForConditionalGeneration.from_pretrained(base_id, torch_dtype=dtype)
            model = PeftModel.from_pretrained(base, model_id)
        else:
            model = WhisperForConditionalGeneration.from_pretrained(model_id, torch_dtype=dtype)

        model.to(device)
        model.eval()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = True

        # Determine whether model.generate accepts language="bn", task="transcribe"
        gen_kwargs = _prepare_whisper_generation_kwargs(model, processor, max_new_tokens=440)

        split_results: dict[str, dict[str, Any]] = {}
        for name, items in eval_sets.items():
            refs: list[str] = []
            hyps: list[str] = []
            total_audio_s = sum(float(it["dur"]) for it in items)
            if device == "cuda":
                torch.cuda.synchronize()
            split_t0 = time.monotonic()

            for i in range(0, len(items), batch_size):
                batch = items[i : i + batch_size]
                wavs = [_load_pcm16(Path(it["path"])) for it in batch]
                feats = processor.feature_extractor(wavs, sampling_rate=16000, return_tensors="pt").input_features.to(
                    device=device, dtype=dtype
                )
                with torch.inference_mode():
                    try:
                        gen = model.generate(input_features=feats, **gen_kwargs)
                    except (ValueError, AttributeError):
                        if hasattr(model, "generation_config") and model.generation_config is not None:
                            try:
                                model.generation_config.language = None
                                model.generation_config.task = None
                            except Exception:
                                pass
                        gen_kwargs.pop("language", None)
                        gen_kwargs.pop("task", None)
                        gen = model.generate(input_features=feats, **gen_kwargs)
                texts = processor.batch_decode(gen, skip_special_tokens=True)
                for it, hyp in zip(batch, texts):
                    refs.append(it["norm"])
                    hyps.append(normalize_eval_text(hyp) or "<empty>")

            if device == "cuda":
                torch.cuda.synchronize()
            infer_s = max(1e-6, time.monotonic() - split_t0)
            n_utt = len(refs)
            wer = float(jiwer.wer(refs, hyps)) * 100.0
            cer = float(jiwer.cer(refs, hyps)) * 100.0
            rtf = infer_s / max(total_audio_s, 1e-6)
            avg_latency_ms = (infer_s * 1000.0) / max(n_utt, 1)
            split_results[name] = {
                "wer_pct": round(wer, 2),
                "cer_pct": round(cer, 2),
                "rtf": round(rtf, 4),
                "avg_latency_ms": round(avg_latency_ms, 2),
                "total_audio_s": round(total_audio_s, 2),
                "total_infer_s": round(infer_s, 2),
                "n": n_utt,
            }
            print(
                f"[bench-v3] ASR {model_id} | {name}: WER={wer:.2f}% CER={cer:.2f}% RTF={rtf:.4f} lat={avg_latency_ms:.1f}ms (n={n_utt})",
                flush=True,
            )

        return {
            "status": "ok",
            "model_id": model_id,
            "dtype": str(dtype),
            "elapsed_s": round(time.monotonic() - t0, 2),
            "metrics": split_results,
        }
    finally:
        del model, processor
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()


def build_doc_eval_sets(cache_dir: Path, *, eval_n: int = 15) -> dict[str, list[dict[str, Any]]]:
    """Build the exact Document/Porcha/Prescription held-out splits matching train_doc_v3.py."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    from PIL import Image
    from shobdo_v3.doc_synth import (
        discover_bangla_fonts,
        render_porcha_table_page,
        render_prescription_page,
    )

    doc_dir = cache_dir / "doc"
    img_dir = doc_dir / "imgs"
    raw_dir = doc_dir / "_raw"
    manifest_p = doc_dir / "manifest.json"
    if manifest_p.is_file():
        cached = json.loads(manifest_p.read_text(encoding="utf-8"))
        cached_eval = cached.get("eval")
        if (
            int(cached.get("eval_n", -1)) >= eval_n
            and isinstance(cached_eval, dict)
            and all(
                len(cached_eval.get(k) or []) >= min(1, eval_n)
                and all(Path(it["image_path"]).is_file() for it in (cached_eval.get(k) or [])[:eval_n])
                for k in ("bn_htrd_real_test", "porcha_table_test", "bd_prescription_test")
            )
        ):
            return {k: list(cached_eval[k])[:eval_n] for k in ("bn_htrd_real_test", "porcha_table_test", "bd_prescription_test")}

    img_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    uid = 0

    def _save_img(im: Image.Image) -> str:
        nonlocal uid
        p = img_dir / f"doc_{uid:07d}.jpg"
        uid += 1
        im.convert("RGB").save(p, format="JPEG", quality=88)
        return str(p)

    eval_sets: dict[str, list[dict[str, Any]]] = {
        "bn_htrd_real_test": [],
        "porcha_table_test": [],
        "bd_prescription_test": [],
    }
    held_sids: set[str] = set()

    # 1. Real full-page handwritten BN-HTRd from Reza2kn/bangla-ocr-double-benchmark
    api = HfApi()
    rfiles = sorted(
        f for f in api.list_repo_files("Reza2kn/bangla-ocr-double-benchmark", repo_type="dataset")
        if f.startswith("data/") and f.endswith(".parquet")
    )
    htrd_files = [f for f in rfiles if "bn_htrd-" in f][:6]
    for rel in htrd_files:
        if len(eval_sets["bn_htrd_real_test"]) >= eval_n:
            break
        lp = Path(hf_hub_download("Reza2kn/bangla-ocr-double-benchmark", rel, repo_type="dataset", local_dir=str(raw_dir)))
        tbl = pq.read_table(lp, columns=["image", "label", "source_id"])
        for ic, lbl, sid in zip(tbl.column("image").to_pylist(), tbl.column("label").to_pylist(), tbl.column("source_id").to_pylist()):
            raw_b = ic.get("bytes") if isinstance(ic, dict) else None
            txt = unicodedata.normalize("NFC", str(lbl or "")).strip()
            sid_s = str(sid or "").strip()
            if not raw_b or len(txt) < 12 or len(txt) > 1200 or sid_s in held_sids:
                continue
            im = Image.open(io.BytesIO(raw_b)).convert("RGB")
            held_sids.add(sid_s)
            eval_sets["bn_htrd_real_test"].append({
                "task": "htrd_real",
                "image_path": _save_img(im),
                "prompt": "Transcribe the complete handwritten Bangla text in this document image accurately in Unicode.",
                "target": txt,
            })
            if len(eval_sets["bn_htrd_real_test"]) >= eval_n:
                break
        del tbl
        lp.unlink(missing_ok=True)
        pa.default_memory_pool().release_unused()
        gc.collect()

    # 2. Deterministic held-out Prescriptions & Porcha HTML Tables (matching train_doc_v3.py seeds 99001 & 99002)
    fonts = discover_bangla_fonts()
    eval_rx_rng = random.Random(99001)
    for _ in range(eval_n):
        s = render_prescription_page(eval_rx_rng, fonts)
        eval_sets["bd_prescription_test"].append({
            "task": s["task"],
            "image_path": _save_img(s["image"]),
            "prompt": s["prompt"],
            "target": s["target"],
            "meta": s["meta"],
        })

    eval_pt_rng = random.Random(99002)
    for _ in range(eval_n):
        s = render_porcha_table_page(eval_pt_rng, fonts)
        eval_sets["porcha_table_test"].append({
            "task": s["task"],
            "image_path": _save_img(s["image"]),
            "prompt": s["prompt"],
            "target": s["target"],
            "meta": s["meta"],
        })

    for split_name, items in eval_sets.items():
        if not items:
            raise RuntimeError(f"Doc held-out split {split_name!r} built 0 items")

    manifest_p.write_text(
        json.dumps({"eval_n": eval_n, "eval": eval_sets}, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    print(f"[bench-v3] Doc eval ready: { {k: len(v) for k, v in eval_sets.items()} }", flush=True)
    return eval_sets


def evaluate_doc_baseline(
    model_id: str,
    eval_sets: dict[str, list[dict[str, Any]]],
    *,
    device: str,
    eval_n: int,
) -> dict[str, Any]:
    """Evaluate zero-shot 4-bit NF4 Qwen3-VL baseline using exact train_doc_v3.py metrics."""
    import jiwer
    import torch
    from PIL import Image
    from shobdo_v3.pharma_bd import verify_and_ground_medicine
    from transformers import AutoProcessor, BitsAndBytesConfig

    try:
        from transformers import Qwen3VLForConditionalGeneration as VLMCls
    except Exception:
        from transformers import AutoModelForImageTextToText as VLMCls

    t0 = time.monotonic()
    use_bf16 = bool(device == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8)
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if device == "cuda" else 0.0
    max_pixels = (1024 * 1024) if vram_gb >= 38 else ((768 * 768) if vram_gb >= 22 else (560 * 560))

    processor = None
    model = None
    try:
        processor = AutoProcessor.from_pretrained(model_id, min_pixels=256 * 256, max_pixels=max_pixels)
        if device == "cuda":
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
            model = VLMCls.from_pretrained(
                model_id,
                quantization_config=bnb_cfg,
                device_map="auto",
                attn_implementation="sdpa",
                low_cpu_mem_usage=True,
            )
        else:
            model = VLMCls.from_pretrained(model_id, torch_dtype=torch.float32, low_cpu_mem_usage=True)
            model.to(device)

        model.eval()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = True

        def _infer(img_path: str, prompt: str, max_new: int = 512) -> str:
            im = Image.open(img_path).convert("RGB")
            msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": prompt}]}]
            txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[txt], images=[im], return_tensors="pt", padding=True).to(device)
            with torch.inference_mode():
                out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
            gen = out[0, inputs["input_ids"].shape[1] :]
            return processor.decode(gen, skip_special_tokens=True).strip()

        metrics: dict[str, dict[str, Any]] = {}
        samples: list[dict[str, Any]] = []

        # Track 1: Real BN-HTRd
        if eval_sets.get("bn_htrd_real_test"):
            refs, hyps = [], []
            if device == "cuda":
                torch.cuda.synchronize()
            st = time.monotonic()
            for idx, it in enumerate(eval_sets["bn_htrd_real_test"][:eval_n]):
                pred = _infer(it["image_path"], it["prompt"], max_new=384)
                r = _norm_text(it["target"])
                h = _norm_text(pred) or "<empty>"
                refs.append(r)
                hyps.append(h)
                if idx < 2:
                    samples.append({"track": "bn_htrd_real_test", "gold": r[:240], "pred": h[:240]})
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = max(1e-6, time.monotonic() - st)
            metrics["bn_htrd_real_test"] = {
                "cer_pct": round(float(jiwer.cer(refs, hyps)) * 100.0, 2),
                "wer_pct": round(float(jiwer.wer(refs, hyps)) * 100.0, 2),
                "avg_latency_ms": round(elapsed * 1000.0 / max(len(refs), 1), 2),
                "n": len(refs),
            }

        # Track 2: Porcha HTML tables
        if eval_sets.get("porcha_table_test"):
            refs, hyps, f1s = [], [], []
            if device == "cuda":
                torch.cuda.synchronize()
            st = time.monotonic()
            for idx, it in enumerate(eval_sets["porcha_table_test"][:eval_n]):
                pred = _infer(it["image_path"], it["prompt"], max_new=512)
                r = _norm_text(it["target"])
                h = _norm_text(pred) or "<empty>"
                refs.append(r)
                hyps.append(h)
                f1s.append(_multiset_f1(_extract_html_cells(pred), _extract_html_cells(it["target"])))
                if idx < 2:
                    samples.append({"track": "porcha_table_test", "gold": r[:260], "pred": h[:260]})
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = max(1e-6, time.monotonic() - st)
            metrics["porcha_table_test"] = {
                "cer_pct": round(float(jiwer.cer(refs, hyps)) * 100.0, 2),
                "wer_pct": round(float(jiwer.wer(refs, hyps)) * 100.0, 2),
                "cell_f1": round(sum(f1s) / max(len(f1s), 1), 4),
                "avg_latency_ms": round(elapsed * 1000.0 / max(len(refs), 1), 2),
                "n": len(refs),
            }

        # Track 3: BD Prescription JSON + Brand F1 + Dosage F1
        if eval_sets.get("bd_prescription_test"):
            valid_json, brand_f1s, dosage_f1s = 0, [], []
            if device == "cuda":
                torch.cuda.synchronize()
            st = time.monotonic()
            rx_items = eval_sets["bd_prescription_test"][:eval_n]
            for idx, it in enumerate(rx_items):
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
                dosage_f1s.append(_multiset_f1(pred_dosages, gold_dosages))
                if idx < 2:
                    samples.append({"track": "bd_prescription_test", "gold": it["target"][:260], "pred": pred[:260]})
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = max(1e-6, time.monotonic() - st)
            n_rx = len(rx_items)
            metrics["bd_prescription_test"] = {
                "json_valid_pct": round(100.0 * valid_json / max(n_rx, 1), 2),
                "brand_f1": round(sum(brand_f1s) / max(len(brand_f1s), 1), 4),
                "dosage_f1": round(sum(dosage_f1s) / max(len(dosage_f1s), 1), 4),
                "avg_latency_ms": round(elapsed * 1000.0 / max(n_rx, 1), 2),
                "n": n_rx,
            }

        print(f"[bench-v3] Doc {model_id}: {json.dumps(metrics, ensure_ascii=False)}", flush=True)
        return {
            "status": "ok",
            "model_id": model_id,
            "quantization": "4bit-nf4" if device == "cuda" else "float32",
            "max_pixels": max_pixels,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "metrics": metrics,
            "samples": samples,
        }
    finally:
        del model, processor
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()


def _resolve_metrics_out_path(out_dir_arg: Path) -> Path:
    if out_dir_arg.suffix.lower() == ".json":
        out_dir_arg.parent.mkdir(parents=True, exist_ok=True)
        return out_dir_arg
    out_dir_arg.mkdir(parents=True, exist_ok=True)
    return out_dir_arg / "eval_metrics.json"


def _maybe_upload_baselines(metrics_path: Path, hf_repo: str) -> None:
    if not hf_repo.strip():
        return
    try:
        from huggingface_hub import HfApi, get_token

        if not get_token():
            print("[bench-v3] No HF token detected; skipping baselines_v3.json upload.", flush=True)
            return
        HfApi().upload_file(
            path_or_fileobj=str(metrics_path),
            path_in_repo="baselines_v3.json",
            repo_id=hf_repo.strip(),
            commit_message="shobdo-v3 baselines_v3.json",
        )
        print(f"[bench-v3] Uploaded baselines_v3.json -> {hf_repo.strip()}", flush=True)
    except Exception as exc:
        print(f"[bench-v3] Warning: optional HF upload failed ({exc})", flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval-n-asr", type=int, default=100, help="Utterances per held-out ASR split (default: 100)")
    p.add_argument("--eval-n-doc", type=int, default=15, help="Pages per held-out Doc split (default: 15)")
    p.add_argument(
        "--asr-baselines",
        default=DEFAULT_ASR_BASELINES,
        help=f"Comma-separated ASR baseline HF IDs (default: {DEFAULT_ASR_BASELINES})",
    )
    p.add_argument("--doc-baseline", default=DEFAULT_DOC_BASELINE, help=f"Base VLM ID (default: {DEFAULT_DOC_BASELINE})")
    p.add_argument("--skip-doc", action="store_true", help="Skip Qwen3-VL-4B-Instruct zero-shot Doc baseline")
    p.add_argument("--hf-repo", default=DEFAULT_HF_REPO, help=f"HF repo for optional baselines_v3.json upload (default: {DEFAULT_HF_REPO})")
    p.add_argument("--no-upload", action="store_true", help="Do not upload baselines_v3.json to HF Hub")
    p.add_argument("--out-dir", type=Path, default=Path("/content/v3_out"), help="Output directory or JSON file path (default: /content/v3_out)")
    p.add_argument("--cache-dir", type=Path, default=Path("/content/v3_bench_cache"), help="Eval dataset cache dir (default: /content/v3_bench_cache)")
    p.add_argument("--batch-size", type=int, default=0, help="ASR batch size override (0 = auto from GPU VRAM)")
    p.add_argument("--extra-sota-baselines", action="store_true", help="Benchmark BanglaASR, Kaggle 1st-place tugstugi, whisper-large-v3, and Qwen3-ASR-1.7B across all 5 splits.")
    p.add_argument("--all-5-splits", action="store_true", help="Evaluate on all 5 locked held-out splits without adding EXTRA_SOTA_BASELINES.")
    p.add_argument("--no-install", action="store_true", help="Skip automatic pip/apt dependency checks")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    asr_models = [m.strip() for m in str(args.asr_baselines).split(",") if m.strip()]
    if args.extra_sota_baselines:
        for em in EXTRA_SOTA_BASELINES.split(","):
            em_s = em.strip()
            if em_s and em_s not in asr_models:
                asr_models.append(em_s)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "qwen-asr"], check=False)
    if asr_models and args.eval_n_asr < 1:
        raise SystemExit("--eval-n-asr must be >= 1 when ASR baselines are enabled")
    if not args.skip_doc and args.eval_n_doc < 1:
        raise SystemExit("--eval-n-doc must be >= 1 when Doc baseline is enabled")

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    if not args.no_install:
        _ensure_deps(skip_doc=bool(args.skip_doc))

    import torch

    if not args.no_install and any("indic-conformer" in m.lower() for m in asr_models):
        ort_pkg = "onnxruntime-gpu" if torch.cuda.is_available() else "onnxruntime"
        res_ort = subprocess.run([sys.executable, "-m", "pip", "install", "-q", ort_pkg], check=False)
        if res_ort.returncode != 0 and ort_pkg != "onnxruntime":
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnxruntime"], check=False)

    t_start = time.monotonic()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = bool(device == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8)
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device == "cuda" else torch.float32)
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if device == "cuda" else 0.0
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    bs = args.batch_size if args.batch_size > 0 else (16 if vram_gb >= 38 else (8 if vram_gb >= 22 else 4))

    print(f"[bench-v3] device={device} gpu={gpu_name} vram={vram_gb:.1f}GB dtype={dtype} asr_bs={bs}", flush=True)

    asr_results: dict[str, Any] = {}
    if asr_models:
        asr_eval_sets = build_asr_eval_sets(args.cache_dir, eval_n=args.eval_n_asr, include_all_splits=bool(args.extra_sota_baselines or args.all_5_splits))
        for model_id in asr_models:
            try:
                asr_results[model_id] = evaluate_asr_baseline(
                    model_id,
                    asr_eval_sets,
                    device=device,
                    dtype=dtype,
                    batch_size=bs,
                )
            except Exception as exc:
                print(f"[bench-v3] ERROR evaluating ASR {model_id}: {exc}", flush=True)
                asr_results[model_id] = {"status": "error", "model_id": model_id, "error": str(exc)}

    doc_results: dict[str, Any] = {}
    if not args.skip_doc:
        try:
            doc_eval_sets = build_doc_eval_sets(args.cache_dir, eval_n=args.eval_n_doc)
            doc_results[args.doc_baseline] = evaluate_doc_baseline(
                args.doc_baseline,
                doc_eval_sets,
                device=device,
                eval_n=args.eval_n_doc,
            )
        except Exception as exc:
            print(f"[bench-v3] ERROR evaluating Doc {args.doc_baseline}: {exc}", flush=True)
            doc_results[args.doc_baseline] = {"status": "error", "model_id": args.doc_baseline, "error": str(exc)}

    payload = _sanitize_finite({
        "track": "baselines",
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": {
            "python": sys.version.split()[0],
            "device": device,
            "gpu": gpu_name,
            "vram_gb": round(vram_gb, 2),
            "dtype": str(dtype),
            "elapsed_s": round(time.monotonic() - t_start, 2),
        },
        "config": {
            "eval_n_asr": args.eval_n_asr,
            "eval_n_doc": args.eval_n_doc,
            "asr_baselines": asr_models,
            "doc_baseline": None if args.skip_doc else args.doc_baseline,
            "skip_doc": bool(args.skip_doc),
        },
        "asr": asr_results,
        "doc": doc_results,
    })

    metrics_path = _resolve_metrics_out_path(args.out_dir)
    metrics_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"[bench-v3] Wrote strict finite JSON -> {metrics_path}", flush=True)

    # Also mirror to default /content/v3_out/eval_metrics.json if invoked via launch_v3_job.py with custom --out-dir
    colab_default = Path("/content/v3_out/eval_metrics.json")
    if Path("/content").is_dir() and metrics_path.resolve() != colab_default.resolve():
        colab_default.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(metrics_path, colab_default)

    if not args.no_upload:
        _maybe_upload_baselines(metrics_path, args.hf_repo)

    ok_count = sum(1 for v in (*asr_results.values(), *doc_results.values()) if v.get("status") == "ok")
    requested_count = len(asr_models) + (0 if args.skip_doc else 1)
    if requested_count > 0 and ok_count == 0:
        print("[bench-v3] All requested baseline evaluations failed.", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
