#!/usr/bin/env python3
"""Shobdo-ASR-v3: Flagship Bangla/Banglish/Dialect Whisper-large-v3-turbo training on Colab GPUs."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import gc
import io
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tarfile
import time
import unicodedata
from typing import Any


def _ensure_deps() -> None:
    pkgs = ["transformers>=4.49,<5", "peft", "accelerate", "soundfile", "librosa", "jiwer", "pyarrow", "huggingface_hub", "scipy"]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


_PUNCT_RE = re.compile(r"[।॥,.?!;:'\"`´‘’“”„‟«»()\[\]{}\-—–/\\]+")


def normalize_eval_text(text: str) -> str:
    t = unicodedata.normalize("NFC", str(text or ""))
    t = _PUNCT_RE.sub(" ", t)
    return " ".join(t.split()).strip()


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
    # 300-3400 Hz telephony bandpass
    sos = butter(4, [300.0, 3400.0], btype="bandpass", fs=16000.0, output="sos")
    x = sosfilt(sos, x).astype(np.float32)
    # Deterministic noise injection at snr_db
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

    return np.load(path, allow_pickle=False).astype(np.float32) / 32767.0


def build_datasets(cache_dir: Path, *, max_subak_shards: int = 16, max_ben10: int = 5000, max_cv: int = 4500, max_indictts: int = 5000) -> dict[str, Any]:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    raw_tmp = cache_dir / "_raw"
    audio_dir = cache_dir / "pcm"
    raw_tmp.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = cache_dir / "manifest.json"
    if manifest_path.is_file():
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    eval_sets: dict[str, list[dict[str, Any]]] = {"fleurs_bn_test": [], "subakko_bd_test": [], "subakko_noisy_5db": []}
    held_texts: set[str] = set()
    uid = 0

    def _add_item(dst: list[dict[str, Any]], wav, text: str, source: str, dur: float, is_eval: bool = False) -> None:
        nonlocal uid
        norm = normalize_eval_text(text)
        if not norm or len(norm) < 2:
            return
        fp = audio_dir / f"u_{uid:07d}.npy"
        uid += 1
        _save_pcm16(fp, wav)
        dst.append({"path": str(fp), "text": unicodedata.normalize("NFC", text.strip()), "norm": norm, "dur": round(dur, 2), "source": source})
        if is_eval:
            held_texts.add(norm)

    # 1. Held-out FLEURS bn_in test
    print("[asr-v3] Loading google/fleurs bn_in test...", flush=True)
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
                _add_item(eval_sets["fleurs_bn_test"], wav, txt, "fleurs_bn_test", dur, is_eval=True)
        if len(eval_sets["fleurs_bn_test"]) >= 200:
            break
    del tbl
    fl_pq.unlink(missing_ok=True)
    print(f"[asr-v3] fleurs_bn_test: {len(eval_sets['fleurs_bn_test'])} utts", flush=True)

    # 2. SUBAK.KO test + noisy 5 dB telephony
    sub_files = sorted(f for f in api.list_repo_files("SUST-CSE-Speech/SUBAK.KO", repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet"))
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
                    _add_item(eval_sets["subakko_bd_test"], wav, txt, "subakko_bd_test", dur, is_eval=True)
                    nwav = _apply_telephony_noise(wav, noisy_rng, snr_db=5.0)
                    _add_item(eval_sets["subakko_noisy_5db"], nwav, txt, "subakko_noisy_5db", dur, is_eval=True)
            if len(eval_sets["subakko_bd_test"]) >= 200:
                break
        del tbl
        lp.unlink(missing_ok=True)
    print(f"[asr-v3] subakko_bd_test: {len(eval_sets['subakko_bd_test'])} utts (+ noisy 5dB)", flush=True)

    train_items: list[dict[str, Any]] = []

    def _safe_add_train(wav, text: str, source: str, dur: float) -> bool:
        norm = normalize_eval_text(text)
        if not norm or norm in held_texts or len(norm) < 3:
            return False
        _add_item(train_items, wav, text, source, dur, is_eval=False)
        return True

    # 3. SUBAK.KO train shards
    for si, rel in enumerate([f for f in sub_files if "/train-" in f][:max_subak_shards], 1):
        lp = Path(hf_hub_download("SUST-CSE-Speech/SUBAK.KO", rel, repo_type="dataset", local_dir=str(raw_tmp)))
        tbl = pq.read_table(lp)
        for row in tbl.to_pylist():
            if "yt" in str(row.get("file_path") or "").lower():
                continue
            txt, aud = str(row.get("transcription") or row.get("text") or ""), row.get("audio")
            if txt and isinstance(aud, dict) and aud.get("bytes"):
                wav, dur = _decode_wav_bytes(aud["bytes"])
                if wav is not None:
                    _safe_add_train(wav, txt, "subakko", dur)
        del tbl
        lp.unlink(missing_ok=True)
        pa.default_memory_pool().release_unused()
        gc.collect()
        if si % 4 == 0 or si == max_subak_shards:
            print(f"[asr-v3] SUBAK.KO shard {si}/{max_subak_shards}: train={len(train_items)}", flush=True)

    # 4. SPRINGLab/IndicTTS_Bengali
    ind_files = sorted(f for f in api.list_repo_files("SPRINGLab/IndicTTS_Bengali", repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet"))
    ind_added = 0
    for rel in ind_files:
        if ind_added >= max_indictts:
            break
        lp = Path(hf_hub_download("SPRINGLab/IndicTTS_Bengali", rel, repo_type="dataset", local_dir=str(raw_tmp)))
        tbl = pq.read_table(lp, columns=["text", "audio"])
        for txt_raw, aud in zip(tbl.column("text").to_pylist(), tbl.column("audio").to_pylist()):
            if ind_added >= max_indictts:
                break
            if txt_raw and isinstance(aud, dict) and aud.get("bytes"):
                wav, dur = _decode_wav_bytes(aud["bytes"])
                if wav is not None and _safe_add_train(wav, str(txt_raw), "indictts", dur):
                    ind_added += 1
        del tbl
        lp.unlink(missing_ok=True)
    print(f"[asr-v3] IndicTTS added={ind_added} (total={len(train_items)})", flush=True)

    # 5. bengaliAI/Ben-10 regional BD dialects
    try:
        wav_map = {fn.split("/")[-1]: fn for fn in api.list_repo_files("bengaliAI/Ben-10", repo_type="dataset") if (fn.startswith("train/folder_1/") or fn.startswith("train/folder_2/")) and fn.endswith(".wav")}
        pairs: list[tuple[str, str]] = []
        for csv_rel in ("train/folder_1/train.csv", "train/folder_2/train.csv"):
            try:
                cp = Path(hf_hub_download("bengaliAI/Ben-10", csv_rel, repo_type="dataset", local_dir=str(raw_tmp)))
                for row in csv.DictReader(io.StringIO(cp.read_text(encoding="utf-8-sig", errors="replace"))):
                    fn = str(row.get("filename") or row.get("file") or row.get("path") or "").split("/")[-1]
                    txt = re.sub(r"<[^>]+>", " ", str(row.get("sentence") or row.get("text") or row.get("transcript") or ""))
                    txt = " ".join(txt.split()).strip()
                    if fn in wav_map and len(txt) >= 3 and normalize_eval_text(txt) not in held_texts:
                        pairs.append((wav_map[fn], txt))
                cp.unlink(missing_ok=True)
            except Exception:
                continue
        random.Random(20261217).shuffle(pairs)
        pairs = pairs[: int(max_ben10 * 1.2)]

        def _fetch(pair: tuple[str, str]):
            try:
                wp = Path(hf_hub_download("bengaliAI/Ben-10", pair[0], repo_type="dataset", local_dir=str(raw_tmp)))
                raw = wp.read_bytes()
                wp.unlink(missing_ok=True)
                wav, dur = _decode_wav_bytes(raw)
                return (wav, pair[1], dur) if wav is not None else None
            except Exception:
                return None

        b10_added = 0
        with ThreadPoolExecutor(max_workers=10) as pool:
            for fut in as_completed([pool.submit(_fetch, pr) for pr in pairs]):
                res = fut.result()
                if res is not None and b10_added < max_ben10:
                    if _safe_add_train(res[0], res[1], "ben10", res[2]):
                        b10_added += 1
        print(f"[asr-v3] Ben-10 added={b10_added} (total={len(train_items)})", flush=True)
    except Exception as e:
        print(f"[asr-v3] Ben-10 skip warning: {e}", flush=True)

    # 6. fsicoli/common_voice_17_0 bn validated
    try:
        cv_added = 0
        tsv_p = Path(hf_hub_download("fsicoli/common_voice_17_0", "transcript/bn/validated.tsv", repo_type="dataset", local_dir=str(raw_tmp)))
        cv_map: dict[str, str] = {}
        for row in csv.DictReader(io.StringIO(tsv_p.read_text(encoding="utf-8", errors="replace")), delimiter="\t"):
            p_bn = str(row.get("path") or "").split("/")[-1]
            sent = str(row.get("sentence") or "").strip()
            if p_bn and sent and normalize_eval_text(sent) not in held_texts:
                cv_map[p_bn] = sent
        tsv_p.unlink(missing_ok=True)
        cv_tars = sorted(f for f in api.list_repo_files("fsicoli/common_voice_17_0", repo_type="dataset") if f.startswith("audio/bn/validated/") and f.endswith(".tar"))
        for tar_rel in cv_tars:
            if cv_added >= max_cv:
                break
            tp = Path(hf_hub_download("fsicoli/common_voice_17_0", tar_rel, repo_type="dataset", local_dir=str(raw_tmp)))
            with tarfile.open(tp, "r:*") as tf:
                for mem in tf:
                    if cv_added >= max_cv:
                        break
                    if not mem.isfile():
                        continue
                    bn = mem.name.split("/")[-1]
                    if bn in cv_map:
                        fobj = tf.extractfile(mem)
                        if fobj is not None:
                            wav, dur = _decode_wav_bytes(fobj.read())
                            if wav is not None and _safe_add_train(wav, cv_map[bn], "common_voice", dur):
                                cv_added += 1
            tp.unlink(missing_ok=True)
        print(f"[asr-v3] CommonVoice bn added={cv_added} (total={len(train_items)})", flush=True)
    except Exception as e:
        print(f"[asr-v3] CommonVoice skip warning: {e}", flush=True)

    manifest = {"train": train_items, "eval": eval_sets}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return manifest


def evaluate_model(model, processor, eval_sets: dict[str, list[dict[str, Any]]], *, device: str, dtype, batch_size: int = 8) -> dict[str, dict[str, float]]:
    import jiwer
    import torch

    model.eval()
    was_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = True
    results: dict[str, dict[str, float]] = {}
    for name, items in eval_sets.items():
        refs, hyps = [], []
        for i in range(0, len(items), batch_size):
            batch = items[i : i + batch_size]
            wavs = [_load_pcm16(Path(it["path"])) for it in batch]
            feats = processor.feature_extractor(wavs, sampling_rate=16000, return_tensors="pt").input_features.to(device=device, dtype=dtype)
            with torch.inference_mode():
                gen = model.generate(input_features=feats, language="bn", task="transcribe", max_new_tokens=192)
            texts = processor.batch_decode(gen, skip_special_tokens=True)
            for it, hyp in zip(batch, texts):
                r = it["norm"]
                h = normalize_eval_text(hyp) or "<empty>"
                refs.append(r)
                hyps.append(h)
        wer = float(jiwer.wer(refs, hyps)) * 100.0
        cer = float(jiwer.cer(refs, hyps)) * 100.0
        results[name] = {"wer_pct": round(wer, 2), "cer_pct": round(cer, 2), "n": len(refs)}
    model.config.use_cache = was_cache
    model.train()
    return results


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hf-repo", default="muhib-karim/shobdo-v3-asr")
    p.add_argument("--base-model", default="openai/whisper-large-v3-turbo")
    p.add_argument("--max-steps", type=int, default=2000)
    p.add_argument("--max-minutes", type=float, default=300.0)
    p.add_argument("--eval-every", type=int, default=250)
    args = p.parse_args()

    _ensure_deps()
    import numpy as np
    import torch
    from huggingface_hub import HfApi
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import WhisperForConditionalGeneration, WhisperProcessor, get_cosine_schedule_with_warmup

    t_start = time.monotonic()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = bool(device == "cuda" and torch.cuda.is_bf16_supported())
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device == "cuda" else torch.float32)
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if device == "cuda" else 0.0
    bs = 16 if vram_gb >= 38 else (8 if vram_gb >= 22 else 4)
    grad_accum = max(1, 32 // bs)
    lora_r = 64 if vram_gb >= 38 else (48 if vram_gb >= 22 else 32)
    print(f"[asr-v3] device={device} vram={vram_gb:.1f}GB dtype={dtype} bs={bs} grad_accum={grad_accum} lora_r={lora_r}", flush=True)

    cache_dir = Path("/content/v3_asr_cache")
    out_dir = Path("/content/v3_out")
    ckpt_dir = out_dir / "checkpoint"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    manifest = build_datasets(cache_dir)
    train_items = list(manifest["train"])
    eval_sets = manifest["eval"]
    print(f"[asr-v3] Dataset ready: train={len(train_items)}, eval={ {k: len(v) for k, v in eval_sets.items()} }", flush=True)

    processor = WhisperProcessor.from_pretrained(args.base_model, language="bn", task="transcribe")
    base = WhisperForConditionalGeneration.from_pretrained(args.base_model, torch_dtype=dtype)
    base.generation_config.language = "bn"
    base.generation_config.task = "transcribe"
    base.generation_config.forced_decoder_ids = None

    api = HfApi()
    resumed_step = 0
    try:
        rfiles = set(api.list_repo_files(args.hf_repo))
        if "adapter_config.json" in rfiles:
            from huggingface_hub import snapshot_download
            snap = snapshot_download(args.hf_repo, local_dir=str(ckpt_dir / "resume"))
            model = PeftModel.from_pretrained(base, snap, is_trainable=True)
            if (Path(snap) / "eval_metrics.json").is_file():
                prev = json.loads((Path(snap) / "eval_metrics.json").read_text())
                resumed_step = int(prev.get("step", 0))
            print(f"[asr-v3] Resumed LoRA adapter from {args.hf_repo} at step={resumed_step}", flush=True)
        else:
            raise FileNotFoundError("no adapter")
    except Exception:
        lcfg = LoraConfig(r=lora_r, lora_alpha=lora_r * 2, target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"], lora_dropout=0.05, bias="none")
        model = get_peft_model(base, lcfg)

    model.to(device)
    model.enable_input_require_grads()
    # Whisper encoder starts at frozen conv1/conv2; force requires_grad into transformer blocks for gradient checkpointing
    try:
        enc_conv2 = model.base_model.model.model.encoder.conv2
        enc_conv2.register_forward_hook(lambda _m, _in, out: out.requires_grad_(True) if isinstance(out, torch.Tensor) else out)
    except Exception:
        pass
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False

    def _upload_state(step: int, metrics_history: list[dict[str, Any]], best_fleurs: float) -> None:
        payload = {
            "track": "asr",
            "base_model": args.base_model,
            "step": step,
            "best_fleurs_wer_pct": best_fleurs,
            "latest": metrics_history[-1] if metrics_history else {},
            "history": metrics_history,
        }
        (out_dir / "eval_metrics.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        save_dir = ckpt_dir / "latest"
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(save_dir)
        processor.save_pretrained(save_dir)
        (save_dir / "eval_metrics.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        api.upload_folder(folder_path=str(save_dir), repo_id=args.hf_repo, commit_message=f"shobdo-v3-asr step {step}")
        print(f"[asr-v3] Pushed checkpoint + metrics to {args.hf_repo} at step={step}", flush=True)

    history: list[dict[str, Any]] = []
    step0 = evaluate_model(model, processor, eval_sets, device=device, dtype=dtype, batch_size=max(4, bs))
    print(f"[asr-v3] STEP 0 BASELINE: {json.dumps(step0)}", flush=True)
    history.append({"step": resumed_step, "elapsed_s": round(time.monotonic() - t_start, 1), "metrics": step0})
    best_wer = step0["fleurs_bn_test"]["wer_pct"]
    _upload_state(resumed_step, history, best_wer)

    # Whisper prompt prefix tokens: <|startoftranscript|><|bn|><|transcribe|><|notimestamps|>
    prompt_ids = processor.get_decoder_prompt_ids(language="bn", task="transcribe")
    sot_id = int(model.config.decoder_start_token_id)
    prefix_tokens = [sot_id] + [tid for _, tid in prompt_ids]
    eos_id = int(processor.tokenizer.eos_token_id)
    pad_id = int(processor.tokenizer.pad_token_id if processor.tokenizer.pad_token_id is not None else eos_id)

    trainable = [p_ for p_ in model.parameters() if p_.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=3e-4, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=min(120, args.max_steps // 10), num_training_steps=args.max_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and dtype == torch.float16))

    rng = random.Random(20261217 + resumed_step)
    model.train()
    step = resumed_step
    running_loss = 0.0
    optimizer.zero_grad(set_to_none=True)

    while step < args.max_steps and ((time.monotonic() - t_start) / 60.0) < args.max_minutes:
        step += 1
        for micro in range(grad_accum):
            batch_items = [train_items[rng.randrange(len(train_items))] for _ in range(bs)]
            wavs = []
            tok_seqs = []
            for it in batch_items:
                w = _load_pcm16(Path(it["path"]))
                if rng.random() < 0.45:
                    w = _apply_telephony_noise(w, rng, snr_db=rng.uniform(3.0, 18.0))
                wavs.append(w)
                ids = processor.tokenizer(it["text"], add_special_tokens=False).input_ids[:200]
                seq = prefix_tokens + ids + [eos_id]
                tok_seqs.append(seq)
            feats = processor.feature_extractor(wavs, sampling_rate=16000, return_tensors="pt").input_features.to(device=device, dtype=dtype)
            # SpecAugment-style light freq/time masking on mels during training
            if rng.random() < 0.40:
                f0 = rng.randint(0, 108)
                feats[:, f0 : f0 + rng.randint(4, 16), :] = 0
                t0 = rng.randint(0, 2600)
                feats[:, :, t0 : t0 + rng.randint(20, 80)] = 0
            max_l = max(len(s) for s in tok_seqs)
            dec_in = torch.full((bs, max_l - 1), pad_id, dtype=torch.long)
            labels = torch.full((bs, max_l - 1), -100, dtype=torch.long)
            plen = len(prefix_tokens) - 1
            for bi, s in enumerate(tok_seqs):
                dec_in[bi, : len(s) - 1] = torch.tensor(s[:-1], dtype=torch.long)
                labels[bi, plen : len(s) - 1] = torch.tensor(s[plen + 1 :], dtype=torch.long)
            dec_in = dec_in.to(device)
            labels = labels.to(device)

            with torch.amp.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
                out = model(input_features=feats, decoder_input_ids=dec_in, labels=labels)
                loss = out.loss / grad_accum
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            running_loss += float(loss.item())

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

        if step % 25 == 0:
            avg_l = running_loss / 25.0
            running_loss = 0.0
            print(f"[asr-v3] step={step}/{args.max_steps} loss={avg_l:.4f} lr={sched.get_last_lr()[0]:.2e} elapsed={time.monotonic()-t_start:.0f}s", flush=True)

        if step % args.eval_every == 0 or step >= args.max_steps or ((time.monotonic() - t_start) / 60.0) >= args.max_minutes:
            ev = evaluate_model(model, processor, eval_sets, device=device, dtype=dtype, batch_size=max(4, bs))
            print(f"[asr-v3] EVAL step={step}: {json.dumps(ev)}", flush=True)
            history.append({"step": step, "elapsed_s": round(time.monotonic() - t_start, 1), "metrics": ev})
            cur_wer = ev["fleurs_bn_test"]["wer_pct"]
            if cur_wer <= best_wer:
                best_wer = cur_wer
                best_dir = ckpt_dir / "best"
                best_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(best_dir)
                processor.save_pretrained(best_dir)
            _upload_state(step, history, best_wer)

    print("[asr-v3] DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
