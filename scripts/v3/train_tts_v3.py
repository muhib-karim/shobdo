#!/usr/bin/env python3
"""Shobdo-TTS-v3: Qwen3-TTS Bangla + Bilingual Voice Cloning Training & Round-Trip Eval."""

from __future__ import annotations

import argparse
import gc
import io
import json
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


def _ensure_deps() -> Path:
    subprocess.run(["bash", "-lc", "apt-get update -qq && apt-get install -y -qq sox libsox-fmt-all ffmpeg git"], check=False)
    qwen_dir = Path("/content/Qwen3-TTS")
    if not qwen_dir.is_dir():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/QwenLM/Qwen3-TTS.git", str(qwen_dir)], check=True)
    pkgs = ["transformers==4.57.3", "accelerate==1.12.0", "bitsandbytes", "soundfile", "librosa", "pyarrow", "huggingface_hub", "jiwer", "einops", "sox", "safetensors"]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(qwen_dir)], check=True)
    return qwen_dir


def _decode_24k(raw_bytes: bytes, min_sec: float = 2.0, max_sec: float = 10.5):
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


def build_tts_dataset(cache_dir: Path, *, qwen_dir: Path, max_subak: int = 3500, max_indictts: int = 1500) -> dict[str, Any]:
    import pyarrow as pa
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import HfApi, hf_hub_download

    codes_jsonl = cache_dir / "train_with_codes.jsonl"
    meta_json = cache_dir / "tts_meta.json"
    if codes_jsonl.is_file() and meta_json.is_file():
        return json.loads(meta_json.read_text(encoding="utf-8"))

    wav_dir = cache_dir / "wavs"
    ref_dir = cache_dir / "refs"
    raw_dir = cache_dir / "_raw"
    for d in (wav_dir, ref_dir, raw_dir):
        d.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    sub_files = sorted(f for f in api.list_repo_files("SUST-CSE-Speech/SUBAK.KO", repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet"))

    # 1. Extract 2 clean held-out BD reference speakers from SUBAK.KO test split (never in train)
    eval_refs: list[dict[str, str]] = []
    held_norms: set[str] = set()
    test_p = Path(hf_hub_download("SUST-CSE-Speech/SUBAK.KO", [f for f in sub_files if "/test-" in f][0], repo_type="dataset", local_dir=str(raw_dir)))
    tbl = pq.read_table(test_p)
    for row in tbl.to_pylist():
        txt = normalize_text(str(row.get("transcription") or row.get("text") or ""))
        aud = row.get("audio")
        if txt and isinstance(aud, dict) and aud.get("bytes"):
            wav, dur = _decode_24k(aud["bytes"], min_sec=3.2, max_sec=6.5)
            if wav is not None:
                rp = ref_dir / f"eval_bd_ref_{len(eval_refs)}.wav"
                sf.write(rp, wav, 24000, subtype="PCM_16")
                eval_refs.append({"path": str(rp), "ref_text": txt})
                held_norms.add(txt)
        if len(eval_refs) >= 2:
            break
    del tbl
    test_p.unlink(missing_ok=True)
    assert len(eval_refs) >= 1, "Failed to extract held-out BD reference audio"

    # 2. Extract training utterances from SUBAK.KO train shards + IndicTTS
    rows_raw: list[dict[str, Any]] = []
    uid = 0
    bd_anchor: str | None = None
    in_anchor: str | None = None

    for rel in [f for f in sub_files if "/train-" in f][:8]:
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
            uid += 1
            sf.write(wp, wav, 24000, subtype="PCM_16")
            if bd_anchor is None and 3.0 <= dur <= 6.0:
                bd_anchor = str(wp)
            rows_raw.append({"audio": str(wp), "text": txt, "ref_audio": bd_anchor or str(wp)})
        del tbl
        lp.unlink(missing_ok=True)
        pa.default_memory_pool().release_unused()
        gc.collect()
    print(f"[tts-v3] SUBAK.KO extracted: {len(rows_raw)} utts", flush=True)

    ind_files = sorted(f for f in api.list_repo_files("SPRINGLab/IndicTTS_Bengali", repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet"))
    ind_added = 0
    for rel in ind_files[:8]:
        if ind_added >= max_indictts:
            break
        lp = Path(hf_hub_download("SPRINGLab/IndicTTS_Bengali", rel, repo_type="dataset", local_dir=str(raw_dir)))
        tbl = pq.read_table(lp, columns=["text", "audio"])
        for txt_raw, aud in zip(tbl.column("text").to_pylist(), tbl.column("audio").to_pylist()):
            if ind_added >= max_indictts:
                break
            txt = normalize_text(str(txt_raw or ""))
            if len(txt) < 6 or txt in held_norms or not isinstance(aud, dict) or not aud.get("bytes"):
                continue
            wav, dur = _decode_24k(aud["bytes"])
            if wav is None:
                continue
            wp = wav_dir / f"in_{uid:06d}.wav"
            uid += 1
            sf.write(wp, wav, 24000, subtype="PCM_16")
            if in_anchor is None and 3.0 <= dur <= 6.0:
                in_anchor = str(wp)
            rows_raw.append({"audio": str(wp), "text": txt, "ref_audio": in_anchor or str(wp)})
            ind_added += 1
        del tbl
        lp.unlink(missing_ok=True)
    print(f"[tts-v3] IndicTTS extracted: {ind_added} (total={len(rows_raw)})", flush=True)

    raw_jsonl = cache_dir / "train_raw.jsonl"
    with raw_jsonl.open("w", encoding="utf-8") as fh:
        for r in rows_raw:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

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
    meta = {"num_samples": len(rows_raw), "eval_refs": eval_refs, "codes_jsonl": str(codes_jsonl)}
    meta_json.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


_EVAL_PROMPTS: tuple[str, ...] = (
    "আমি বাংলায় কথা বলছি এবং এটি বাংলাদেশের মানুষের জন্য তৈরি কৃত্রিম কণ্ঠস্বর।",
    "আজ ঢাকায় হালকা বৃষ্টি হচ্ছে, তবে বিকেলে আবহাওয়া ভালো থাকবে।",
    "আপনার বিকাশ অ্যাকাউন্টের পাসওয়ার্ড কখনো কারও সাথে শেয়ার করবেন না।",
    normalize_text("৳১,২৫০ টাকা আগামী ২৬শে মার্চের মধ্যে পরিশোধ করতে হবে।"),
    schedule_to_spoken_bangla([
        {"brand": "Napa", "strength": "500mg", "dosage": "1+0+1", "timing": "খাওয়ার পর", "duration": "৫ দিন"},
        {"brand": "Sergel", "strength": "20mg", "dosage": "1+0+0", "timing": "খাওয়ার আগে", "duration": "১৪ দিন"},
    ]),
    "সিলেট ও চট্টগ্রামের আঞ্চলিক উচ্চারণ বুঝতে পারা এখন আরও সহজ হবে।",
)


def evaluate_tts(qwen3tts, eval_refs: list[dict[str, str]], sample_dir: Path, *, whisper_proc, whisper_model, device: str) -> dict[str, Any]:
    import jiwer
    import librosa
    import numpy as np
    import soundfile as sf
    import torch

    sample_dir.mkdir(parents=True, exist_ok=True)
    qwen3tts.model.eval()
    refs_txt, hyps_txt = [], []
    wav_paths: list[str] = []

    punct_re = re.compile(r"[।॥,.?!;:'\"`´‘’“”„‟«»()\[\]{}\-—–/\\]+")
    def _clean(s: str) -> str:
        return " ".join(punct_re.sub(" ", unicodedata.normalize("NFC", s)).split()).strip()

    for idx, prompt in enumerate(_EVAL_PROMPTS):
        ref = eval_refs[idx % len(eval_refs)]
        try:
            wavs, sr = qwen3tts.generate_voice_clone(
                text=prompt,
                language="Auto",
                ref_audio=ref["path"],
                x_vector_only_mode=True,
                max_new_tokens=512,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.08,
            )
            wav = np.asarray(wavs[0], dtype=np.float32)
            out_w = sample_dir / f"sample_{idx:02d}.wav"
            sf.write(out_w, wav, sr, subtype="PCM_16")
            wav_paths.append(str(out_w))

            wav16 = librosa.resample(wav, orig_sr=sr, target_sr=16000) if sr != 16000 else wav
            feats = whisper_proc.feature_extractor(wav16, sampling_rate=16000, return_tensors="pt").input_features.to(
                device=whisper_model.device, dtype=whisper_model.dtype
            )
            with torch.inference_mode():
                gen = whisper_model.generate(input_features=feats, language="bn", task="transcribe", max_new_tokens=160)
            hyp = whisper_proc.batch_decode(gen, skip_special_tokens=True)[0]
            refs_txt.append(_clean(prompt))
            hyps_txt.append(_clean(hyp) or "<empty>")
        except Exception as e:
            print(f"[tts-v3] Eval sample {idx} error: {e}", flush=True)
            refs_txt.append(_clean(prompt))
            hyps_txt.append("<error>")

    wer = float(jiwer.wer(refs_txt, hyps_txt)) * 100.0
    cer = float(jiwer.cer(refs_txt, hyps_txt)) * 100.0
    qwen3tts.model.train()
    return {
        "roundtrip_wer_pct": round(wer, 2),
        "roundtrip_cer_pct": round(cer, 2),
        "n_samples": len(wav_paths),
        "pairs": [{"ref": r, "hyp": h} for r, h in zip(refs_txt, hyps_txt)],
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hf-repo", default="muhib-karim/shobdo-v3-tts")
    p.add_argument("--num-epochs", type=int, default=4)
    p.add_argument("--max-minutes", type=float, default=300.0)
    args = p.parse_args()

    qwen_dir = _ensure_deps()
    sys.path.insert(0, str(qwen_dir / "finetuning"))

    import torch
    from accelerate import Accelerator
    from dataset import TTSDataset
    from huggingface_hub import HfApi, snapshot_download
    from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel
    from safetensors.torch import save_file
    from torch.utils.data import DataLoader
    from transformers import AutoConfig, WhisperForConditionalGeneration, WhisperProcessor

    t_start = time.monotonic()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = bool(device == "cuda" and torch.cuda.is_bf16_supported())
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if device == "cuda" else 0.0
    base_model = "Qwen/Qwen3-TTS-12Hz-1.7B-Base" if vram_gb >= 30.0 else "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
    bs = 2 if vram_gb >= 30.0 else 1
    grad_accum = 4 if vram_gb >= 30.0 else 8
    print(f"[tts-v3] device={device} vram={vram_gb:.1f}GB bf16={use_bf16} base={base_model} bs={bs} grad_accum={grad_accum}", flush=True)

    cache_dir = Path("/content/v3_tts_cache")
    base_local = Path("/content/v3_tts_base")
    out_dir = Path("/content/v3_out")
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = build_tts_dataset(cache_dir, qwen_dir=qwen_dir)
    train_data = [json.loads(line) for line in Path(meta["codes_jsonl"]).read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"[tts-v3] Encoded training items: {len(train_data)}", flush=True)

    snapshot_download(base_model, local_dir=str(base_local))
    # On T4 (no native bf16), load float32 master weights + fp16 mixed precision + AdamW8bit to avoid GradScaler FP16 unscale errors
    load_dtype = torch.bfloat16 if use_bf16 else torch.float32
    qwen3tts = Qwen3TTSModel.from_pretrained(str(base_local), torch_dtype=load_dtype, attn_implementation="sdpa")
    config = AutoConfig.from_pretrained(str(base_local))

    # Load Whisper evaluator cleanly on CPU (6 short samples ~20s, avoids moving AdamW8bit-bound weights off GPU)
    w_proc = WhisperProcessor.from_pretrained("openai/whisper-large-v3-turbo", language="bn", task="transcribe")
    w_model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-large-v3-turbo", torch_dtype=torch.float32).to("cpu")

    def _run_eval(tag: str) -> dict[str, Any]:
        sdir = out_dir / "samples" / tag
        sdir.mkdir(parents=True, exist_ok=True)
        qwen3tts.model.eval()
        punct_re = re.compile(r"[।॥,.?!;:'\"`´‘’“”„‟«»()\[\]{}\-—–/\\]+")
        _clean = lambda s: " ".join(punct_re.sub(" ", unicodedata.normalize("NFC", s)).split()).strip()
        gen_items = []
        for idx, prompt in enumerate(_EVAL_PROMPTS):
            ref = meta["eval_refs"][idx % len(meta["eval_refs"])]
            try:
                wavs, sr = qwen3tts.generate_voice_clone(
                    text=prompt, language="Auto", ref_audio=ref["path"], x_vector_only_mode=True,
                    max_new_tokens=480, do_sample=True, temperature=0.7, top_p=0.9, repetition_penalty=1.08,
                )
                import soundfile as sf
                import numpy as np
                wav = np.asarray(wavs[0], dtype=np.float32)
                wp = sdir / f"sample_{idx:02d}.wav"
                sf.write(wp, wav, sr, subtype="PCM_16")
                gen_items.append((prompt, wav, sr))
            except Exception as e:
                print(f"[tts-v3] Gen error {idx}: {e}", flush=True)
                gen_items.append((prompt, None, 24000))
        if device == "cuda":
            torch.cuda.empty_cache()
        import jiwer, librosa
        refs_t, hyps_t = [], []
        for prompt, wav, sr in gen_items:
            refs_t.append(_clean(prompt))
            if wav is None:
                hyps_t.append("<error>")
                continue
            wav16 = librosa.resample(wav, orig_sr=sr, target_sr=16000) if sr != 16000 else wav
            feats = w_proc.feature_extractor(wav16, sampling_rate=16000, return_tensors="pt").input_features.to(device="cpu", dtype=torch.float32)
            with torch.inference_mode():
                g = w_model.generate(input_features=feats, language="bn", task="transcribe", max_new_tokens=160)
            hyps_t.append(_clean(w_proc.batch_decode(g, skip_special_tokens=True)[0]) or "<empty>")
        qwen3tts.model.train()
        return {
            "roundtrip_wer_pct": round(float(jiwer.wer(refs_t, hyps_t)) * 100.0, 2),
            "roundtrip_cer_pct": round(float(jiwer.cer(refs_t, hyps_t)) * 100.0, 2),
            "n_samples": sum(1 for _, w, _ in gen_items if w is not None),
            "pairs": [{"ref": r, "hyp": h} for r, h in zip(refs_t, hyps_t)],
        }

    api = HfApi()
    history: list[dict[str, Any]] = []

    def _upload(epoch_lbl: str, history_list: list[dict[str, Any]]) -> None:
        payload = {"track": "tts", "base_model": base_model, "epoch": epoch_lbl, "latest": history_list[-1], "history": history_list}
        (out_dir / "eval_metrics.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        up_dir = out_dir / "upload_stage"
        if up_dir.exists():
            shutil.rmtree(up_dir)
        shutil.copytree(base_local, up_dir)
        shutil.copy2(out_dir / "eval_metrics.json", up_dir / "eval_metrics.json")
        if (out_dir / "samples").is_dir():
            shutil.copytree(out_dir / "samples", up_dir / "samples", dirs_exist_ok=True)
        sd = {k: v.detach().to("cpu", dtype=torch.float16 if not use_bf16 else torch.bfloat16) for k, v in qwen3tts.model.state_dict().items()}
        save_file(sd, str(up_dir / "model.safetensors"))
        api.upload_folder(folder_path=str(up_dir), repo_id=args.hf_repo, commit_message=f"shobdo-v3-tts {epoch_lbl}")
        print(f"[tts-v3] Pushed checkpoint + samples to {args.hf_repo} ({epoch_lbl})", flush=True)

    # Step 0 baseline
    ev0 = _run_eval("epoch_0_baseline")
    print(f"[tts-v3] STEP 0 BASELINE: CER={ev0['roundtrip_cer_pct']}% WER={ev0['roundtrip_wer_pct']}%", flush=True)
    history.append({"epoch": 0, "elapsed_s": round(time.monotonic() - t_start, 1), "metrics": ev0})
    _upload("epoch_0_baseline", history)

    dataset = TTSDataset(train_data, qwen3tts.processor, config)
    train_dataloader = DataLoader(dataset, batch_size=bs, shuffle=True, collate_fn=dataset.collate_fn)
    accelerator = Accelerator(gradient_accumulation_steps=grad_accum, mixed_precision=("bf16" if use_bf16 else "fp16"))
    try:
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(qwen3tts.model.parameters(), lr=2e-5, weight_decay=0.01)
    except Exception:
        optimizer = torch.optim.AdamW(qwen3tts.model.parameters(), lr=2e-5, weight_decay=0.01)

    model, optimizer, train_dataloader = accelerator.prepare(qwen3tts.model, optimizer, train_dataloader)
    model.train()

    for epoch in range(1, args.num_epochs + 1):
        if ((time.monotonic() - t_start) / 60.0) >= args.max_minutes:
            break
        running = 0.0
        n_steps = 0
        for step, batch in enumerate(train_dataloader, 1):
            if ((time.monotonic() - t_start) / 60.0) >= args.max_minutes:
                break
            with accelerator.accumulate(model):
                input_ids = batch["input_ids"]
                codec_ids = batch["codec_ids"]
                ref_mels = batch["ref_mels"]
                text_embedding_mask = batch["text_embedding_mask"]
                codec_embedding_mask = batch["codec_embedding_mask"]
                attention_mask = batch["attention_mask"]
                codec_0_labels = batch["codec_0_labels"]
                codec_mask = batch["codec_mask"]

                unw = accelerator.unwrap_model(model)
                speaker_embedding = unw.speaker_encoder(ref_mels.to(unw.device).to(unw.dtype)).detach()
                input_text_ids = input_ids[:, :, 0]
                input_codec_ids = input_ids[:, :, 1]
                input_text_embedding = unw.talker.model.text_embedding(input_text_ids) * text_embedding_mask
                input_codec_embedding = unw.talker.model.codec_embedding(input_codec_ids) * codec_embedding_mask
                input_codec_embedding[:, 6, :] = speaker_embedding
                input_embeddings = input_text_embedding + input_codec_embedding
                for i in range(1, 16):
                    codec_i_embedding = unw.talker.code_predictor.get_input_embeddings()[i - 1](codec_ids[:, :, i])
                    codec_i_embedding = codec_i_embedding * codec_mask.unsqueeze(-1)
                    input_embeddings = input_embeddings + codec_i_embedding

                outputs = unw.talker(
                    inputs_embeds=input_embeddings[:, :-1, :],
                    attention_mask=attention_mask[:, :-1],
                    labels=codec_0_labels[:, 1:],
                    output_hidden_states=True,
                )
                hidden_states = outputs.hidden_states[0][-1]
                talker_hidden_states = hidden_states[codec_mask[:, :-1]]
                talker_codec_ids = codec_ids[codec_mask]
                _, sub_talker_loss = unw.talker.forward_sub_talker_finetune(talker_codec_ids, talker_hidden_states)
                loss = outputs.loss + 0.3 * sub_talker_loss
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                running += float(loss.item())
                n_steps += 1
            if step % 50 == 0:
                print(f"[tts-v3] epoch={epoch}/{args.num_epochs} step={step}/{len(train_dataloader)} loss={running/max(n_steps,1):.4f} elapsed={time.monotonic()-t_start:.0f}s", flush=True)
                running, n_steps = 0.0, 0

        qwen3tts.model = accelerator.unwrap_model(model)
        ev = _run_eval(f"epoch_{epoch}")
        print(f"[tts-v3] EVAL epoch={epoch}: CER={ev['roundtrip_cer_pct']}% WER={ev['roundtrip_wer_pct']}%", flush=True)
        history.append({"epoch": epoch, "elapsed_s": round(time.monotonic() - t_start, 1), "metrics": ev})
        _upload(f"epoch_{epoch}", history)

    print("[tts-v3] DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
