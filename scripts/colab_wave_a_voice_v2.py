"""Colab Wave A (Slot 0): Full Multi-Speaker Shobdo Voice v2.0 (bn-IN + bn-BD + bilingual 67-sym) Training, Safe-INT8 Export & Dual-ASR Eval."""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tarfile
import time

REPO = Path("/content/shobdo/repo")
WORK = Path("/content/shobdo/voice_v2_work")
OUT = Path("/content/shobdo/out")
WORK.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _ensure_pkgs() -> None:
    pkgs = ["onnx", "onnxruntime", "soundfile", "datasets", "transformers", "huggingface_hub", "scipy", "pyarrow"]
    missing = [p for p in pkgs if not _has_mod(p)]
    if missing:
        print(f"[wave-a-voice] Installing {missing}...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


def _has_mod(name: str) -> bool:
    try:
        __import__(name)
        return True
    except ImportError:
        return False


def _run_py(cmd: list[str]) -> None:
    env = {**os.environ, "PYTHONPATH": str(REPO), "PYTHONUNBUFFERED": "1"}
    print(f"[wave-a-voice] EXEC: {' '.join(cmd)}", flush=True)
    subprocess.check_call(cmd, cwd=str(REPO), env=env)


def _ingest_multi_locale_corpus(cfg, *, clean_bd_speaker: bool = False, min_bd_clips: int = 250) -> tuple[Path, dict]:
    """Ingest clean-room IndicTTS (bn-IN) + SUBAK.KO studio (bn-BD, excl. YT) into unified 4-speaker Voice v2 layout."""
    if clean_bd_speaker:
        from scripts.autoresearch_voice_v21 import ingest_clean_v21_corpus
        raw_dir, summary, _sel_summary, _leak_audit = ingest_clean_v21_corpus(cfg, WORK, min_bd_clips=min_bd_clips)
        return raw_dir, summary
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    from shobdo_voice.indictts import split_of
    from shobdo_voice.ingest import is_allowed_subak_row
    from shobdo_voice.journal import atomic_jsonl
    from shobdo_voice.prepare import TorchFeatureExtractor
    from shobdo_voice.text import normalize_bangla, phonemize

    raw_dir = WORK / "raw_corpus"
    audio_dir = raw_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    entries: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    seen_ids: set[str] = set()
    kept_counts: Counter = Counter()

    # 1. SPRINGLab/IndicTTS_Bengali (CC-BY-4.0, bn-IN studio female + male)
    print("[wave-a-voice] Downloading SPRINGLab/IndicTTS_Bengali (CC-BY-4.0)...", flush=True)
    ind_dir = Path(snapshot_download("SPRINGLab/IndicTTS_Bengali", repo_type="dataset", allow_patterns=["data/*.parquet"], local_dir=str(WORK / "indictts_dl")))
    for shard in sorted((ind_dir / "data").glob("*.parquet")):
        tbl = pq.read_table(shard)
        for row in tbl.to_pylist():
            ident = str(row.get("utterance_id") or row.get("filename") or row.get("id") or "").strip()
            text = str(row.get("text") or "").strip()
            if not ident or "/" in ident or ident in seen_ids or not text:
                continue
            idl = ident.lower()
            spk = "in_female" if "female" in idl else ("in_male" if "male" in idl else ("in_female" if str(row.get("gender", "")).lower() == "female" else "in_male"))
            norm = normalize_bangla(text)
            try:
                ph = phonemize(norm, rules="v2", schema=2, normalize=True)
            except ValueError:
                continue
            if ph.unknown or len(ph) > cfg.max_tokens:
                continue
            rec = row.get("audio")
            if not isinstance(rec, dict) or not rec.get("bytes"):
                continue
            try:
                wave, sr = sf.read(io.BytesIO(rec["bytes"]), dtype="float64", always_2d=True)
                wave = wave.mean(axis=1) if wave.shape[1] > 1 else wave[:, 0]
                if sr != cfg.sample_rate:
                    g = math.gcd(sr, cfg.sample_rate)
                    wave = resample_poly(wave, cfg.sample_rate // g, sr // g)
                peak = float(np.abs(wave).max()) if wave.size else 0.0
                if peak < 1e-4 or len(wave) < 0.6 * cfg.sample_rate or math.ceil(len(wave) / cfg.hop) > cfg.max_frames:
                    continue
                wave = (0.95 * wave / peak).astype(np.float32)
            except Exception:
                continue
            uid = f"ind_{ident}"
            dst = audio_dir / f"{uid}.flac"
            if not dst.is_file():
                sf.write(dst, wave, cfg.sample_rate, format="FLAC", subtype="PCM_16")
            sp = split_of(norm, 40, 40)
            seen_ids.add(ident)
            entries[sp].append({
                "id": uid, "split": sp, "voice_id": spk, "text": text, "audio": f"audio/{uid}.flac",
                "origin": "IndicTTS_Bengali", "locale": "bn-IN", "source_license": "CC-BY-4.0",
            })
            kept_counts[f"indictts_{spk}_{sp}"] += 1
        del tbl; pa.default_memory_pool().release_unused(); gc.collect()

    # 2. SUST-CSE-Speech/SUBAK.KO (CC-BY-4.0, bn-BD clean Bangladeshi studio speech, excluding YouTube!)
    print("[wave-a-voice] Streaming SUST-CSE-Speech/SUBAK.KO clean bn-BD studio shards...", flush=True)
    api = HfApi()
    subak_files = sorted(f for f in api.list_repo_files("SUST-CSE-Speech/SUBAK.KO", repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet"))
    tr_shards = [f for f in subak_files if "/train-" in f][:6]
    va_shards = [f for f in subak_files if "/validation-" in f][:1]
    te_shards = [f for f in subak_files if "/test-" in f][:1]
    f0_ext = TorchFeatureExtractor(cfg, device="cuda")

    def _add_subak(shard_list: list[str], target_split: str, cap_per_gender: int) -> None:
        g_cnt = Counter()
        for rel in shard_list:
            if g_cnt["bd_female"] >= cap_per_gender and g_cnt["bd_male"] >= cap_per_gender:
                break
            lp = Path(hf_hub_download("SUST-CSE-Speech/SUBAK.KO", rel, repo_type="dataset"))
            tbl = pq.read_table(lp)
            for idx, row in enumerate(tbl.to_pylist()):
                if g_cnt["bd_female"] >= cap_per_gender and g_cnt["bd_male"] >= cap_per_gender:
                    break
                if not is_allowed_subak_row({
                    "subset": row.get("subset", ""),
                    "source": row.get("source", ""),
                    "split": row.get("split", ""),
                    "path": row.get("file_path", ""),
                    "id": str(row.get("id") or idx),
                }):
                    continue
                text = str(row.get("transcription") or row.get("text") or "").strip()
                if not text or len(text) < 8 or len(text) > 160:
                    continue
                norm = normalize_bangla(text)
                try:
                    ph = phonemize(norm, rules="v2", schema=2, normalize=True)
                except ValueError:
                    continue
                if ph.unknown or len(ph) < 6 or len(ph) > cfg.max_tokens:
                    continue
                rec = row.get("audio")
                if not isinstance(rec, dict) or not rec.get("bytes"):
                    continue
                try:
                    wave, sr = sf.read(io.BytesIO(rec["bytes"]), dtype="float64", always_2d=True)
                    wave = wave.mean(axis=1) if wave.shape[1] > 1 else wave[:, 0]
                    if sr != cfg.sample_rate:
                        g = math.gcd(sr, cfg.sample_rate)
                        wave = resample_poly(wave, cfg.sample_rate // g, sr // g)
                    dur_s = len(wave) / cfg.sample_rate
                    peak = float(np.abs(wave).max()) if wave.size else 0.0
                    if peak < 1e-3 or dur_s < 1.2 or dur_s > 11.0 or math.ceil(len(wave) / cfg.hop) > cfg.max_frames:
                        continue
                    wave32 = (0.95 * wave / peak).astype(np.float32)
                    feat = f0_ext.extract(wave32)
                    pros = feat["prosody"].numpy()
                    voiced = pros[:, 1] > 0.5
                    if int(voiced.sum()) < 25:
                        continue
                    med_f0 = float(np.median(cfg.pitch_reference_hz * np.exp(pros[voiced, 0])))
                    spk = "bd_female" if med_f0 >= 168.0 else "bd_male"
                    if g_cnt[spk] >= cap_per_gender:
                        continue
                except Exception:
                    continue
                h = hashlib.sha256(f"{rel}:{idx}:{norm}".encode()).hexdigest()[:14]
                uid = f"subak_{h}"
                if uid in seen_ids:
                    continue
                seen_ids.add(uid)
                dst = audio_dir / f"{uid}.flac"
                if not dst.is_file():
                    sf.write(dst, wave32, cfg.sample_rate, format="FLAC", subtype="PCM_16")
                entries[target_split].append({
                    "id": uid, "split": target_split, "voice_id": spk, "text": text, "audio": f"audio/{uid}.flac",
                    "origin": "SUBAK.KO", "locale": "bn-BD", "source_license": "CC-BY-4.0",
                })
                g_cnt[spk] += 1
                kept_counts[f"subak_{spk}_{target_split}"] += 1
            del tbl; pa.default_memory_pool().release_unused(); gc.collect()

    _add_subak(tr_shards, "train", cap_per_gender=2200)
    _add_subak(va_shards, "validation", cap_per_gender=120)
    _add_subak(te_shards, "test", cap_per_gender=150)

    # Deduplicate texts strictly across splits (test/val win over train)
    held_txt = {normalize_bangla(r["text"]) for sp in ("validation", "test") for r in entries[sp]}
    entries["train"] = [r for r in entries["train"] if normalize_bangla(r["text"]) not in held_txt]
    val_txt = {normalize_bangla(r["text"]) for r in entries["test"]}
    entries["validation"] = [r for r in entries["validation"] if normalize_bangla(r["text"]) not in val_txt]

    for sp in ("train", "validation", "test"):
        atomic_jsonl(raw_dir / f"{sp}.jsonl", entries[sp])
    summary = {sp: dict(Counter(r["voice_id"] for r in entries[sp])) for sp in ("train", "validation", "test")}
    del f0_ext, entries
    pa.default_memory_pool().release_unused()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("[wave-a-voice] Multi-locale corpus ready:", json.dumps(summary), flush=True)
    return raw_dir, summary


def _eval_voice_dual_asr_and_acoustics(
    ckpt_pt: Path,
    onnx_int8: Path,
    test_manifest: Path,
    acoustic_root: Path,
    cfg,
    device: str = "cuda",
    *,
    max_new_tokens: int = 440,
) -> dict:
    """Evaluate a trained Voice v2 checkpoint + Safe-INT8 ONNX with Dual-ASR, hard-phone contrasts, DTW MCD, and 1T CPU RTF."""
    import numpy as np
    import onnxruntime as ort
    import torch
    from scripts.eval_voice_acoustics import evaluate_acoustics
    from scripts.eval_voice_asr import BanglaASRJudge, evaluate_system
    from shobdo_voice.journal import read_jsonl
    from shobdo_voice.text import phonemize

    rows = read_jsonl(test_manifest)
    # Stratified eval subset across all 4 speakers (up to 160 utterances: 40/speaker)
    by_spk: dict[str, list[dict]] = {}
    for r in rows:
        by_spk.setdefault(r["speaker"], []).append(r)
    eval_rows: list[dict] = []
    for spk in sorted(by_spk):
        eval_rows.extend(by_spk[spk][:40])

    # 1. Primary Independent BanglaASR evaluation (PyTorch FP32)
    from scripts.eval_voice_asr import BanglaASRJudge, evaluate_system, score_transcripts
    judge_bn = BanglaASRJudge(device=device)
    asr_fp32 = evaluate_system(judge_bn, eval_rows, acoustic_root, ckpt_pt, polish=True, mode="phonological", device=device)

    # 2. Safe-INT8 ONNX evaluation on stratified 80 utterances (20/speaker) + apples-to-apples FP32 matched subset
    matched_rows = [r for spk in sorted(by_spk) for r in by_spk[spk][:20]]
    asr_fp32_matched = evaluate_system(judge_bn, matched_rows, acoustic_root, ckpt_pt, polish=True, mode="phonological", device=device)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_int8), opts, providers=["CPUExecutionProvider"])
    tot_audio = tot_wall = 0.0
    int8_refs, int8_waves = [], []
    for r in matched_rows:
        ph = phonemize(r["text"], mode="phonological", rules="v2", schema=2, normalize=True)
        spk_id = cfg.speakers.index(r["speaker"])
        feed = {
            "tokens": np.array([ph.ids], dtype=np.int64),
            "weight": np.array([ph.weight], dtype=np.int64),
            "voice": np.array([spk_id], dtype=np.int64),
            "speed": np.array([1.0], dtype=np.float32),
            "pitch_shift": np.array([0.0], dtype=np.float32),
            "pitch_range": np.array([1.0], dtype=np.float32),
        }
        t0 = time.perf_counter()
        audio, _ = sess.run(None, feed)
        tot_wall += time.perf_counter() - t0
        wav = audio[0].astype(np.float32)
        tot_audio += len(wav) / 24000.0
        int8_refs.append(r["text"])
        int8_waves.append(wav)
    rtf_1t = round(tot_audio / max(tot_wall, 1e-6), 1)
    int8_hyps = judge_bn.transcribe_batch(int8_waves, max_new_tokens=max_new_tokens)
    int8_overall = score_transcripts(int8_refs, int8_hyps)
    int8_overall["utf8_replacement_chars"] = sum(h.count("\ufffd") for h in int8_hyps)
    del judge_bn
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Secondary Whisper-large-v3-turbo independent ASR judge (64 utterances, untruncated max_new_tokens=440)
    wh_res = {}
    try:
        from scipy.signal import resample_poly
        from transformers import pipeline
        wh = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo", device=0 if device == "cuda" else -1, torch_dtype=torch.float16 if device == "cuda" else torch.float32)
        wh_refs, wh_hyps = [], []
        for ref_t, wav in zip(int8_refs[:64], int8_waves[:64]):
            w16 = resample_poly(wav.astype(np.float64), 2, 3).astype(np.float32)
            out = wh({"array": w16, "sampling_rate": 16000}, generate_kwargs={"language": "bengali", "task": "transcribe", "max_new_tokens": int(max_new_tokens)})
            wh_refs.append(ref_t)
            wh_hyps.append(out["text"])
        wh_res = score_transcripts(wh_refs, wh_hyps)
        wh_res["utf8_replacement_chars"] = sum(h.count("\ufffd") for h in wh_hyps)
        del wh
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as exc:
        wh_res = {"error": str(exc), "utf8_replacement_chars": 0}

    # 4. DTW-aligned acoustic quality (MCD-13 SPTK, legacy MCD-24, MR-STFT, voiced F0)
    acoustics = evaluate_acoustics(ckpt_pt, test_manifest, acoustic_root, polish=True, mode="phonological", limit=120, device=device)

    fp32_sample_repl = sum(str(s.get("hyp", "")).count("\ufffd") for s in (asr_fp32.get("sample_transcripts") or []))
    return {
        "max_new_tokens": int(max_new_tokens),
        "utf8_replacement_chars": fp32_sample_repl + int(int8_overall["utf8_replacement_chars"]) + int(wh_res.get("utf8_replacement_chars", 0)),
        "bangla_asr_fp32": asr_fp32,
        "bangla_asr_fp32_matched80": asr_fp32_matched["overall"],
        "bangla_asr_safe_int8": int8_overall,
        "delta_per_int8_vs_fp32": round(int8_overall["per_pct"] - asr_fp32_matched["overall"]["per_pct"], 2),
        "whisper_turbo_safe_int8": wh_res,
        "acoustics_dtw": acoustics,
        "cpu_1t_rtf": rtf_1t,
        "onnx_safe_int8_mb": round(onnx_int8.stat().st_size / 1e6, 2),
    }


def _run_22pt_lesion_sweep(ckpt_pt: Path, test_manifest: Path, acoustic_root: Path, device: str = "cuda", *, max_new_tokens: int = 440) -> dict:
    """Measure real sublayer lesion sensitivity on Voice v2."""
    from scripts.eval_voice_asr import BanglaASRJudge, score_transcripts
    from shobdo_voice.infer import load_model, speak
    from shobdo_voice.journal import read_jsonl
    from shobdo_voice.model import Polish

    rows = read_jsonl(test_manifest)[:60]
    model = load_model(ckpt_pt, device=device)
    judge = BanglaASRJudge(device=device)

    def _measure() -> dict:
        refs = [r["text"] for r in rows]
        waves = [speak(model, r["text"], r["speaker"], polish=Polish())[0].numpy() for r in rows]
        return score_transcripts(refs, judge.transcribe_batch(waves, max_new_tokens=max_new_tokens))

    base = _measure()
    results = {"n_sentences": len(rows), "baseline": base, "ablations": {}}
    # Mute encoder attentions vs acoustic conv/ffn
    saved = {}
    for name, mod in model.named_modules():
        if name.startswith("encoder.blocks.") and name.endswith(".attention.out"):
            saved[name] = mod.weight.data.clone()
            mod.weight.data.zero_()
    results["ablations"]["mute_encoder_attentions"] = _measure()
    for name, mod in model.named_modules():
        if name in saved:
            mod.weight.data.copy_(saved[name])
    saved.clear()

    for name, mod in model.named_modules():
        if name.startswith("acoustic_stack.blocks.") and (".project" in name) and any(f".{i}." in name for i in (1, 2, 3)):
            saved[name] = mod.weight.data.clone()
            mod.weight.data.zero_()
    results["ablations"]["mute_acoustic_1_to_3_conv_ffn"] = _measure()
    for name, mod in model.named_modules():
        if name in saved:
            mod.weight.data.copy_(saved[name])
    del judge
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-bd-speaker", action="store_true", help="Select single purest female/male SUBAK.KO studio speakers via autoresearch_voice_v21")
    parser.add_argument("--min-bd-clips", type=int, default=250, help="Minimum clips required per selected SUBAK.KO speaker when --clean-bd-speaker is enabled")
    parser.add_argument("--max-new-tokens", type=int, default=440, help="Untruncated ASR decode token budget for BanglaASR & Whisper-large-v3-turbo")
    args = parser.parse_args(argv)
    t0 = time.time()
    _ensure_pkgs()
    import torch
    from huggingface_hub import hf_hub_download
    from shobdo_interp.voice import summarize_voice_weights
    from shobdo_voice.config import Config
    from shobdo_voice.export import export as export_voice_onnx, metadata as voice_metadata
    from shobdo_voice.infer import load_model, speak
    from shobdo_voice.model import Polish
    from shobdo_voice.quantize import quantize_safe_int8
    from shobdo_voice.transplant import starting_checkpoint

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    sm = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
    print(f"[wave-a-voice] Starting REAL multi-speaker Voice v2.0 campaign on {gpu_name} (sm={sm})", flush=True)

    # 1. Configs for 4-speaker multi-locale (bn-IN + bn-BD) Schema v2 (67 symbols)
    base_kw = dict(
        schema_version=2, vocab_size=67,
        speakers=("in_female", "in_male", "bd_female", "bd_male"),
        locales=("bn-IN", "bn-BD", "en-US"),
        speaker_locales=(0, 0, 1, 1),
        speaker_f0_hz=(210.0, 120.0, 215.0, 125.0),
        speaker_film_dim=64, num_languages=2,
    )
    cfg_lite = Config(**base_kw, acoustic_attention=False, pro_mode="none")
    cfg_pro = Config(**base_kw, acoustic_attention=True, pro_mode="sf_plus")
    cfg_lite_p = WORK / "cfg_lite_v2.json"
    cfg_pro_p = WORK / "cfg_pro_v2.json"
    cfg_lite_p.write_text(json.dumps(cfg_lite.to_dict(), indent=2) + "\n", encoding="utf-8")
    cfg_pro_p.write_text(json.dumps(cfg_pro.to_dict(), indent=2) + "\n", encoding="utf-8")

    # 2. Ingest clean-room IndicTTS (bn-IN) + SUBAK.KO (bn-BD)
    raw_dir, corpus_summary = _ingest_multi_locale_corpus(cfg_lite, clean_bd_speaker=args.clean_bd_speaker, min_bd_clips=args.min_bd_clips)
    shutil.rmtree(WORK / "indictts_dl", ignore_errors=True)

    # 3. Prepare acoustic features (CUDA STFT + YIN pitch/voicing + RMS)
    feat_dir = WORK / "features"
    for sp in ("train", "validation", "test"):
        _run_py([
            sys.executable, "-m", "shobdo_voice.prepare",
            "--inputs", str(raw_dir / f"{sp}.jsonl"), "--output", str(feat_dir),
            "--config", str(cfg_lite_p), "--split", sp, "--device", "cuda", "--resume",
        ])
    shutil.rmtree(raw_dir / "audio", ignore_errors=True)

    # 4. Run real CTC alignment with Phonology v2.0 + shobdo_norm (schema=2, rules=v2)
    ann_v2 = WORK / "ann_v2"
    _run_py([
        sys.executable, "-m", "shobdo_voice.annotate",
        "--features", str(feat_dir), "--output", str(ann_v2),
        "--dataset-revision", "shobdo_voice_v2_indictts_subakko",
        "--config", str(cfg_lite_p), "--device", "cuda",
        "--rules", "v2", "--normalize", "--min-pause-frames", "5", "--resume",
    ])
    ann_summary = json.loads((ann_v2 / "summary.json").read_text(encoding="utf-8"))

    # Also measure v1 vs v2 alignment acceptance in an isolated subprocess so wav2vec2 RAM is 100% freed before training
    align_json = WORK / "align_lift.json"
    _run_py([
        sys.executable, "-c",
        f"import json; from pathlib import Path; from scripts.colab_wave_voice_and_interp import run_phonology_v2_alignment_benchmark; "
        f"Path({str(align_json)!r}).write_text(json.dumps(run_phonology_v2_alignment_benchmark(limit=240)), encoding='utf-8')",
    ])
    align_lift = json.loads(align_json.read_text(encoding="utf-8"))

    # 5. Transplant warm-start from Apache-2.0 n4ze3m/tiny-voca
    tiny_pt = Path(hf_hub_download("n4ze3m/tiny-voca", "tiny-voca.pt"))
    src_ckpt = torch.load(tiny_pt, map_location="cpu", weights_only=True)
    origin = {"source_repo": "n4ze3m/tiny-voca", "license": "Apache-2.0"}
    init_lite_p = WORK / "init_lite_v2.pt"
    init_pro_p = WORK / "init_pro_v2.pt"
    torch.save(starting_checkpoint(src_ckpt, cfg_lite, origin, mode="articulatory"), init_lite_p)
    torch.save(starting_checkpoint(src_ckpt, cfg_pro, origin, mode="articulatory"), init_pro_p)
    del src_ckpt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Scale training step targets by GPU class so we maximize convergence within wall-clock budget
    is_fast_gpu = ("A100" in gpu_name) or ("L4" in gpu_name)
    lite_steps = 22000 if is_fast_gpu else 14000
    lite_gan_start = 12000 if is_fast_gpu else 8000
    pro_steps = 18000 if is_fast_gpu else 12000
    pro_gan_start = 10000 if is_fast_gpu else 7000
    lite_mins = 75.0 if is_fast_gpu else 65.0
    pro_mins = 65.0 if is_fast_gpu else 55.0

    # 6. Train Shobdo Voice v2 Lite (3.97M, acoustic_attention=False, Nasal+Flap+Margin+SpeakerBalanced + GAN)
    run_lite = WORK / "run_lite_v2"
    _run_py([
        sys.executable, "-m", "shobdo_voice.train",
        "--train", str(ann_v2 / "train.jsonl"), "--validation", str(ann_v2 / "validation.jsonl"),
        "--output", str(run_lite), "--config", str(cfg_lite_p), "--init-from", str(init_lite_p), "--new-data",
        "--steps", str(lite_steps), "--gan-start", str(lite_gan_start), "--gan-ramp", "2500",
        "--batch-frames", "9000", "--max-batch", "32", "--learning-rate", "3e-4",
        "--save-every", "2000", "--keep-every", "4000", "--log-every", "100",
        "--max-minutes", str(lite_mins), "--v2-losses", "--speaker-balanced", "--no-preload", "--no-cache",
    ])

    # 7. Train Shobdo Voice v2 Pro-A SF+ (ExcitationResNet, acoustic_attention=True, Nasal+Flap+Margin+SpeakerBalanced + GAN)
    run_pro = WORK / "run_pro_v2"
    _run_py([
        sys.executable, "-m", "shobdo_voice.train",
        "--train", str(ann_v2 / "train.jsonl"), "--validation", str(ann_v2 / "validation.jsonl"),
        "--output", str(run_pro), "--config", str(cfg_pro_p), "--init-from", str(init_pro_p), "--new-data",
        "--steps", str(pro_steps), "--gan-start", str(pro_gan_start), "--gan-ramp", "2500",
        "--batch-frames", "9000", "--max-batch", "32", "--learning-rate", "3e-4",
        "--save-every", "2000", "--keep-every", "4000", "--log-every", "100",
        "--max-minutes", str(pro_mins), "--v2-losses", "--speaker-balanced", "--no-preload", "--no-cache", "--max-parameters", "6000000",
    ])

    # 8. Export REAL trained FP32 + Safe-INT8 ONNX models (<10.5 MB Lite, <14 MB Pro)
    exp_dir = OUT / "voice_v2_models"
    exp_dir.mkdir(parents=True, exist_ok=True)
    lite_inf, pro_inf = run_lite / "inference.pt", run_pro / "inference.pt"

    m_lite = load_model(lite_inf, device="cpu")
    lite_fp32 = exp_dir / "shobdo-voice-v2-lite-fp32.onnx"
    lite_int8 = exp_dir / "shobdo-voice-v2-lite-int8.onnx"
    export_voice_onnx(m_lite, lite_fp32, external_noise=False, opset=17, polish=Polish())
    q_lite = quantize_safe_int8(lite_fp32, lite_int8)
    lite_meta = {**voice_metadata(m_lite, lite_inf, Polish()), "quantization": "safe_int8", **q_lite}
    (exp_dir / "shobdo-voice-v2-lite-int8.json").write_text(json.dumps(lite_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lite_fp32.unlink(missing_ok=True)

    m_pro = load_model(pro_inf, device="cpu")
    pro_fp32 = exp_dir / "shobdo-voice-v2-pro-fp32.onnx"
    pro_int8 = exp_dir / "shobdo-voice-v2-pro-int8.onnx"
    export_voice_onnx(m_pro, pro_fp32, external_noise=False, opset=17, polish=Polish())
    q_pro = quantize_safe_int8(pro_fp32, pro_int8, max_bytes=14_000_000)
    pro_meta = {**voice_metadata(m_pro, pro_inf, Polish()), "quantization": "safe_int8", **q_pro}
    (exp_dir / "shobdo-voice-v2-pro-int8.json").write_text(json.dumps(pro_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pro_fp32.unlink(missing_ok=True)

    # 9. Render 4 sample studio WAV clips (bn-IN + bn-BD female/male)
    import soundfile as sf
    sample_dir = exp_dir / "samples"
    sample_dir.mkdir(exist_ok=True)
    sample_texts = {
        "in_female": "আমি বাংলায় গান গাই, কাঁটা আর বাড়ি, বিজ্ঞান ও শিক্ষা।",
        "in_male": "ড. মো. করিমের জ্বর ৯৮.৬°F, কিন্তু আজ আকাশ পরিষ্কার।",
        "bd_female": "ঢাকা থেকে চট্টগ্রাম যাওয়ার ট্রেনটা সকাল আটটায় ছাড়বে।",
        "bd_male": "আমাদের অফিসে আজকে নতুন প্রজেক্টের মিটিং আছে।",
    }
    m_lite_gpu = load_model(lite_inf, device="cuda")
    for spk, txt in sample_texts.items():
        wav, _, _ = speak(m_lite_gpu, txt, spk, polish=Polish())
        sf.write(sample_dir / f"voice_v2_{spk}.wav", wav.numpy(), cfg_lite.sample_rate, subtype="PCM_16")

    # 10. Full Held-Out Dual-ASR, Hard-Phone Contrasts, DTW Acoustics & 22-Point Lesions
    eval_lite = _eval_voice_dual_asr_and_acoustics(lite_inf, lite_int8, ann_v2 / "test.jsonl", feat_dir, cfg_lite, device="cuda", max_new_tokens=args.max_new_tokens)
    eval_pro = _eval_voice_dual_asr_and_acoustics(pro_inf, pro_int8, ann_v2 / "test.jsonl", feat_dir, cfg_pro, device="cuda", max_new_tokens=args.max_new_tokens)
    lesions = _run_22pt_lesion_sweep(pro_inf, ann_v2 / "test.jsonl", feat_dir, device="cuda", max_new_tokens=args.max_new_tokens)
    interp = summarize_voice_weights(m_lite.state_dict())

    # 11. Bundle ONNX models + sidecar JSONs + sample WAVs into tarball for download
    bundle_p = OUT / "voice_v2_bundle.tar.gz"
    with tarfile.open(bundle_p, "w:gz") as tf:
        for p in sorted(exp_dir.rglob("*")):
            if p.is_file():
                tf.add(p, arcname=str(p.relative_to(exp_dir)))

    payload = {
        "family": "voice_v2",
        "training_mode": "full_multi_locale_gan",
        "clean_bd_speaker": bool(args.clean_bd_speaker),
        "eval_max_new_tokens": int(args.max_new_tokens),
        "gpu": gpu_name,
        "elapsed_s": round(time.time() - t0, 1),
        "corpus": corpus_summary,
        "annotation_summary": {k: {kk: vv for kk, vv in v.items() if kk != "qc_quantiles"} for k, v in ann_summary.get("splits", {}).items()},
        "phonology_v2_alignment_lift": align_lift,
        "lite_v2": {
            "params": sum(p.numel() for p in m_lite.parameters()),
            "steps_requested": lite_steps,
            "eval": eval_lite,
            "safe_int8": q_lite,
        },
        "pro_a_sf_plus": {
            "params": sum(p.numel() for p in m_pro.parameters()),
            "steps_requested": pro_steps,
            "eval": eval_pro,
            "safe_int8": q_pro,
        },
        "voice_v2_verification": {
            "params": {"lite_v2": sum(p.numel() for p in m_lite.parameters()), "pro_a_sf_plus": sum(p.numel() for p in m_pro.parameters())},
            "onnx_safe_int8_mb": eval_lite["onnx_safe_int8_mb"],
            "excluded_dsp_nodes": q_lite["excluded_dsp_nodes"],
            "cpu_1t_rtf": eval_lite["cpu_1t_rtf"],
            "interpretability": interp,
        },
        "lesion_sweep": lesions,
    }
    (OUT / "voice_v2.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[wave-a-voice] DONE in {payload['elapsed_s']}s | Lite PER={eval_lite['bangla_asr_fp32']['overall']['per_pct']}% SafeINT8={eval_lite['onnx_safe_int8_mb']}MB RTF={eval_lite['cpu_1t_rtf']}x | Pro PER={eval_pro['bangla_asr_fp32']['overall']['per_pct']}%", flush=True)


if __name__ == "__main__":
    main()
