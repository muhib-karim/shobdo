"""Colab Wave A (Slot 0): Full Multi-Speaker Shobdo Voice v2.0 (bn-IN + bn-BD + bilingual 67-sym) Training, Safe-INT8 Export & Dual-ASR Eval."""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import sys
import time

REPO = Path("/content/shobdo/repo")
WORK = Path("/content/shobdo/voice_v2_work")
OUT = Path("/content/shobdo/out")
WORK.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _ensure_pkgs() -> None:
    from scripts._train_core import ensure_pkgs
    ensure_pkgs(["onnx", "onnxruntime", "soundfile", "datasets", "transformers", "huggingface_hub", "scipy", "pyarrow"], tag="wave-a-voice")


def _run_py(cmd: list[str]) -> None:
    from scripts._train_core import run_py_cmd
    run_py_cmd(cmd, REPO, tag="wave-a-voice")


def _decode_norm_wave(raw_bytes: bytes, cfg, *, min_dur_s: float = 0.6, max_dur_s: float | None = None, min_peak: float = 1e-4):
    import numpy as np, soundfile as sf
    from scipy.signal import resample_poly
    wave, sr = sf.read(io.BytesIO(raw_bytes), dtype="float64", always_2d=True)
    wave = wave.mean(axis=1) if wave.shape[1] > 1 else wave[:, 0]
    if sr != cfg.sample_rate:
        g = math.gcd(sr, cfg.sample_rate)
        wave = resample_poly(wave, cfg.sample_rate // g, sr // g)
    peak = float(np.abs(wave).max()) if wave.size else 0.0
    dur = len(wave) / cfg.sample_rate
    if peak < min_peak or dur < min_dur_s or (max_dur_s is not None and dur > max_dur_s) or math.ceil(len(wave) / cfg.hop) > cfg.max_frames:
        return None
    return (0.95 * wave / peak).astype(np.float32)


def _ingest_multi_locale_corpus(cfg, *, clean_bd_speaker: bool = False, min_bd_clips: int = 250) -> tuple[Path, dict]:
    """Ingest clean-room IndicTTS (bn-IN) + SUBAK.KO studio (bn-BD, excl. YT) into unified 4-speaker Voice v2 layout."""
    if clean_bd_speaker:
        from scripts.autoresearch_voice_v21 import ingest_clean_v21_corpus
        raw_dir, summary, _, _ = ingest_clean_v21_corpus(cfg, WORK, min_bd_clips=min_bd_clips)
        return raw_dir, summary
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    import numpy as np, pyarrow as pa, pyarrow.parquet as pq, soundfile as sf, torch
    from shobdo_voice.indictts import split_of
    from shobdo_voice.ingest import is_allowed_subak_row
    from shobdo_voice.journal import atomic_jsonl
    from shobdo_voice.prepare import TorchFeatureExtractor
    from shobdo_voice.text import normalize_bangla, phonemize

    raw_dir, audio_dir = WORK / "raw_corpus", WORK / "raw_corpus" / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    entries: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    seen_ids: set[str] = set()

    print("[wave-a-voice] Downloading SPRINGLab/IndicTTS_Bengali (CC-BY-4.0)...", flush=True)
    ind_dir = Path(snapshot_download("SPRINGLab/IndicTTS_Bengali", repo_type="dataset", allow_patterns=["data/*.parquet"], local_dir=str(WORK / "indictts_dl")))
    for shard in sorted((ind_dir / "data").glob("*.parquet")):
        tbl = pq.read_table(shard)
        for row in tbl.to_pylist():
            ident, text = str(row.get("utterance_id") or row.get("filename") or row.get("id") or "").strip(), str(row.get("text") or "").strip()
            if not ident or "/" in ident or ident in seen_ids or not text:
                continue
            idl = ident.lower()
            spk = "in_female" if ("female" in idl or ("male" not in idl and str(row.get("gender", "")).lower() == "female")) else "in_male"
            norm = normalize_bangla(text)
            try:
                ph = phonemize(norm, rules="v2", schema=2, normalize=True)
            except ValueError:
                continue
            rec = row.get("audio")
            if ph.unknown or len(ph) > cfg.max_tokens or not isinstance(rec, dict) or not rec.get("bytes"):
                continue
            try:
                if (wave := _decode_norm_wave(rec["bytes"], cfg)) is None:
                    continue
            except Exception:
                continue
            uid, sp = f"ind_{ident}", split_of(norm, 40, 40)
            dst = audio_dir / f"{uid}.flac"
            if not dst.is_file():
                sf.write(dst, wave, cfg.sample_rate, format="FLAC", subtype="PCM_16")
            seen_ids.add(ident)
            entries[sp].append({"id": uid, "split": sp, "voice_id": spk, "text": text, "audio": f"audio/{uid}.flac", "origin": "IndicTTS_Bengali", "locale": "bn-IN", "source_license": "CC-BY-4.0"})
        del tbl; pa.default_memory_pool().release_unused(); gc.collect()

    print("[wave-a-voice] Streaming SUST-CSE-Speech/SUBAK.KO clean bn-BD studio shards...", flush=True)
    subak_files = sorted(f for f in HfApi().list_repo_files("SUST-CSE-Speech/SUBAK.KO", repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet"))
    f0_ext = TorchFeatureExtractor(cfg, device="cuda")

    def _add_subak(shard_list: list[str], target_split: str, cap_per_gender: int) -> None:
        g_cnt: Counter = Counter()
        for rel in shard_list:
            if g_cnt["bd_female"] >= cap_per_gender and g_cnt["bd_male"] >= cap_per_gender:
                break
            tbl = pq.read_table(Path(hf_hub_download("SUST-CSE-Speech/SUBAK.KO", rel, repo_type="dataset")))
            for idx, row in enumerate(tbl.to_pylist()):
                if g_cnt["bd_female"] >= cap_per_gender and g_cnt["bd_male"] >= cap_per_gender:
                    break
                if not is_allowed_subak_row({"subset": row.get("subset", ""), "source": row.get("source", ""), "split": row.get("split", ""), "path": row.get("file_path", ""), "id": str(row.get("id") or idx)}):
                    continue
                if not (8 <= len(text := str(row.get("transcription") or row.get("text") or "").strip()) <= 160):
                    continue
                norm = normalize_bangla(text)
                try:
                    ph = phonemize(norm, rules="v2", schema=2, normalize=True)
                except ValueError:
                    continue
                rec = row.get("audio")
                if ph.unknown or not (6 <= len(ph) <= cfg.max_tokens) or not isinstance(rec, dict) or not rec.get("bytes"):
                    continue
                try:
                    if (w32 := _decode_norm_wave(rec["bytes"], cfg, min_dur_s=1.2, max_dur_s=11.0, min_peak=1e-3)) is None:
                        continue
                    pros = f0_ext.extract(w32)["prosody"].numpy()
                    voiced = pros[:, 1] > 0.5
                    if int(voiced.sum()) < 25:
                        continue
                    spk = "bd_female" if float(np.median(cfg.pitch_reference_hz * np.exp(pros[voiced, 0]))) >= 168.0 else "bd_male"
                    if g_cnt[spk] >= cap_per_gender:
                        continue
                except Exception:
                    continue
                uid = f"subak_{hashlib.sha256(f'{rel}:{idx}:{norm}'.encode()).hexdigest()[:14]}"
                if uid in seen_ids:
                    continue
                seen_ids.add(uid)
                dst = audio_dir / f"{uid}.flac"
                if not dst.is_file():
                    sf.write(dst, w32, cfg.sample_rate, format="FLAC", subtype="PCM_16")
                entries[target_split].append({"id": uid, "split": target_split, "voice_id": spk, "text": text, "audio": f"audio/{uid}.flac", "origin": "SUBAK.KO", "locale": "bn-BD", "source_license": "CC-BY-4.0"})
                g_cnt[spk] += 1
            del tbl; pa.default_memory_pool().release_unused(); gc.collect()

    _add_subak([f for f in subak_files if "/train-" in f][:6], "train", 2200)
    _add_subak([f for f in subak_files if "/validation-" in f][:1], "validation", 120)
    _add_subak([f for f in subak_files if "/test-" in f][:1], "test", 150)

    held_txt = {normalize_bangla(r["text"]) for sp in ("validation", "test") for r in entries[sp]}
    entries["train"] = [r for r in entries["train"] if normalize_bangla(r["text"]) not in held_txt]
    val_txt = {normalize_bangla(r["text"]) for r in entries["test"]}
    entries["validation"] = [r for r in entries["validation"] if normalize_bangla(r["text"]) not in val_txt]
    for sp in ("train", "validation", "test"):
        atomic_jsonl(raw_dir / f"{sp}.jsonl", entries[sp])
    summary = {sp: dict(Counter(r["voice_id"] for r in entries[sp])) for sp in ("train", "validation", "test")}
    del f0_ext, entries; pa.default_memory_pool().release_unused(); gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("[wave-a-voice] Multi-locale corpus ready:", json.dumps(summary), flush=True)
    return raw_dir, summary


def _eval_voice_dual_asr_and_acoustics(ckpt_pt: Path, onnx_int8: Path, test_manifest: Path, acoustic_root: Path, cfg, device: str = "cuda", *, max_new_tokens: int = 440) -> dict:
    """Evaluate Voice v2 checkpoint + Safe-INT8 ONNX with Dual-ASR, DTW MCD, and 1T CPU RTF."""
    import numpy as np, onnxruntime as ort, torch
    from scripts.eval_voice_acoustics import evaluate_acoustics
    from scripts.eval_voice_asr import BanglaASRJudge, evaluate_system, score_transcripts
    from shobdo_voice.journal import read_jsonl
    from shobdo_voice.text import phonemize

    by_spk: dict[str, list[dict]] = {}
    for r in read_jsonl(test_manifest):
        by_spk.setdefault(r["speaker"], []).append(r)
    eval_rows = [r for spk in sorted(by_spk) for r in by_spk[spk][:40]]
    matched_rows = [r for spk in sorted(by_spk) for r in by_spk[spk][:20]]
    judge_bn = BanglaASRJudge(device=device)
    asr_fp32 = evaluate_system(judge_bn, eval_rows, acoustic_root, ckpt_pt, polish=True, mode="phonological", device=device)
    asr_fp32_m = evaluate_system(judge_bn, matched_rows, acoustic_root, ckpt_pt, polish=True, mode="phonological", device=device)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_int8), opts, providers=["CPUExecutionProvider"])
    tot_audio, tot_wall, int8_refs, int8_waves = 0.0, 0.0, [], []
    for r in matched_rows:
        ph = phonemize(r["text"], mode="phonological", rules="v2", schema=2, normalize=True)
        feed = {"tokens": np.array([ph.ids], dtype=np.int64), "weight": np.array([ph.weight], dtype=np.int64), "voice": np.array([cfg.speakers.index(r["speaker"])], dtype=np.int64), "speed": np.array([1.0], dtype=np.float32), "pitch_shift": np.array([0.0], dtype=np.float32), "pitch_range": np.array([1.0], dtype=np.float32)}
        t0 = time.perf_counter(); wav = sess.run(None, feed)[0][0].astype(np.float32); tot_wall += time.perf_counter() - t0
        tot_audio += len(wav) / 24000.0; int8_refs.append(r["text"]); int8_waves.append(wav)
    int8_hyps = judge_bn.transcribe_batch(int8_waves, max_new_tokens=max_new_tokens)
    int8_ov = {**score_transcripts(int8_refs, int8_hyps), "utf8_replacement_chars": sum(h.count("\ufffd") for h in int8_hyps)}
    del judge_bn
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    wh_res: dict = {}
    try:
        from scipy.signal import resample_poly
        from transformers import pipeline
        wh = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo", device=0 if device == "cuda" else -1, torch_dtype=torch.float16 if device == "cuda" else torch.float32)
        wh_hyps = [wh({"array": resample_poly(wav.astype(np.float64), 2, 3).astype(np.float32), "sampling_rate": 16000}, generate_kwargs={"language": "bengali", "task": "transcribe", "max_new_tokens": int(max_new_tokens)})["text"] for wav in int8_waves[:64]]
        wh_res = {**score_transcripts(int8_refs[:64], wh_hyps), "utf8_replacement_chars": sum(h.count("\ufffd") for h in wh_hyps)}
        del wh
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as exc:
        wh_res = {"error": str(exc), "utf8_replacement_chars": 0}

    acoustics = evaluate_acoustics(ckpt_pt, test_manifest, acoustic_root, polish=True, mode="phonological", limit=120, device=device)
    fp32_repl = sum(str(s.get("hyp", "")).count("\ufffd") for s in (asr_fp32.get("sample_transcripts") or []))
    return {
        "max_new_tokens": int(max_new_tokens),
        "utf8_replacement_chars": fp32_repl + int(int8_ov["utf8_replacement_chars"]) + int(wh_res.get("utf8_replacement_chars", 0)),
        "bangla_asr_fp32": asr_fp32, "bangla_asr_fp32_matched80": asr_fp32_m["overall"], "bangla_asr_safe_int8": int8_ov,
        "delta_per_int8_vs_fp32": round(int8_ov["per_pct"] - asr_fp32_m["overall"]["per_pct"], 2),
        "whisper_turbo_safe_int8": wh_res, "acoustics_dtw": acoustics,
        "cpu_1t_rtf": round(tot_audio / max(tot_wall, 1e-6), 1), "onnx_safe_int8_mb": round(onnx_int8.stat().st_size / 1e6, 2),
    }


def _run_22pt_lesion_sweep(ckpt_pt: Path, test_manifest: Path, acoustic_root: Path, device: str = "cuda", *, max_new_tokens: int = 440) -> dict:
    """Measure real sublayer lesion sensitivity on Voice v2."""
    from scripts.eval_voice_asr import BanglaASRJudge, score_transcripts
    from shobdo_voice.infer import load_model, speak
    from shobdo_voice.journal import read_jsonl
    from shobdo_voice.model import Polish

    rows, model, judge = read_jsonl(test_manifest)[:60], load_model(ckpt_pt, device=device), BanglaASRJudge(device=device)
    def _measure() -> dict:
        return score_transcripts([r["text"] for r in rows], judge.transcribe_batch([speak(model, r["text"], r["speaker"], polish=Polish())[0].numpy() for r in rows], max_new_tokens=max_new_tokens))

    def _ablate(pred) -> dict:
        saved = {}
        for name, mod in model.named_modules():
            if pred(name):
                saved[name] = mod.weight.data.clone()
                mod.weight.data.zero_()
        res = _measure()
        for name, mod in model.named_modules():
            if name in saved:
                mod.weight.data.copy_(saved[name])
        return res

    results = {"n_sentences": len(rows), "baseline": _measure(), "ablations": {
        "mute_encoder_attentions": _ablate(lambda n: n.startswith("encoder.blocks.") and n.endswith(".attention.out")),
        "mute_acoustic_1_to_3_conv_ffn": _ablate(lambda n: n.startswith("acoustic_stack.blocks.") and ".project" in n and any(f".{i}." in n for i in (1, 2, 3))),
    }}
    del judge
    return results


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--clean-bd-speaker", action="store_true")
    p.add_argument("--min-bd-clips", type=int, default=250)
    p.add_argument("--max-new-tokens", type=int, default=440)
    args = p.parse_args(argv)
    t0 = time.time()
    _ensure_pkgs()
    import soundfile as sf, torch
    from huggingface_hub import hf_hub_download
    from scripts._train_core import write_strict_json, write_tar_gz_from_dir
    from shobdo_interp.voice import summarize_voice_weights
    from shobdo_voice.config import Config
    from shobdo_voice.export import export as export_voice_onnx, metadata as voice_metadata
    from shobdo_voice.infer import load_model, speak
    from shobdo_voice.model import Polish
    from shobdo_voice.quantize import quantize_safe_int8
    from shobdo_voice.transplant import starting_checkpoint

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[wave-a-voice] Starting REAL multi-speaker Voice v2.0 campaign on {gpu_name} (sm={torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0})", flush=True)
    bkw = dict(schema_version=2, vocab_size=67, speakers=("in_female", "in_male", "bd_female", "bd_male"), locales=("bn-IN", "bn-BD", "en-US"), speaker_locales=(0, 0, 1, 1), speaker_f0_hz=(210.0, 120.0, 215.0, 125.0), speaker_film_dim=64, num_languages=2)
    cfg_lite, cfg_pro = Config(**bkw, acoustic_attention=False, pro_mode="none"), Config(**bkw, acoustic_attention=True, pro_mode="sf_plus")
    cfg_lite_p, cfg_pro_p = WORK / "cfg_lite_v2.json", WORK / "cfg_pro_v2.json"
    write_strict_json(cfg_lite_p, cfg_lite.to_dict()); write_strict_json(cfg_pro_p, cfg_pro.to_dict())

    raw_dir, corpus_summary = _ingest_multi_locale_corpus(cfg_lite, clean_bd_speaker=args.clean_bd_speaker, min_bd_clips=args.min_bd_clips)
    shutil.rmtree(WORK / "indictts_dl", ignore_errors=True)
    feat_dir, ann_v2 = WORK / "features", WORK / "ann_v2"
    for sp in ("train", "validation", "test"):
        _run_py([sys.executable, "-m", "shobdo_voice.prepare", "--inputs", str(raw_dir / f"{sp}.jsonl"), "--output", str(feat_dir), "--config", str(cfg_lite_p), "--split", sp, "--device", "cuda", "--resume"])
    shutil.rmtree(raw_dir / "audio", ignore_errors=True)
    _run_py([sys.executable, "-m", "shobdo_voice.annotate", "--features", str(feat_dir), "--output", str(ann_v2), "--dataset-revision", "shobdo_voice_v2_indictts_subakko", "--config", str(cfg_lite_p), "--device", "cuda", "--rules", "v2", "--normalize", "--min-pause-frames", "5", "--resume"])
    ann_summary = json.loads((ann_v2 / "summary.json").read_text(encoding="utf-8"))
    align_json = WORK / "align_lift.json"
    _run_py([sys.executable, "-c", f"import json; from pathlib import Path; from scripts.colab_wave_voice_and_interp import run_phonology_v2_alignment_benchmark; Path({str(align_json)!r}).write_text(json.dumps(run_phonology_v2_alignment_benchmark(limit=240)), encoding='utf-8')"])
    align_lift = json.loads(align_json.read_text(encoding="utf-8"))

    src_ckpt = torch.load(Path(hf_hub_download("n4ze3m/tiny-voca", "tiny-voca.pt")), map_location="cpu", weights_only=True)
    origin, init_lite_p, init_pro_p = {"source_repo": "n4ze3m/tiny-voca", "license": "Apache-2.0"}, WORK / "init_lite_v2.pt", WORK / "init_pro_v2.pt"
    torch.save(starting_checkpoint(src_ckpt, cfg_lite, origin, mode="articulatory"), init_lite_p)
    torch.save(starting_checkpoint(src_ckpt, cfg_pro, origin, mode="articulatory"), init_pro_p)
    del src_ckpt; gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    fast = ("A100" in gpu_name) or ("L4" in gpu_name)
    lite_steps, lite_gan, lite_mins = (22000, 12000, 75.0) if fast else (14000, 8000, 65.0)
    pro_steps, pro_gan, pro_mins = (18000, 10000, 65.0) if fast else (12000, 7000, 55.0)
    run_lite, run_pro = WORK / "run_lite_v2", WORK / "run_pro_v2"
    for rdir, cfgp, initp, steps, gan_s, mins, extra in ((run_lite, cfg_lite_p, init_lite_p, lite_steps, lite_gan, lite_mins, []), (run_pro, cfg_pro_p, init_pro_p, pro_steps, pro_gan, pro_mins, ["--max-parameters", "6000000"])):
        _run_py([sys.executable, "-m", "shobdo_voice.train", "--train", str(ann_v2 / "train.jsonl"), "--validation", str(ann_v2 / "validation.jsonl"), "--output", str(rdir), "--config", str(cfgp), "--init-from", str(initp), "--new-data", "--steps", str(steps), "--gan-start", str(gan_s), "--gan-ramp", "2500", "--batch-frames", "9000", "--max-batch", "32", "--learning-rate", "3e-4", "--save-every", "2000", "--keep-every", "4000", "--log-every", "100", "--max-minutes", str(mins), "--v2-losses", "--speaker-balanced", "--no-preload", "--no-cache", *extra])

    exp_dir = OUT / "voice_v2_models"
    exp_dir.mkdir(parents=True, exist_ok=True)
    lite_inf, pro_inf = run_lite / "inference.pt", run_pro / "inference.pt"
    models, onnxs, qres = {}, {}, {}
    for tag, inf_p, max_b in (("lite", lite_inf, None), ("pro", pro_inf, 14_000_000)):
        models[tag] = load_model(inf_p, device="cpu")
        fp32, onnxs[tag] = exp_dir / f"shobdo-voice-v2-{tag}-fp32.onnx", exp_dir / f"shobdo-voice-v2-{tag}-int8.onnx"
        export_voice_onnx(models[tag], fp32, external_noise=False, opset=17, polish=Polish())
        qres[tag] = quantize_safe_int8(fp32, onnxs[tag], **({"max_bytes": max_b} if max_b else {}))
        write_strict_json(exp_dir / f"shobdo-voice-v2-{tag}-int8.json", {**voice_metadata(models[tag], inf_p, Polish()), "quantization": "safe_int8", **qres[tag]})
        fp32.unlink(missing_ok=True)

    sample_dir = exp_dir / "samples"
    sample_dir.mkdir(exist_ok=True)
    m_lite_gpu = load_model(lite_inf, device="cuda")
    for spk, txt in {"in_female": "আমি বাংলায় গান গাই, কাঁটা আর বাড়ি, বিজ্ঞান ও শিক্ষা।", "in_male": "ড. মো. করিমের জ্বর ৯৮.৬°F, কিন্তু আজ আকাশ পরিষ্কার।", "bd_female": "ঢাকা থেকে চট্টগ্রাম যাওয়ার ট্রেনটা সকাল আটটায় ছাড়বে।", "bd_male": "আমাদের অফিসে আজকে নতুন প্রজেক্টের মিটিং আছে।"}.items():
        sf.write(sample_dir / f"voice_v2_{spk}.wav", speak(m_lite_gpu, txt, spk, polish=Polish())[0].numpy(), cfg_lite.sample_rate, subtype="PCM_16")

    eval_lite = _eval_voice_dual_asr_and_acoustics(lite_inf, onnxs["lite"], ann_v2 / "test.jsonl", feat_dir, cfg_lite, device="cuda", max_new_tokens=args.max_new_tokens)
    eval_pro = _eval_voice_dual_asr_and_acoustics(pro_inf, onnxs["pro"], ann_v2 / "test.jsonl", feat_dir, cfg_pro, device="cuda", max_new_tokens=args.max_new_tokens)
    lesions = _run_22pt_lesion_sweep(pro_inf, ann_v2 / "test.jsonl", feat_dir, device="cuda", max_new_tokens=args.max_new_tokens)
    write_tar_gz_from_dir(OUT / "voice_v2_bundle.tar.gz", exp_dir)
    plite, ppro = sum(p.numel() for p in models["lite"].parameters()), sum(p.numel() for p in models["pro"].parameters())
    payload = {
        "family": "voice_v2", "training_mode": "full_multi_locale_gan", "clean_bd_speaker": bool(args.clean_bd_speaker),
        "eval_max_new_tokens": int(args.max_new_tokens), "gpu": gpu_name, "elapsed_s": round(time.time() - t0, 1),
        "corpus": corpus_summary, "annotation_summary": {k: {kk: vv for kk, vv in v.items() if kk != "qc_quantiles"} for k, v in ann_summary.get("splits", {}).items()},
        "phonology_v2_alignment_lift": align_lift,
        "lite_v2": {"params": plite, "steps_requested": lite_steps, "eval": eval_lite, "safe_int8": qres["lite"]},
        "pro_a_sf_plus": {"params": ppro, "steps_requested": pro_steps, "eval": eval_pro, "safe_int8": qres["pro"]},
        "voice_v2_verification": {"params": {"lite_v2": plite, "pro_a_sf_plus": ppro}, "onnx_safe_int8_mb": eval_lite["onnx_safe_int8_mb"], "excluded_dsp_nodes": qres["lite"]["excluded_dsp_nodes"], "cpu_1t_rtf": eval_lite["cpu_1t_rtf"], "interpretability": summarize_voice_weights(models["lite"].state_dict())},
        "lesion_sweep": lesions,
    }
    write_strict_json(OUT / "voice_v2.json", payload)
    print(f"[wave-a-voice] DONE in {payload['elapsed_s']}s | Lite PER={eval_lite['bangla_asr_fp32']['overall']['per_pct']}% SafeINT8={eval_lite['onnx_safe_int8_mb']}MB RTF={eval_lite['cpu_1t_rtf']}x | Pro PER={eval_pro['bangla_asr_fp32']['overall']['per_pct']}%", flush=True)


if __name__ == "__main__":
    main()
