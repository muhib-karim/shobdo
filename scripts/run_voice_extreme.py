"""Extreme-Compute Shobdo Voice v1.0 Pipeline (H100 / A100):
1. Import SPRINGLab/IndicTTS_Bengali (CC-BY-4.0, utterance_id speaker recovery) + CUDA features
2. Controlled phonological vs naive CTC forced alignment
3. Controlled 3k ablations (naive G2P, plain English copy start)
4. Flagship Full Shobdo Voice v1.0 (4.53M params): 15k spectral -> 50k Adversarial GAN (8 critics) + 3-pt SWA
5. Pruned Shobdo Voice Lite v1.0 (3.79M params, ZERO acoustic self-attentions): 10k spectral -> 30k GAN
6. Full 317-sentence unseen test evaluation on independent BanglaASR + 100-sentence Whisper-Large-v3-Turbo dual ASR
   + Objective Acoustic Quality Suite (DTW MCD dB, MR-STFT, F0 error, Duration MAE) + 1-thread CPU RTF
7. Full 22-Point Layer-by-Layer Sublayer Lesion Sweep (all 11 blocks: Attn vs Conv+FFN) + 46-Phoneme PCA +
   10 Articulatory Contrast L2 Distances + Roy-Vetterli Effective Rank Anatomy + 4-Band Polish Ripple
8. 10 Curated 24 kHz Showcase Audio Samples + ONNX exports (<30 MB each) for both Full and Pruned Lite!
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
import soundfile as sf
import torch

ROOT = Path("/content/shobdo")
REPO = ROOT / "repo"
OUT = ROOT / "voice_extreme"
OUT.mkdir(parents=True, exist_ok=True)
ENV = {**os.environ, "PYTHONPATH": str(REPO), "PYTHONUNBUFFERED": "1"}


def run(cmd: list, label: str) -> float:
    t0 = time.time()
    print(f"\n=== [{label}] {' '.join(map(str, cmd))} ===", flush=True)
    subprocess.check_call([str(x) for x in cmd], env=ENV, cwd=str(REPO))
    dt = time.time() - t0
    print(f"=== [{label}] DONE in {dt:.1f}s ===", flush=True)
    return dt


def build_swa_inference(ckpt_paths: list[Path], weights: list[float], out_path: Path) -> None:
    """Average model weights across cosine-tail checkpoints into an inference checkpoint."""
    from shobdo_voice.config import CHECKPOINT_FORMAT
    from shobdo_voice.text import frontend_fingerprint, frontend_identity

    loaded = [torch.load(p, map_location="cpu", weights_only=True) for p in ckpt_paths]
    model_dicts = [
        {k.removeprefix("model."): v for k, v in st["system"].items() if k.startswith("model.")}
        for st in loaded
    ]
    avg = {}
    for k in model_dicts[0]:
        if model_dicts[0][k].is_floating_point():
            avg[k] = sum(w * d[k].float() for w, d in zip(weights, model_dicts)).to(model_dicts[0][k].dtype)
        else:
            avg[k] = model_dicts[-1][k]
    last = loaded[-1]
    torch.save({
        "format_version": CHECKPOINT_FORMAT,
        "config": last["config"],
        "step": last["step"],
        "frontend": {**frontend_identity(), "fingerprint": frontend_fingerprint()},
        "annotation": last.get("annotation"),
        "model": avg,
    }, out_path)
    print(f"Wrote {len(ckpt_paths)}-point SWA inference checkpoint -> {out_path}", flush=True)


def bench_onnx_cpu_1t(onnx_path: Path) -> dict:
    import onnxruntime as ort
    from shobdo_voice.text import phonemize

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
    bench_texts = [
        "আমি বাংলায় গান গাই, আমি বাংলার গান গাই।",
        "বিজ্ঞান ও প্রযুক্তির উন্নতিতে আজ আমাদের জীবন অনেক সহজ হয়ে গেছে।",
        "বাড়ি থেকে বারি আনতে গিয়ে কাঁটা ফুটে গেল।",
        "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির, জ্ঞান যেথা মুক্ত, যেথা গৃহের প্রাচীর।",
    ]
    # Warmup
    ph0 = phonemize(bench_texts[0])
    sess.run(None, {
        "tokens": np.array([ph0.ids], dtype=np.int64),
        "weight": np.array([ph0.weight], dtype=np.int64),
        "voice": np.array([0], dtype=np.int64),
        "speed": np.array([1.0], dtype=np.float32),
        "pitch_shift": np.array([0.0], dtype=np.float32),
        "pitch_range": np.array([1.0], dtype=np.float32),
    })
    total_audio_s, total_wall_s = 0.0, 0.0
    for txt in bench_texts:
        ph = phonemize(txt)
        feed = {
            "tokens": np.array([ph.ids], dtype=np.int64),
            "weight": np.array([ph.weight], dtype=np.int64),
            "voice": np.array([0], dtype=np.int64),
            "speed": np.array([1.0], dtype=np.float32),
            "pitch_shift": np.array([0.0], dtype=np.float32),
            "pitch_range": np.array([1.0], dtype=np.float32),
        }
        t0 = time.perf_counter()
        audio, _ = sess.run(None, feed)
        total_wall_s += time.perf_counter() - t0
        total_audio_s += audio.shape[-1] / 24000.0
    return {
        "file": onnx_path.name,
        "size_mb": round(onnx_path.stat().st_size / 1e6, 2),
        "cpu_1t_realtime_factor": round(total_audio_s / max(total_wall_s, 1e-6), 1),
        "bench_audio_s": round(total_audio_s, 2),
        "bench_wall_s": round(total_wall_s, 3),
    }


def run_deep_interpretability(ckpt_best: Path, ckpt_step0: Path, test_manifest: Path, out_json: Path, device: str = "cuda") -> dict:
    """Full 22-point layer-by-layer lesion sweep + 46-phoneme PCA + L2 distances + effective ranks + ripple."""
    sys.path.insert(0, str(REPO))
    from scripts.eval_voice_asr import BanglaASRJudge, score_transcripts
    from scripts.run_voice_v02_gan_and_interp import compute_2d_pca, compute_effective_rank, harmonic_ripple_db
    from shobdo_voice.infer import load_model, speak
    from shobdo_voice.model import Polish
    from shobdo_voice.text import NASAL_VOWELS, ORAL_VOWELS, SYMBOLS, SYMBOL_TO_ID

    model = load_model(ckpt_best, "cpu")
    state0 = torch.load(ckpt_step0, map_location="cpu", weights_only=True)
    emb_tr = model.tokens.weight.detach().numpy()
    emb_s0 = state0["model"]["tokens.weight"].detach().numpy()

    # 1. 2D PCA of 46 Bengali symbols (trained + step-0 projection in shared basis)
    pca_xy = compute_2d_pca(emb_tr)
    points = []
    for idx, sym in enumerate(SYMBOLS):
        if idx < 10:
            group = "special"
        elif sym in ORAL_VOWELS:
            group = "oral_vowel"
        elif sym in NASAL_VOWELS:
            group = "nasal_vowel"
        elif sym in ("w", "q", "R"):
            group = "retroflex"
        else:
            group = "consonant"
        points.append({"symbol": sym, "group": group, "x": round(float(pca_xy[idx, 0]), 4), "y": round(float(pca_xy[idx, 1]), 4)})

    contrast_pairs = [
        ("ট vs ত (w vs t)", "w", "t"),
        ("ড vs দ (q vs d)", "q", "d"),
        ("ড় vs র (R vs r)", "R", "r"),
        ("ড় vs ড (R vs q)", "R", "q"),
        ("আঁ vs আ (a~ vs a)", "a~", "a"),
        ("অঁ vs অ (O~ vs O)", "O~", "O"),
        ("ইঁ vs ই (i~ vs i)", "i~", "i"),
        ("উঁ vs উ (u~ vs u)", "u~", "u"),
        ("অ vs ও (O vs o)", "O", "o"),
        ("এ vs অ্যা (e vs E)", "e", "E"),
    ]
    pair_distances = []
    for label, a, b in contrast_pairs:
        ia, ib = SYMBOL_TO_ID[a], SYMBOL_TO_ID[b]
        d0 = float(np.linalg.norm(emb_s0[ia] - emb_s0[ib]))
        d2 = float(np.linalg.norm(emb_tr[ia] - emb_tr[ib]))
        pair_distances.append({"pair": label, "step0_l2": round(d0, 3), "trained_l2": round(d2, 3)})

    # 2. Full weight-matrix Roy-Vetterli effective rank anatomy
    anatomy = []
    for name, p in model.named_parameters():
        if p.ndim >= 2 and p.numel() >= 4096:
            pct, erank, max_r = compute_effective_rank(p.detach().numpy())
            anatomy.append({
                "name": name,
                "shape": list(p.shape),
                "params": int(p.numel()),
                "effective_rank": erank,
                "max_rank": max_r,
                "rank_pct": pct,
            })

    # 3. Full 22-Point Layer-by-Layer Sublayer Lesion Sweep (all 11 blocks: Attn vs Conv+FFN) + All-5 Acoustic Attn
    all_test = [json.loads(l) for l in test_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    probe_rows = [r for r in all_test if r["speaker"] == "female"][:20] + [r for r in all_test if r["speaker"] == "male"][:20]
    refs = [r["text"] for r in probe_rows]
    model_gpu = load_model(ckpt_best, device)
    judge = BanglaASRJudge(device)

    def eval_probe() -> dict:
        waves = [speak(model_gpu, r["text"], r["speaker"], polish=Polish())[0].numpy() for r in probe_rows]
        sc = score_transcripts(refs, judge.transcribe_batch(waves))
        return {"per_pct": sc["per_pct"], "cer_pct": sc["cer_pct"], "wer_pct": sc["wer_pct"]}

    score_full = eval_probe()
    print("Lesion baseline (full v1.0):", score_full, flush=True)

    # All 5 acoustic attentions muted together
    saved = []
    with torch.no_grad():
        for blk in model_gpu.acoustic_stack.blocks:
            saved.append((blk.attention.out.weight.clone(), blk.attention.out.bias.clone()))
            blk.attention.out.weight.zero_()
            blk.attention.out.bias.zero_()
    score_no_ac_attn = eval_probe()
    with torch.no_grad():
        for blk, (w, b) in zip(model_gpu.acoustic_stack.blocks, saved):
            blk.attention.out.weight.copy_(w)
            blk.attention.out.bias.copy_(b)

    # Acoustic blocks 1..3 Conv+FFN muted together (control)
    saved_ffn = []
    with torch.no_grad():
        for blk in model_gpu.acoustic_stack.blocks[:3]:
            saved_ffn.append((blk.project.weight.clone(), blk.project.bias.clone()))
            blk.project.weight.zero_()
            blk.project.bias.zero_()
    score_no_ac_ffn = eval_probe()
    with torch.no_grad():
        for blk, (w, b) in zip(model_gpu.acoustic_stack.blocks[:3], saved_ffn):
            blk.project.weight.copy_(w)
            blk.project.bias.copy_(b)

    # Per-block sweep across ALL 11 blocks (4 Encoder + 2 Prosody + 5 Acoustic)
    layer_sweep = []
    stacks = [
        ("Encoder", model_gpu.encoder.blocks),
        ("Prosody", model_gpu.prosody_stack.blocks),
        ("Acoustic", model_gpu.acoustic_stack.blocks),
    ]
    for stack_name, blocks in stacks:
        for bi, blk in enumerate(blocks):
            # Mute Attention
            with torch.no_grad():
                aw, ab = blk.attention.out.weight.clone(), blk.attention.out.bias.clone()
                blk.attention.out.weight.zero_()
                blk.attention.out.bias.zero_()
            sc_a = eval_probe()
            with torch.no_grad():
                blk.attention.out.weight.copy_(aw)
                blk.attention.out.bias.copy_(ab)

            # Mute Conv+FFN
            with torch.no_grad():
                pw, pb = blk.project.weight.clone(), blk.project.bias.clone()
                blk.project.weight.zero_()
                blk.project.bias.zero_()
            sc_f = eval_probe()
            with torch.no_grad():
                blk.project.weight.copy_(pw)
                blk.project.bias.copy_(pb)

            entry = {
                "stack": stack_name,
                "block": bi,
                "label": f"{stack_name} {bi}",
                "attn_mute_per_pct": sc_a["per_pct"],
                "attn_delta_per": round(sc_a["per_pct"] - score_full["per_pct"], 2),
                "ffn_mute_per_pct": sc_f["per_pct"],
                "ffn_delta_per": round(sc_f["per_pct"] - score_full["per_pct"], 2),
            }
            layer_sweep.append(entry)
            print("  Lesion", entry["label"], f"Attn dPER={entry['attn_delta_per']:+.2f}% | FFN dPER={entry['ffn_delta_per']:+.2f}%", flush=True)

    # 4. Sibilant ripple comparison (Raw vs Polish)
    sib_sent = "শান্তি, শিক্ষা, শাসন, শেষ, শিশু, শস্য ও স্বাধীন দেশের মানুষ।"
    w_raw = speak(model_gpu, sib_sent, "female", polish=None)[0].numpy()
    w_pol = speak(model_gpu, sib_sent, "female", polish=Polish())[0].numpy()
    ripple = {"sentence": sib_sent, "raw_db": harmonic_ripple_db(w_raw), "polished_db": harmonic_ripple_db(w_pol)}

    ac_attn_params = sum(
        blk.attention.qkv.weight.numel() + blk.attention.qkv.bias.numel() + blk.attention.out.weight.numel() + blk.attention.out.bias.numel()
        for blk in model.acoustic_stack.blocks
    )
    total_params = sum(p.numel() for p in model.parameters())

    payload = {
        "total_params": int(total_params),
        "acoustic_attention_params": int(ac_attn_params),
        "acoustic_attention_pct": round(100.0 * ac_attn_params / total_params, 1),
        "phoneme_pca": points,
        "articulatory_distances": pair_distances,
        "weight_anatomy": anatomy,
        "lesion_paradox": {
            "n_sentences": len(probe_rows),
            "full_v02": score_full,
            "mute_all_5_acoustic_attentions": score_no_ac_attn,
            "mute_acoustic_1_to_3_conv_ffn": score_no_ac_ffn,
        },
        "layer_lesion_sweep": layer_sweep,
        "polish_ripple": ripple,
    }
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Deep interpretability saved:", out_json, flush=True)
    return payload


def main():
    t_start = time.time()
    sys.path.insert(0, str(REPO))
    from shobdo_voice.config import CHECKPOINT_FORMAT, Config
    from shobdo_voice.infer import load_model, speak
    from shobdo_voice.model import Polish
    from shobdo_voice.text import frontend_fingerprint, frontend_identity

    summary: dict = {"timings_s": {}, "pipeline": "voice_extreme_v1.0"}

    # 1. Import IndicTTS_Bengali
    raw_dir = OUT / "indictts24"
    if not (raw_dir / "indictts.json").exists():
        shards = sorted((ROOT / "indictts" / "data").glob("*.parquet"))
        summary["timings_s"]["import"] = run(
            [sys.executable, "-m", "shobdo_voice.indictts", "--inputs", *shards, "--output", raw_dir,
             "--validation-permille", "40", "--test-permille", "40"],
            "import_indictts",
        )
    summary["import"] = json.loads((raw_dir / "indictts.json").read_text())

    # 2. CUDA acoustic features
    feat_dir = OUT / "features"
    for split in ("validation", "test", "train"):
        meta_p = feat_dir / f"{split}.preparation.json"
        if not meta_p.exists() or not json.loads(meta_p.read_text()).get("complete"):
            summary["timings_s"][f"prepare_{split}"] = run(
                [sys.executable, "-m", "shobdo_voice.prepare", "--inputs", raw_dir / f"{split}.jsonl",
                 "--split", split, "--output", feat_dir, "--device", "cuda", "--resume"],
                f"prepare_{split}",
            )

    # 3. Phonological vs Naive CTC Forced Alignment
    for mode, name in (("phonological", "ann_phon"), ("naive", "ann_naive")):
        ann_dir = OUT / name
        meta_p = ann_dir / "annotations.json"
        if not meta_p.exists() or not json.loads(meta_p.read_text()).get("complete"):
            summary["timings_s"][f"annotate_{mode}"] = run(
                [sys.executable, "-m", "shobdo_voice.annotate", "--features", feat_dir, "--output", ann_dir,
                 "--dataset-revision", "indictts_bengali_ccby4", "--device", "cuda", "--mode", mode, "--resume"],
                f"annotate_{mode}",
            )
        ann_meta = json.loads(meta_p.read_text())
        summary[f"alignment_{mode}"] = ann_meta.get("summary") or ann_meta

    # 4. Build Step-0 transplants (articulatory, plain, and pruned lite!)
    tv_ckpt = ROOT / "tiny-voca" / "tiny-voca.pt"
    start_art = OUT / "start_articulatory.pt"
    start_plain = OUT / "start_plain.pt"
    start_lite = OUT / "start_lite.pt"
    lite_cfg_path = OUT / "config_lite.json"
    lite_cfg_path.write_text(json.dumps(Config(acoustic_attention=False).to_dict(), indent=2) + "\n")

    run([sys.executable, "-m", "shobdo_voice.transplant", "--source", tv_ckpt, "--output", start_art, "--mode", "articulatory"], "transplant_articulatory")
    run([sys.executable, "-m", "shobdo_voice.transplant", "--source", tv_ckpt, "--output", start_plain, "--mode", "plain"], "transplant_plain")
    run([sys.executable, "-m", "shobdo_voice.transplant", "--source", tv_ckpt, "--output", start_lite, "--mode", "articulatory", "--no-acoustic-attention"], "transplant_lite")

    s0 = torch.load(start_art, map_location="cpu", weights_only=True)
    step0_inf = OUT / "step0_inference.pt"
    torch.save({
        "format_version": CHECKPOINT_FORMAT, "config": s0["config"], "step": 0,
        "frontend": {**frontend_identity(), "fingerprint": frontend_fingerprint()},
        "annotation": "step0",
        "model": {k.removeprefix("model."): v for k, v in s0["system"].items() if k.startswith("model.")},
    }, step0_inf)

    # 5. Training Runs: 3k ablations + 15k Spectral -> 50k GAN Full + 10k Spectral -> 30k GAN Pruned Lite!
    runs_dir = OUT / "runs"
    common_ab = [
        "--device", "cuda", "--batch-frames", "6000", "--max-batch", "16",
        "--learning-rate", "3e-4", "--warmup", "100", "--teacher-hold", "200", "--teacher-ramp", "200",
        "--gan-start", "100000", "--validation-size", "48", "--save-every", "1500", "--log-every", "200",
        "--max-seconds", "3600",
    ]
    run_naive = runs_dir / "ablation_naive_3k"
    if not (run_naive / "inference.pt").exists():
        summary["timings_s"]["train_naive_3k"] = run(
            [sys.executable, "-m", "shobdo_voice.train",
             "--train", OUT / "ann_naive" / "train.jsonl", "--validation", OUT / "ann_naive" / "validation.jsonl",
             "--output", run_naive, "--init-from", start_art, "--new-data", "--steps", "3000", *common_ab],
            "train_ablation_naive_3k",
        )

    run_plain = runs_dir / "ablation_plain_3k"
    if not (run_plain / "inference.pt").exists():
        summary["timings_s"]["train_plain_3k"] = run(
            [sys.executable, "-m", "shobdo_voice.train",
             "--train", OUT / "ann_phon" / "train.jsonl", "--validation", OUT / "ann_phon" / "validation.jsonl",
             "--output", run_plain, "--init-from", start_plain, "--new-data", "--steps", "3000", *common_ab],
            "train_ablation_plain_3k",
        )

    # 5C. Flagship Spectral Stage: 15,000 steps
    run_spec = runs_dir / "shobdo_v01_spec15k"
    if not (run_spec / "last.pt").exists():
        summary["timings_s"]["train_spec_15k"] = run(
            [sys.executable, "-m", "shobdo_voice.train",
             "--train", OUT / "ann_phon" / "train.jsonl", "--validation", OUT / "ann_phon" / "validation.jsonl",
             "--output", run_spec, "--init-from", start_art, "--new-data", "--steps", "15000",
             "--device", "cuda", "--batch-frames", "8000", "--max-batch", "24",
             "--learning-rate", "3e-4", "--warmup", "200", "--teacher-hold", "300", "--teacher-ramp", "400",
             "--gan-start", "100000", "--validation-size", "64", "--save-every", "3000", "--keep-every", "5000",
             "--log-every", "250", "--max-seconds", "5400"],
            "train_flagship_spectral_15k",
        )

    # 5D. Flagship Adversarial Waveform GAN Stage: 15,000 -> 50,000 steps (35k GAN steps with 8 critics!)
    run_gan = runs_dir / "shobdo_v10_gan50k"
    if not (run_gan / "last.pt").exists():
        summary["timings_s"]["train_gan_50k"] = run(
            [sys.executable, "-m", "shobdo_voice.train",
             "--train", OUT / "ann_phon" / "train.jsonl", "--validation", OUT / "ann_phon" / "validation.jsonl",
             "--output", run_gan, "--init-from", run_spec / "last.pt", "--steps", "50000",
             "--device", "cuda", "--batch-frames", "8000", "--max-batch", "24",
             "--learning-rate", "1.5e-4", "--warmup", "300", "--lr-half-life", "60000",
             "--teacher-hold", "0", "--teacher-ramp", "1", "--teacher-final", "0.0",
             "--gan-start", "15000", "--gan-ratio", "0.5", "--gan-ramp", "3000",
             "--validation-size", "64", "--save-every", "2500", "--keep-every", "5000",
             "--log-every", "500", "--max-seconds", "10800"],
            "train_flagship_gan_50k",
        )

    # Build 3-point SWA checkpoint from steps 40k, 45k, 50k
    swa_ckpts = [p for p in (run_gan / "step-00040000.pt", run_gan / "step-00045000.pt", run_gan / "last.pt") if p.exists()]
    gan_swa_inf = run_gan / "inference_swa.pt"
    if len(swa_ckpts) == 3:
        build_swa_inference(swa_ckpts, [0.25, 0.35, 0.40], gan_swa_inf)
    else:
        shutil.copy2(run_gan / "inference.pt", gan_swa_inf)

    # 5E. Pruned Zero-Acoustic-Attention Model (shobdo-voice-lite, 3.79M params): 10k spectral -> 30k GAN
    run_lite_spec = runs_dir / "shobdo_lite_spec10k"
    if not (run_lite_spec / "last.pt").exists():
        summary["timings_s"]["train_lite_spec_10k"] = run(
            [sys.executable, "-m", "shobdo_voice.train",
             "--train", OUT / "ann_phon" / "train.jsonl", "--validation", OUT / "ann_phon" / "validation.jsonl",
             "--config", lite_cfg_path,
             "--output", run_lite_spec, "--init-from", start_lite, "--new-data", "--steps", "10000",
             "--device", "cuda", "--batch-frames", "8000", "--max-batch", "24",
             "--learning-rate", "3e-4", "--warmup", "150", "--teacher-hold", "250", "--teacher-ramp", "300",
             "--gan-start", "100000", "--validation-size", "64", "--save-every", "2500", "--keep-every", "5000",
             "--log-every", "500", "--max-seconds", "3600"],
            "train_lite_spectral_10k",
        )

    run_lite_gan = runs_dir / "shobdo_lite_gan30k"
    if not (run_lite_gan / "last.pt").exists():
        summary["timings_s"]["train_lite_gan_30k"] = run(
            [sys.executable, "-m", "shobdo_voice.train",
             "--train", OUT / "ann_phon" / "train.jsonl", "--validation", OUT / "ann_phon" / "validation.jsonl",
             "--config", lite_cfg_path,
             "--output", run_lite_gan, "--init-from", run_lite_spec / "last.pt", "--steps", "30000",
             "--device", "cuda", "--batch-frames", "8000", "--max-batch", "24",
             "--learning-rate", "1.5e-4", "--warmup", "200", "--lr-half-life", "50000",
             "--teacher-hold", "0", "--teacher-ramp", "1", "--teacher-final", "0.0",
             "--gan-start", "10000", "--gan-ratio", "0.5", "--gan-ramp", "2500",
             "--validation-size", "64", "--save-every", "2500", "--keep-every", "5000",
             "--log-every", "500", "--max-seconds", "7200"],
            "train_lite_gan_30k",
        )

    # 6. Full 317-Sentence Unseen Test Set Evaluation on Independent BanglaASR
    eval_dir = OUT / "eval"
    eval_dir.mkdir(exist_ok=True)
    test_manifest = OUT / "ann_phon" / "test.jsonl"
    eval_jobs = [
        ("human_recordings", None, False, "phonological"),
        ("step0_transplant", step0_inf, False, "phonological"),
        ("ablation_naive_3k", run_naive / "inference.pt", False, "naive"),
        ("ablation_plain_3k", run_plain / "inference.pt", False, "phonological"),
        ("shobdo_v01_raw", run_spec / "inference.pt", True, "phonological"),
        ("shobdo_v01_polish", run_spec / "inference.pt", False, "phonological"),
        ("shobdo_v02_gan_raw", gan_swa_inf, True, "phonological"),
        ("shobdo_v02_gan_polish", gan_swa_inf, False, "phonological"),
        ("shobdo_lite_gan_polish", run_lite_gan / "inference.pt", False, "phonological"),
    ]
    summary["asr_eval"] = {}
    for name, ckpt, plain_flag, mode in eval_jobs:
        out_json = eval_dir / f"{name}.json"
        cmd = [sys.executable, str(REPO / "scripts" / "eval_voice_asr.py"),
               "--test-manifest", test_manifest, "--acoustic-root", feat_dir,
               "--mode", mode, "--limit", "400", "--device", "cuda", "--output", out_json]
        if ckpt is not None:
            cmd += ["--checkpoint", ckpt]
        if plain_flag:
            cmd.append("--plain")
        run(cmd, f"asr_eval_{name}")
        summary["asr_eval"][name] = json.loads(out_json.read_text())

    # 7. Objective Acoustic Quality Suite (MCD dB, MR-STFT, F0 error, Duration MAE)
    ac_jobs = [
        ("shobdo_v01_polish", run_spec / "inference.pt", False),
        ("shobdo_v02_gan_raw", gan_swa_inf, True),
        ("shobdo_v02_gan_polish", gan_swa_inf, False),
        ("shobdo_lite_gan_polish", run_lite_gan / "inference.pt", False),
    ]
    summary["acoustic_metrics"] = {}
    for name, ckpt, plain_flag in ac_jobs:
        out_ac = eval_dir / f"acoustics_{name}.json"
        cmd = [sys.executable, str(REPO / "scripts" / "eval_voice_acoustics.py"),
               "--checkpoint", ckpt, "--test-manifest", test_manifest,
               "--acoustic-root", feat_dir, "--limit", "100", "--device", "cuda", "--output", out_ac]
        if plain_flag:
            cmd.append("--plain")
        run(cmd, f"acoustics_{name}")
        summary["acoustic_metrics"][name] = json.loads(out_ac.read_text())

    # 8. Export ONNX for BOTH Full v1.0 (50k GAN SWA) and Pruned Lite v1.0 (30k GAN) + 1T CPU RTF
    export_dir = OUT / "export"
    export_dir.mkdir(exist_ok=True)
    best_ckpt = gan_swa_inf
    summary["recommended_voice_checkpoint"] = "v1.0-gan-50k-swa"

    onnx_full = export_dir / "shobdo-voice-v0.1.onnx"
    onnx_lite = export_dir / "shobdo-voice-lite-v0.1.onnx"
    run([sys.executable, "-m", "shobdo_voice.export", "--checkpoint", best_ckpt, "--output", onnx_full], "export_onnx_full")
    run([sys.executable, "-m", "shobdo_voice.export", "--checkpoint", run_lite_gan / "inference.pt", "--output", onnx_lite], "export_onnx_lite")

    summary["onnx_export"] = bench_onnx_cpu_1t(onnx_full)
    summary["onnx_export_lite"] = bench_onnx_cpu_1t(onnx_lite)
    print("ONNX Full:", summary["onnx_export"], "| ONNX Lite:", summary["onnx_export_lite"], flush=True)

    # 9. Deep Mechanistic Interpretability (22-point layer sweep + PCA + L2 + rank + ripple)
    interp = run_deep_interpretability(best_ckpt, step0_inf, test_manifest, export_dir / "inside_data.json", device="cuda")
    summary["interpretability"] = {
        "acoustic_attention_pct": interp["acoustic_attention_pct"],
        "lesion_paradox": interp["lesion_paradox"],
        "layer_lesion_sweep": interp["layer_lesion_sweep"],
        "articulatory_distances": interp["articulatory_distances"],
        "polish_ripple": interp["polish_ripple"],
    }

    # 10. Secondary Independent ASR Cross-Check (openai/whisper-large-v3-turbo, 100 balanced sentences!)
    try:
        from scipy.signal import resample_poly
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        from scripts.eval_voice_asr import score_transcripts

        all_test = [json.loads(l) for l in test_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
        probe = [r for r in all_test if r["speaker"] == "female"][:50] + [r for r in all_test if r["speaker"] == "male"][:50]
        refs = [r["text"] for r in probe]

        w_name = "openai/whisper-large-v3-turbo"
        w_proc = WhisperProcessor.from_pretrained(w_name)
        w_mod = WhisperForConditionalGeneration.from_pretrained(w_name, torch_dtype=torch.float16).to("cuda").eval()

        def transcribe_turbo(waves_24k: list[np.ndarray]) -> list[str]:
            w16 = [resample_poly(w.astype(np.float64), 2, 3).astype(np.float32) for w in waves_24k]
            out_txts = []
            for i in range(0, len(w16), 8):
                feats = w_proc(w16[i:i + 8], sampling_rate=16000, return_tensors="pt").input_features.to("cuda", dtype=torch.float16)
                with torch.inference_mode():
                    ids = w_mod.generate(feats, language="bn", task="transcribe", max_new_tokens=160)
                out_txts.extend(w_proc.batch_decode(ids, skip_special_tokens=True))
            return out_txts

        human_w = [torch.load(feat_dir / r["path"], map_location="cpu", weights_only=True)["wave"].numpy() for r in probe]
        m_spec = load_model(run_spec / "inference.pt", "cuda")
        spec_w = [speak(m_spec, r["text"], r["speaker"], polish=Polish())[0].numpy() for r in probe]
        m_gan = load_model(best_ckpt, "cuda")
        gan_w = [speak(m_gan, r["text"], r["speaker"], polish=Polish())[0].numpy() for r in probe]
        m_lite = load_model(run_lite_gan / "inference.pt", "cuda")
        lite_w = [speak(m_lite, r["text"], r["speaker"], polish=Polish())[0].numpy() for r in probe]

        summary["dual_asr_whisper_turbo"] = {
            "human_recordings": score_transcripts(refs, transcribe_turbo(human_w)),
            "shobdo_v01_polish": score_transcripts(refs, transcribe_turbo(spec_w)),
            "shobdo_v02_gan_polish": score_transcripts(refs, transcribe_turbo(gan_w)),
            "shobdo_lite_gan_polish": score_transcripts(refs, transcribe_turbo(lite_w)),
        }
        print("Dual ASR (100 sentences):", json.dumps({k: v["wer_pct"] for k, v in summary["dual_asr_whisper_turbo"].items()}), flush=True)
    except Exception as exc:
        print(f"[WARN] Secondary whisper-large-v3-turbo skipped: {exc}", flush=True)

    # 11. Render 10 Curated 24 kHz Showcase WAVs (Spectral vs 50k GAN vs Pruned Lite vs Raw/Polish)
    samples_dir = export_dir / "samples"
    samples_dir.mkdir(exist_ok=True)
    m_spec_cpu = load_model(run_spec / "inference.pt", "cpu")
    m_gan_cpu = load_model(best_ckpt, "cpu")
    m_lite_cpu = load_model(run_lite_gan / "inference.pt", "cpu")

    showcase = [
        ("01_tagore_female", m_spec_cpu, "female", "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির, জ্ঞান যেথা মুক্ত, যেথা গৃহের প্রাচীর।", True),
        ("02_everyday_male", m_spec_cpu, "male", "বাংলাদেশ ও পশ্চিমবঙ্গের কোটি মানুষের ভাষা বাংলা। আজ ব্রাউজারের ভেতরেই শোনা যাচ্ছে শব্দ ভয়েস।", True),
        ("03_minimal_pairs_female", m_gan_cpu, "female", "বাড়ি আর বারি, কাঁটা আর কাটা, ছোট গল্প আর বড় স্বপ্ন।", True),
        ("04_polish_before", m_gan_cpu, "female", "শান্তি, শিক্ষা, বিজ্ঞান ও স্বাধীন দেশের মানুষ।", False),
        ("05_polish_after", m_gan_cpu, "female", "শান্তি, শিক্ষা, বিজ্ঞান ও স্বাধীন দেশের মানুষ।", True),
        ("06_v02_gan_tagore_female", m_gan_cpu, "female", "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির, জ্ঞান যেথা মুক্ত, যেথা গৃহের প্রাচীর।", True),
        ("07_v02_gan_everyday_male", m_gan_cpu, "male", "বাংলাদেশ ও পশ্চিমবঙ্গের কোটি মানুষের ভাষা বাংলা। আজ ব্রাউজারের ভেতরেই শোনা যাচ্ছে শব্দ ভয়েস।", True),
        ("08_lite_tagore_female", m_lite_cpu, "female", "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির, জ্ঞান যেথা মুক্ত, যেথা গৃহের প্রাচীর।", True),
        ("09_lite_everyday_male", m_lite_cpu, "male", "বাংলাদেশ ও পশ্চিমবঙ্গের কোটি মানুষের ভাষা বাংলা। আজ ব্রাউজারের ভেতরেই শোনা যাচ্ছে শব্দ ভয়েস।", True),
        ("10_conjuncts_female", m_gan_cpu, "female", "বিজ্ঞান, ক্ষমা, শিক্ষা, পদ্মা, দুঃখ ও ব্রাহ্মণ শব্দগুলোতে বাংলার ফলা ও স্বরসঙ্গতি স্পষ্ট।", True),
    ]
    for stem, mod, voice, txt, use_polish in showcase:
        wav, _, _ = speak(mod, txt, voice, polish=Polish() if use_polish else None)
        sf.write(samples_dir / f"{stem}.wav", wav.numpy(), 24000, subtype="PCM_16")

    # Record training curves (validation mel trajectory) for charts
    curves = {}
    for cname, rdir in (("naive_3k", run_naive), ("plain_3k", run_plain), ("spec_15k", run_spec), ("gan_50k", run_gan), ("lite_gan_30k", run_lite_gan)):
        mp = rdir / "metrics.jsonl"
        if mp.exists():
            pts = []
            for line in mp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                if "validation_predicted_mel" in obj:
                    pts.append({
                        "step": obj["step"],
                        "val_pred_mel": round(obj["validation_predicted_mel"], 4),
                        "val_tf_mel": round(obj["validation_teacher_forced_mel"], 4),
                        "val_f0_st": round(obj["validation_pitch_error_semitones"], 3),
                    })
            curves[cname] = pts
    summary["training_curves"] = curves

    summary["total_elapsed_s"] = round(time.time() - t_start, 1)
    (OUT / "voice_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== SHOBDO VOICE EXTREME v1.0 COMPLETE in {summary['total_elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
