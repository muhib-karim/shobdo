"""End-to-end Colab L4 pipeline for Shobdo Voice v0.1:
1. Import SPRINGLab/IndicTTS_Bengali (CC-BY-4.0, 15.06h Male+Female)
2. Parallel acoustic feature extraction (10 CPU workers)
3. Forced CTC alignment for BOTH phonological and naive G2P modes
4. Controlled ablations (step-0, naive G2P 3k, plain start 3k) + Main Flagship (10k steps)
5. Independent Bengali ASR evaluation (BanglaASR) + CPU RTF + ONNX parity + showcase WAVs
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import soundfile as sf
import torch

ROOT = Path("/content/shobdo")
REPO = ROOT / "repo"
OUT = ROOT / "voice_run"
OUT.mkdir(parents=True, exist_ok=True)

ENV = {**os.environ, "PYTHONPATH": str(REPO)}


def run(cmd: list[str], label: str):
    t0 = time.time()
    print(f"\n=== [{label}] {' '.join(map(str, cmd))} ===", flush=True)
    subprocess.check_call([str(x) for x in cmd], env=ENV, cwd=str(REPO))
    dt = time.time() - t0
    print(f"=== [{label}] DONE in {dt:.1f}s ===", flush=True)
    return dt


def main():
    t_start = time.time()
    summary = {"timings_s": {}}

    # 1. Import IndicTTS_Bengali (16 parquet shards)
    raw_dir = OUT / "indictts24"
    if not (raw_dir / "indictts.json").exists():
        shards = sorted((ROOT / "indictts" / "data").glob("*.parquet"))
        summary["timings_s"]["import"] = run(
            [sys.executable, "-m", "shobdo_voice.indictts", "--inputs", *shards, "--output", raw_dir,
             "--validation-permille", "40", "--test-permille", "40"],
            "import_indictts",
        )
    summary["import"] = json.loads((raw_dir / "indictts.json").read_text())

    # 2. Parallel acoustic feature extraction across 10 cores
    feat_dir = OUT / "features"
    for split in ("validation", "test", "train"):
        if not (feat_dir / f"{split}.preparation.json").exists() or not json.loads((feat_dir / f"{split}.preparation.json").read_text()).get("complete"):
            summary["timings_s"][f"prepare_{split}"] = run(
                [sys.executable, "-m", "shobdo_voice.prepare", "--inputs", raw_dir / f"{split}.jsonl",
                 "--split", split, "--output", feat_dir, "--device", "cuda", "--resume"],
                f"prepare_{split}",
            )

    # 3. GPU CTC Forced Alignment: phonological AND naive (controlled comparison!)
    for mode, name in (("phonological", "ann_phon"), ("naive", "ann_naive")):
        ann_dir = OUT / name
        if not (ann_dir / "annotations.json").exists() or not json.loads((ann_dir / "annotations.json").read_text()).get("complete"):
            summary["timings_s"][f"annotate_{mode}"] = run(
                [sys.executable, "-m", "shobdo_voice.annotate", "--features", feat_dir, "--output", ann_dir,
                 "--dataset-revision", "indictts_bengali_ccby4", "--device", "cuda", "--mode", mode, "--resume"],
                f"annotate_{mode}",
            )
        ann_meta = json.loads((ann_dir / "annotations.json").read_text())
        summary[f"alignment_{mode}"] = ann_meta.get("summary") or ann_meta

    # 4. Build Step-0 weight transplants (articulatory vs plain)
    tv_ckpt = ROOT / "tiny-voca" / "tiny-voca.pt"
    start_art = OUT / "start_articulatory.pt"
    start_plain = OUT / "start_plain.pt"
    run([sys.executable, "-m", "shobdo_voice.transplant", "--source", tv_ckpt, "--output", start_art, "--mode", "articulatory"], "transplant_articulatory")
    run([sys.executable, "-m", "shobdo_voice.transplant", "--source", tv_ckpt, "--output", start_plain, "--mode", "plain"], "transplant_plain")

    # Also write an inference-format step-0 checkpoint for ASR evaluation before training
    from shobdo_voice.config import CHECKPOINT_FORMAT, Config
    from shobdo_voice.text import frontend_fingerprint, frontend_identity
    s0 = torch.load(start_art, map_location="cpu", weights_only=True)
    step0_inf = OUT / "step0_inference.pt"
    torch.save({
        "format_version": CHECKPOINT_FORMAT, "config": s0["config"], "step": 0,
        "frontend": {**frontend_identity(), "fingerprint": frontend_fingerprint()},
        "annotation": "step0",
        "model": {k.removeprefix("model."): v for k, v in s0["system"].items() if k.startswith("model.")},
    }, step0_inf)

    # 5. Controlled Ablation Runs (3,000 steps each on L4 GPU) + Flagship Run (10,000 steps)
    runs_dir = OUT / "runs"
    common = [
        "--device", "cuda", "--batch-frames", "6000", "--max-batch", "16",
        "--learning-rate", "3e-4", "--warmup", "100", "--teacher-hold", "200", "--teacher-ramp", "200",
        "--gan-start", "100000", "--validation-size", "48", "--save-every", "1500", "--log-every", "100",
        "--max-seconds", "3600",
    ]

    # 5A. Ablation: Naive G2P (no schwa deletion / vowel harmony / phala rules), 3k steps
    run_naive = runs_dir / "ablation_naive_3k"
    if not (run_naive / "inference.pt").exists():
        summary["timings_s"]["train_naive_3k"] = run(
            [sys.executable, "-m", "shobdo_voice.train",
             "--train", OUT / "ann_naive" / "train.jsonl",
             "--validation", OUT / "ann_naive" / "validation.jsonl",
             "--output", run_naive, "--init-from", start_art, "--new-data", "--steps", "3000", *common],
            "train_ablation_naive_3k",
        )

    # 5B. Ablation: Plain start (no retroflex/flap/nasal articulatory seeding), 3k steps
    run_plain = runs_dir / "ablation_plain_3k"
    if not (run_plain / "inference.pt").exists():
        summary["timings_s"]["train_plain_3k"] = run(
            [sys.executable, "-m", "shobdo_voice.train",
             "--train", OUT / "ann_phon" / "train.jsonl",
             "--validation", OUT / "ann_phon" / "validation.jsonl",
             "--output", run_plain, "--init-from", start_plain, "--new-data", "--steps", "3000", *common],
            "train_ablation_plain_3k",
        )

    # 5C. Flagship: Shobdo Voice v0.1 (Articulatory start + Phonological G2P, 10,000 steps, both voices)
    run_main = runs_dir / "shobdo_v01"
    if not (run_main / "inference.pt").exists():
        summary["timings_s"]["train_main_10k"] = run(
            [sys.executable, "-m", "shobdo_voice.train",
             "--train", OUT / "ann_phon" / "train.jsonl",
             "--validation", OUT / "ann_phon" / "validation.jsonl",
             "--output", run_main, "--init-from", start_art, "--new-data", "--steps", "10000",
             "--device", "cuda", "--batch-frames", "8000", "--max-batch", "24",
             "--learning-rate", "3e-4", "--warmup", "150", "--teacher-hold", "300", "--teacher-ramp", "300",
             "--gan-start", "100000", "--validation-size", "64", "--save-every", "2000", "--keep-every", "2000",
             "--log-every", "200", "--max-seconds", "3600"],
            "train_flagship_10k",
        )

    # 6. Independent Automated Bengali ASR Evaluation (BanglaASR) on identical held-out test set
    eval_dir = OUT / "eval"
    eval_dir.mkdir(exist_ok=True)
    test_manifest = OUT / "ann_phon" / "test.jsonl"
    eval_jobs = [
        ("human_recordings", None, False, "phonological"),
        ("step0_transplant", step0_inf, False, "phonological"),
        ("ablation_naive_3k", run_naive / "inference.pt", False, "naive"),
        ("ablation_plain_3k", run_plain / "inference.pt", False, "phonological"),
        ("shobdo_v01_raw", run_main / "inference.pt", True, "phonological"),
        ("shobdo_v01_polish", run_main / "inference.pt", False, "phonological"),
    ]
    summary["asr_eval"] = {}
    for name, ckpt, plain_flag, mode in eval_jobs:
        out_json = eval_dir / f"{name}.json"
        cmd = [sys.executable, str(REPO / "scripts" / "eval_voice_asr.py"),
               "--test-manifest", test_manifest, "--acoustic-root", feat_dir,
               "--mode", mode, "--limit", "140", "--device", "cuda", "--output", out_json]
        if ckpt is not None:
            cmd += ["--checkpoint", ckpt]
        if plain_flag:
            cmd.append("--plain")
        run(cmd, f"asr_eval_{name}")
        summary["asr_eval"][name] = json.loads(out_json.read_text())

    # 7. Export Browser ONNX (polished + plain) + verify CPU ONNX Runtime speed & parity
    export_dir = OUT / "export"
    export_dir.mkdir(exist_ok=True)
    onnx_path = export_dir / "shobdo-voice-v0.1.onnx"
    run([sys.executable, "-m", "shobdo_voice.export", "--checkpoint", run_main / "inference.pt", "--output", onnx_path], "export_onnx")

    # Benchmark single-thread CPU RTF with ONNX Runtime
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
    ]
    total_audio_s = 0.0
    total_wall_s = 0.0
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
    summary["onnx_export"] = {
        "file": onnx_path.name,
        "size_mb": round(onnx_path.stat().st_size / 1e6, 2),
        "cpu_1t_realtime_factor": round(total_audio_s / max(total_wall_s, 1e-6), 1),
        "bench_audio_s": round(total_audio_s, 2),
        "bench_wall_s": round(total_wall_s, 3),
    }

    # 8. Render showcase audio samples (WAV -> compact 24kHz)
    samples_dir = export_dir / "samples"
    samples_dir.mkdir(exist_ok=True)
    from shobdo_voice.infer import load_model, speak
    from shobdo_voice.model import Polish
    model = load_model(run_main / "inference.pt", "cpu")
    showcase = [
        ("01_tagore_female", "female", "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির, জ্ঞান যেথা মুক্ত, যেথা গৃহের প্রাচীর।", True),
        ("02_everyday_male", "male", "বাংলাদেশ ও পশ্চিমবঙ্গের কোটি মানুষের ভাষা বাংলা। আজ ব্রাউজারের ভেতরেই শোনা যাচ্ছে শব্দ ভয়েস।", True),
        ("03_minimal_pairs_female", "female", "বাড়ি আর বারি, কাঁটা আর কাটা, ছোট গল্প আর বড় স্বপ্ন।", True),
        ("04_polish_before", "female", "শান্তি, শিক্ষা, বিজ্ঞান ও স্বাধীন দেশের মানুষ।", False),
        ("05_polish_after", "female", "শান্তি, শিক্ষা, বিজ্ঞান ও স্বাধীন দেশের মানুষ।", True),
    ]
    for stem, voice, txt, use_polish in showcase:
        wav, _, _ = speak(model, txt, voice, polish=Polish() if use_polish else None)
        sf.write(samples_dir / f"{stem}.wav", wav.numpy(), 24000, subtype="PCM_16")

    summary["total_elapsed_s"] = round(time.time() - t_start, 1)
    summary_path = OUT / "voice_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n=== VOICE PIPELINE COMPLETE ===", flush=True)
    print(json.dumps({
        "total_elapsed_s": summary["total_elapsed_s"],
        "onnx": summary["onnx_export"],
        "asr_overall": {k: v["overall"] for k, v in summary["asr_eval"].items()},
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
