"""Extreme-Compute Shobdo Voice v1.0 Pipeline (Full 4.53M 50k GAN+SWA, Pruned Lite 3.79M 30k GAN,
317-sentence BanglaASR, 100-sentence Whisper-Turbo dual ASR, DTW MCD acoustics, 22-point lesion sweep).
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts._voice_common import (  # noqa: E402
    EXTREME_CONTRAST_PAIRS, REPO, ROOT, bench_onnx_cpu_1t, build_swa_inference,
    prepare_dataset_and_align, render_showcase_wavs, run_asr_eval_jobs, run_cmd,
    run_dual_asr_whisper_turbo, run_interpretability, write_step0_inference,
)

OUT = ROOT / "voice_extreme"


def run_deep_interpretability(ckpt_best: Path, ckpt_step0: Path, test_manifest: Path, out_json: Path, device: str = "cuda") -> dict:
    """Full 22-point layer-by-layer lesion sweep + 46-phoneme PCA + L2 distances + effective ranks + ripple."""
    return run_interpretability(
        ckpt_best, ckpt_step0, test_manifest, out_json, device=device,
        include_layer_sweep=True, contrast_pairs=EXTREME_CONTRAST_PAIRS,
    )


def main():
    t_start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from shobdo_voice.config import Config
    from shobdo_voice.infer import load_model

    summary: dict = {"timings_s": {}, "pipeline": "voice_extreme_v1.0"}
    _, feat_dir = prepare_dataset_and_align(OUT, summary)

    tv_ckpt = ROOT / "tiny-voca" / "tiny-voca.pt"
    start_art, start_plain, start_lite, step0_inf = OUT / "start_articulatory.pt", OUT / "start_plain.pt", OUT / "start_lite.pt", OUT / "step0_inference.pt"
    lite_cfg_path = OUT / "config_lite.json"
    lite_cfg_path.write_text(json.dumps(Config(acoustic_attention=False).to_dict(), indent=2) + "\n")
    for out_p, mode, extra, lbl in (
        (start_art, "articulatory", [], "transplant_articulatory"),
        (start_plain, "plain", [], "transplant_plain"),
        (start_lite, "articulatory", ["--no-acoustic-attention"], "transplant_lite"),
    ):
        run_cmd([sys.executable, "-m", "shobdo_voice.transplant", "--source", tv_ckpt, "--output", out_p, "--mode", mode, *extra], lbl)
    write_step0_inference(start_art, step0_inf)

    runs_dir = OUT / "runs"
    run_naive, run_plain = runs_dir / "ablation_naive_3k", runs_dir / "ablation_plain_3k"
    run_spec, run_gan = runs_dir / "shobdo_v01_spec15k", runs_dir / "shobdo_v10_gan50k"
    run_lite_spec, run_lite_gan = runs_dir / "shobdo_lite_spec10k", runs_dir / "shobdo_lite_gan30k"
    common_ab = ["--device", "cuda", "--batch-frames", "6000", "--max-batch", "16", "--learning-rate", "3e-4", "--warmup", "100",
                 "--teacher-hold", "200", "--teacher-ramp", "200", "--gan-start", "100000", "--validation-size", "48",
                 "--save-every", "1500", "--log-every", "200", "--max-seconds", "3600"]
    common_hi = ["--device", "cuda", "--batch-frames", "8000", "--max-batch", "24", "--validation-size", "64"]

    train_jobs = [
        ("train_naive_3k", run_naive, "inference.pt", "ann_naive", start_art, "3000", ["--new-data", *common_ab]),
        ("train_plain_3k", run_plain, "inference.pt", "ann_phon", start_plain, "3000", ["--new-data", *common_ab]),
        ("train_spec_15k", run_spec, "last.pt", "ann_phon", start_art, "15000",
         ["--new-data", *common_hi, "--learning-rate", "3e-4", "--warmup", "200", "--teacher-hold", "300", "--teacher-ramp", "400",
          "--gan-start", "100000", "--save-every", "3000", "--keep-every", "5000", "--log-every", "250", "--max-seconds", "5400"]),
        ("train_gan_50k", run_gan, "last.pt", "ann_phon", run_spec / "last.pt", "50000",
         [*common_hi, "--learning-rate", "1.5e-4", "--warmup", "300", "--lr-half-life", "60000", "--teacher-hold", "0", "--teacher-ramp", "1",
          "--teacher-final", "0.0", "--gan-start", "15000", "--gan-ratio", "0.5", "--gan-ramp", "3000", "--save-every", "2500", "--keep-every", "5000", "--log-every", "500", "--max-seconds", "10800"]),
        ("train_lite_spec_10k", run_lite_spec, "last.pt", "ann_phon", start_lite, "10000",
         ["--config", lite_cfg_path, "--new-data", *common_hi, "--learning-rate", "3e-4", "--warmup", "150", "--teacher-hold", "250",
          "--teacher-ramp", "300", "--gan-start", "100000", "--save-every", "2500", "--keep-every", "5000", "--log-every", "500", "--max-seconds", "3600"]),
        ("train_lite_gan_30k", run_lite_gan, "last.pt", "ann_phon", run_lite_spec / "last.pt", "30000",
         ["--config", lite_cfg_path, *common_hi, "--learning-rate", "1.5e-4", "--warmup", "200", "--lr-half-life", "50000", "--teacher-hold", "0",
          "--teacher-ramp", "1", "--teacher-final", "0.0", "--gan-start", "10000", "--gan-ratio", "0.5", "--gan-ramp", "2500", "--save-every", "2500", "--keep-every", "5000", "--log-every", "500", "--max-seconds", "7200"]),
    ]
    deadline_file = OUT / "deadline.json"
    stop_file = OUT / "stop.flag"
    resilience_flags = ["--no-preload", "--stop-file", str(stop_file)]
    if deadline_file.is_file():
        resilience_flags.extend(["--deadline-file", str(deadline_file)])

    for key, rdir, marker, ann, init, steps, extra in train_jobs:
        if not (rdir / marker).exists():
            resume_args = ["--resume", str(rdir / "last.pt")] if (rdir / "last.pt").is_file() else ["--init-from", str(init)]
            summary["timings_s"][key] = run_cmd([
                sys.executable, "-m", "shobdo_voice.train", "--train", OUT / ann / "train.jsonl",
                "--validation", OUT / ann / "validation.jsonl", "--output", rdir, *resume_args, "--steps", steps, *resilience_flags, *extra,
            ], key)

    swa_ckpts = [p for p in (run_gan / "step-00040000.pt", run_gan / "step-00045000.pt", run_gan / "last.pt") if p.exists()]
    gan_swa_inf = run_gan / "inference_swa.pt"
    if len(swa_ckpts) == 3:
        build_swa_inference(swa_ckpts, [0.25, 0.35, 0.40], gan_swa_inf)
    else:
        shutil.copy2(run_gan / "inference.pt", gan_swa_inf)

    eval_dir, test_manifest = OUT / "eval", OUT / "ann_phon" / "test.jsonl"
    summary["asr_eval"] = run_asr_eval_jobs(eval_dir, test_manifest, feat_dir, [
        ("human_recordings", None, False, "phonological"), ("step0_transplant", step0_inf, False, "phonological"),
        ("ablation_naive_3k", run_naive / "inference.pt", False, "naive"), ("ablation_plain_3k", run_plain / "inference.pt", False, "phonological"),
        ("shobdo_v01_raw", run_spec / "inference.pt", True, "phonological"), ("shobdo_v01_polish", run_spec / "inference.pt", False, "phonological"),
        ("shobdo_v02_gan_raw", gan_swa_inf, True, "phonological"), ("shobdo_v02_gan_polish", gan_swa_inf, False, "phonological"),
        ("shobdo_lite_gan_polish", run_lite_gan / "inference.pt", False, "phonological"),
    ], limit=400)

    summary["acoustic_metrics"] = {}
    for name, ckpt, plain_flag in (
        ("shobdo_v01_polish", run_spec / "inference.pt", False), ("shobdo_v02_gan_raw", gan_swa_inf, True),
        ("shobdo_v02_gan_polish", gan_swa_inf, False), ("shobdo_lite_gan_polish", run_lite_gan / "inference.pt", False),
    ):
        out_ac = eval_dir / f"acoustics_{name}.json"
        cmd = [sys.executable, str(REPO / "scripts" / "eval_voice_acoustics.py"), "--checkpoint", ckpt,
               "--test-manifest", test_manifest, "--acoustic-root", feat_dir, "--limit", "100", "--device", "cuda", "--output", out_ac]
        if plain_flag:
            cmd.append("--plain")
        run_cmd(cmd, f"acoustics_{name}")
        summary["acoustic_metrics"][name] = json.loads(out_ac.read_text())

    export_dir = OUT / "export"
    export_dir.mkdir(exist_ok=True)
    summary["recommended_voice_checkpoint"] = "v1.0-gan-50k-swa"
    onnx_full, onnx_lite = export_dir / "shobdo-voice-v0.1.onnx", export_dir / "shobdo-voice-lite-v0.1.onnx"
    run_cmd([sys.executable, "-m", "shobdo_voice.export", "--checkpoint", gan_swa_inf, "--output", onnx_full], "export_onnx_full")
    run_cmd([sys.executable, "-m", "shobdo_voice.export", "--checkpoint", run_lite_gan / "inference.pt", "--output", onnx_lite], "export_onnx_lite")
    summary["onnx_export"], summary["onnx_export_lite"] = bench_onnx_cpu_1t(onnx_full), bench_onnx_cpu_1t(onnx_lite)
    print("ONNX Full:", summary["onnx_export"], "| ONNX Lite:", summary["onnx_export_lite"], flush=True)

    interp = run_deep_interpretability(gan_swa_inf, step0_inf, test_manifest, export_dir / "inside_data.json", device="cuda")
    summary["interpretability"] = {k: interp[k] for k in ("acoustic_attention_pct", "lesion_paradox", "layer_lesion_sweep", "articulatory_distances", "polish_ripple")}

    if dual := run_dual_asr_whisper_turbo(test_manifest, feat_dir, [
        ("shobdo_v01_polish", run_spec / "inference.pt"), ("shobdo_v02_gan_polish", gan_swa_inf),
        ("shobdo_lite_gan_polish", run_lite_gan / "inference.pt"),
    ], per_speaker=50):
        summary["dual_asr_whisper_turbo"] = dual
        print("Dual ASR (100 sentences):", json.dumps({k: v["wer_pct"] for k, v in dual.items()}), flush=True)

    m_spec, m_gan, m_lite = load_model(run_spec / "inference.pt", "cpu"), load_model(gan_swa_inf, "cpu"), load_model(run_lite_gan / "inference.pt", "cpu")
    tagore = "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির, জ্ঞান যেথা মুক্ত, যেথা গৃহের প্রাচীর।"
    everyday = "বাংলাদেশ ও পশ্চিমবঙ্গের কোটি মানুষের ভাষা বাংলা। আজ ব্রাউজারের ভেতরেই শোনা যাচ্ছে শব্দ ভয়েস।"
    render_showcase_wavs(export_dir / "samples", [
        ("01_tagore_female", m_spec, "female", tagore, True), ("02_everyday_male", m_spec, "male", everyday, True),
        ("03_minimal_pairs_female", m_gan, "female", "বাড়ি আর বারি, কাঁটা আর কাটা, ছোট গল্প আর বড় স্বপ্ন।", True),
        ("04_polish_before", m_gan, "female", "শান্তি, শিক্ষা, বিজ্ঞান ও স্বাধীন দেশের মানুষ।", False),
        ("05_polish_after", m_gan, "female", "শান্তি, শিক্ষা, বিজ্ঞান ও স্বাধীন দেশের মানুষ।", True),
        ("06_v02_gan_tagore_female", m_gan, "female", tagore, True), ("07_v02_gan_everyday_male", m_gan, "male", everyday, True),
        ("08_lite_tagore_female", m_lite, "female", tagore, True), ("09_lite_everyday_male", m_lite, "male", everyday, True),
        ("10_conjuncts_female", m_gan, "female", "বিজ্ঞান, ক্ষমা, শিক্ষা, পদ্মা, দুঃখ ও ব্রাহ্মণ শব্দগুলোতে বাংলার ফলা ও স্বরসঙ্গতি স্পষ্ট।", True),
    ])

    summary["training_curves"] = {
        cname: [
            {"step": o["step"], "val_pred_mel": round(o["validation_predicted_mel"], 4),
             "val_tf_mel": round(o["validation_teacher_forced_mel"], 4), "val_f0_st": round(o["validation_pitch_error_semitones"], 3)}
            for l in (rdir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip() and "validation_predicted_mel" in (o := json.loads(l))
        ]
        for cname, rdir in (("naive_3k", run_naive), ("plain_3k", run_plain), ("spec_15k", run_spec), ("gan_50k", run_gan), ("lite_gan_30k", run_lite_gan))
        if (rdir / "metrics.jsonl").exists()
    }
    summary["total_elapsed_s"] = round(time.time() - t_start, 1)
    (OUT / "voice_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== SHOBDO VOICE EXTREME v1.0 COMPLETE in {summary['total_elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
