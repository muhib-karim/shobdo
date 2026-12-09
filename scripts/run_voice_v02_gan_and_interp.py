"""Shobdo Voice v0.2: Adversarial GAN stage (10k -> 20k) + Dual ASR + Mechanistic Interpretability Suite."""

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
    BASE_CONTRAST_PAIRS, REPO, ROOT, compute_2d_pca, compute_effective_rank, harmonic_ripple_db,
    render_showcase_wavs, run_asr_eval_jobs, run_cmd, run_dual_asr_whisper_turbo, run_interpretability,
)

__all__ = ["compute_2d_pca", "compute_effective_rank", "harmonic_ripple_db", "run_interpretability_suite", "main"]

OUT = ROOT / "voice_run"


def run_interpretability_suite(ckpt_v02: Path, ckpt_step0: Path, test_manifest: Path, out_json: Path, device: str = "cuda"):
    """Real measurements on trained v0.2 weights: PCA, effective rank, acoustic attention paradox, ripple."""
    return run_interpretability(
        ckpt_v02, ckpt_step0, test_manifest, out_json, device=device,
        include_layer_sweep=False, contrast_pairs=BASE_CONTRAST_PAIRS,
    )


def main():
    t0 = time.time()
    v01_dir, v02_dir, feat_dir, test_manifest = OUT / "runs" / "shobdo_v01", OUT / "runs" / "shobdo_v02_gan", OUT / "features", OUT / "ann_phon" / "test.jsonl"

    deadline_file = OUT / "deadline.json"
    stop_file = OUT / "stop.flag"
    resilience_flags = ["--no-preload", "--stop-file", str(stop_file)]
    if deadline_file.is_file():
        resilience_flags.extend(["--deadline-file", str(deadline_file)])

    if not (v02_dir / "inference.pt").exists():
        resume_args = ["--resume", str(v02_dir / "last.pt")] if (v02_dir / "last.pt").is_file() else ["--init-from", str(v01_dir / "last.pt")]
        run_cmd([
            sys.executable, "-m", "shobdo_voice.train", "--train", OUT / "ann_phon" / "train.jsonl",
            "--validation", OUT / "ann_phon" / "validation.jsonl", "--output", v02_dir, *resume_args,
            "--steps", "20000", "--device", "cuda", "--batch-frames", "8000", "--max-batch", "24", *resilience_flags,
            "--learning-rate", "1.5e-4", "--warmup", "200", "--teacher-hold", "0", "--teacher-ramp", "1", "--teacher-final", "0.0",
            "--gan-start", "10000", "--gan-ratio", "0.5", "--gan-ramp", "2000",
            "--validation-size", "64", "--save-every", "2500", "--keep-every", "5000", "--log-every", "250", "--max-seconds", "3600",
        ], "train_v02_adversarial_gan_20k", verbose=False)

    asr_v02 = run_asr_eval_jobs(OUT / "eval", test_manifest, feat_dir, [
        ("shobdo_v02_gan_raw", v02_dir / "inference.pt", True, "phonological"),
        ("shobdo_v02_gan_polish", v02_dir / "inference.pt", False, "phonological"),
    ], limit=140)

    export_dir = OUT / "export"
    export_dir.mkdir(exist_ok=True)
    onnx_v02 = export_dir / "shobdo-voice-v0.2-gan.onnx"
    run_cmd([sys.executable, "-m", "shobdo_voice.export", "--checkpoint", v02_dir / "inference.pt", "--output", onnx_v02], "export_onnx_v02", verbose=False)

    summary_path = OUT / "voice_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["asr_eval"].update(asr_v02)
    v01_per = summary["asr_eval"]["shobdo_v01_polish"]["overall"]["per_pct"]
    v02_per = summary["asr_eval"]["shobdo_v02_gan_polish"]["overall"]["per_pct"]
    use_v02 = v02_per <= v01_per + 0.8
    best_ckpt, best_tag = (v02_dir / "inference.pt", "v0.2-gan") if use_v02 else (v01_dir / "inference.pt", "v0.1-spectral")
    summary["recommended_voice_checkpoint"] = best_tag
    print(f"Voice comparison: v0.1 PER={v01_per}% vs v0.2-GAN PER={v02_per}% -> primary={best_tag}", flush=True)

    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from shobdo_voice.infer import load_model
    m_v02 = load_model(v02_dir / "inference.pt", "cpu")
    render_showcase_wavs(export_dir / "samples", [
        ("06_v02_gan_tagore_female", m_v02, "female", "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির, জ্ঞান যেথা মুক্ত, যেথা গৃহের প্রাচীর।", True),
        ("07_v02_gan_everyday_male", m_v02, "male", "বাংলাদেশ ও পশ্চিমবঙ্গের কোটি মানুষের ভাষা বাংলা। আজ ব্রাউজারের ভেতরেই শোনা যাচ্ছে শব্দ ভয়েস।", True),
    ])
    if use_v02:
        shutil.copy2(onnx_v02, export_dir / "shobdo-voice-v0.1.onnx")
        shutil.copy2(onnx_v02.with_suffix(".json"), export_dir / "shobdo-voice-v0.1.json")

    interp = run_interpretability_suite(best_ckpt, OUT / "step0_inference.pt", test_manifest, export_dir / "inside_data.json", device="cuda")
    summary["interpretability"] = {k: interp[k] for k in ("acoustic_attention_pct", "lesion_paradox", "articulatory_distances", "polish_ripple")}

    if dual := run_dual_asr_whisper_turbo(test_manifest, feat_dir, [("shobdo_v01_polish", v01_dir / "inference.pt"), ("shobdo_v02_gan_polish", v02_dir / "inference.pt")], per_speaker=20):
        summary["dual_asr_whisper_turbo"] = dual
        print("Dual ASR (whisper-large-v3-turbo):", json.dumps(dual, ensure_ascii=False), flush=True)

    summary["v02_gan_elapsed_s"] = round(time.time() - t0, 1)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== SHOBDO VOICE v0.2 GAN + INTERPRETABILITY COMPLETE in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
