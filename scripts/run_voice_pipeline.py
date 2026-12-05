"""End-to-end Colab L4 pipeline for Shobdo Voice v0.1 (IndicTTS import -> CTC align -> ablations + 10k flagship -> ASR -> ONNX -> samples)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts._voice_common import (  # noqa: E402
    DEFAULT_BENCH_TEXTS, REPO, ROOT, bench_onnx_cpu_1t, prepare_dataset_and_align,
    render_showcase_wavs, run_asr_eval_jobs, run_cmd, write_step0_inference,
)

OUT = ROOT / "voice_run"


def main():
    t_start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    summary: dict = {"timings_s": {}}
    _, feat_dir = prepare_dataset_and_align(OUT, summary)

    tv_ckpt, start_art, start_plain, step0_inf = ROOT / "tiny-voca" / "tiny-voca.pt", OUT / "start_articulatory.pt", OUT / "start_plain.pt", OUT / "step0_inference.pt"
    run_cmd([sys.executable, "-m", "shobdo_voice.transplant", "--source", tv_ckpt, "--output", start_art, "--mode", "articulatory"], "transplant_articulatory")
    run_cmd([sys.executable, "-m", "shobdo_voice.transplant", "--source", tv_ckpt, "--output", start_plain, "--mode", "plain"], "transplant_plain")
    write_step0_inference(start_art, step0_inf)

    runs_dir = OUT / "runs"
    common = ["--device", "cuda", "--batch-frames", "6000", "--max-batch", "16", "--learning-rate", "3e-4",
              "--warmup", "100", "--teacher-hold", "200", "--teacher-ramp", "200", "--gan-start", "100000",
              "--validation-size", "48", "--save-every", "1500", "--log-every", "100", "--max-seconds", "3600"]
    run_naive, run_plain, run_main = runs_dir / "ablation_naive_3k", runs_dir / "ablation_plain_3k", runs_dir / "shobdo_v01"
    for key, rdir, ann, init, steps, extra in (
        ("train_naive_3k", run_naive, "ann_naive", start_art, "3000", common),
        ("train_plain_3k", run_plain, "ann_phon", start_plain, "3000", common),
        ("train_main_10k", run_main, "ann_phon", start_art, "10000",
         ["--device", "cuda", "--batch-frames", "8000", "--max-batch", "24", "--learning-rate", "3e-4", "--warmup", "150",
          "--teacher-hold", "300", "--teacher-ramp", "300", "--gan-start", "100000", "--validation-size", "64",
          "--save-every", "2000", "--keep-every", "2000", "--log-every", "200", "--max-seconds", "3600"]),
    ):
        if not (rdir / "inference.pt").exists():
            summary["timings_s"][key] = run_cmd(
                [sys.executable, "-m", "shobdo_voice.train", "--train", OUT / ann / "train.jsonl",
                 "--validation", OUT / ann / "validation.jsonl", "--output", rdir, "--init-from", init,
                 "--new-data", "--steps", steps, *extra], key)

    summary["asr_eval"] = run_asr_eval_jobs(OUT / "eval", OUT / "ann_phon" / "test.jsonl", feat_dir, [
        ("human_recordings", None, False, "phonological"),
        ("step0_transplant", step0_inf, False, "phonological"),
        ("ablation_naive_3k", run_naive / "inference.pt", False, "naive"),
        ("ablation_plain_3k", run_plain / "inference.pt", False, "phonological"),
        ("shobdo_v01_raw", run_main / "inference.pt", True, "phonological"),
        ("shobdo_v01_polish", run_main / "inference.pt", False, "phonological"),
    ], limit=140)

    export_dir = OUT / "export"
    export_dir.mkdir(exist_ok=True)
    onnx_path = export_dir / "shobdo-voice-v0.1.onnx"
    run_cmd([sys.executable, "-m", "shobdo_voice.export", "--checkpoint", run_main / "inference.pt", "--output", onnx_path], "export_onnx")
    summary["onnx_export"] = bench_onnx_cpu_1t(onnx_path, bench_texts=DEFAULT_BENCH_TEXTS[:3], warmup=False)

    from shobdo_voice.infer import load_model
    model = load_model(run_main / "inference.pt", "cpu")
    render_showcase_wavs(export_dir / "samples", [
        ("01_tagore_female", model, "female", "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির, জ্ঞান যেথা মুক্ত, যেথা গৃহের প্রাচীর।", True),
        ("02_everyday_male", model, "male", "বাংলাদেশ ও পশ্চিমবঙ্গের কোটি মানুষের ভাষা বাংলা। আজ ব্রাউজারের ভেতরেই শোনা যাচ্ছে শব্দ ভয়েস।", True),
        ("03_minimal_pairs_female", model, "female", "বাড়ি আর বারি, কাঁটা আর কাটা, ছোট গল্প আর বড় স্বপ্ন।", True),
        ("04_polish_before", model, "female", "শান্তি, শিক্ষা, বিজ্ঞান ও স্বাধীন দেশের মানুষ।", False),
        ("05_polish_after", model, "female", "শান্তি, শিক্ষা, বিজ্ঞান ও স্বাধীন দেশের মানুষ।", True),
    ])

    summary["total_elapsed_s"] = round(time.time() - t_start, 1)
    (OUT / "voice_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n=== VOICE PIPELINE COMPLETE ===", flush=True)
    print(json.dumps({"total_elapsed_s": summary["total_elapsed_s"], "onnx": summary["onnx_export"],
                      "asr_overall": {k: v["overall"] for k, v in summary["asr_eval"].items()}}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
