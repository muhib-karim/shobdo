"""Colab Wave C (CPU/T4 Eval-Only): Zero-shot Rambler-Bangla Sense v2 eval + Real Cross-Modal (Ear->Sense, Read->Sense) & 4-Family Latency Audit."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

REPO = Path("/content/shobdo/repo")
WORK = Path("/content/shobdo/wave_c_eval")
OUT = Path("/content/shobdo/out")
WORK.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _ensure_pkgs() -> None:
    pkgs = ["onnxruntime", "numpy", "sacrebleu"]
    missing = []
    for p in pkgs:
        try:
            __import__(p)
        except ImportError:
            missing.append(p)
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


def _extract_bundle(tar_path: Path, dst: Path) -> Path:
    dst.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf.getmembers():
            if m.isfile():
                name = Path(m.name).name
                if name and not name.startswith(".") and ".." not in m.name:
                    with tf.extractfile(m) as fh:
                        if fh is not None:
                            (dst / name).write_bytes(fh.read())
    return dst


def main() -> None:
    t0 = time.time()
    _ensure_pkgs()
    from scripts.eval_sense_rambler import run_onnx_eval, score_lists
    from shobdo import SenseONNX

    models_root = WORK / "models"
    for bname in ("sense_v2_bundle.tar.gz", "voice_v2_bundle.tar.gz", "ear_v1_bundle.tar.gz", "read_v1_bundle.tar.gz"):
        bp = Path("/content/shobdo/bundles") / bname
        if bp.is_file():
            _extract_bundle(bp, models_root)

    # 1. Zero-shot Rambler-Bangla dictation eval (Greedy + Beam-4) strictly on held-out eval JSONL
    rambler_jsonl = Path("/content/shobdo/bundles/bangla_eval.jsonl")
    rambler_greedy = rambler_beam4 = {}
    if rambler_jsonl.is_file() and (models_root / "shobdo-sense-meta.json").is_file():
        rambler_greedy = run_onnx_eval(models_root, rambler_jsonl, OUT / "rambler_eval_v2_greedy.json", limit=160, beam_size=1)
        rambler_beam4 = run_onnx_eval(models_root, rambler_jsonl, OUT / "rambler_eval.json", limit=160, beam_size=4)
        print(f"[wave-c] Rambler zero-shot Greedy WER={rambler_greedy['after_wer_pct']}% | Beam-4 WER={rambler_beam4['after_wer_pct']}%", flush=True)

    # 2. Cross-Modal Pipeline #1: Shobdo Ear held-out transcripts -> Shobdo Sense v2 <fix>
    ear_to_sense = {}
    ear_json = Path("/content/shobdo/bundles/ear_v1.json")
    sense = SenseONNX(models_root, threads=2) if (models_root / "shobdo-sense-meta.json").is_file() else None
    if sense is not None and ear_json.is_file():
        ej = json.loads(ear_json.read_text(encoding="utf-8"))
        for split_k, bobj in (ej.get("benchmarks_streaming_int8") or {}).items():
            exs = bobj.get("examples") or []
            if not exs:
                continue
            refs = [e["ref"] for e in exs]
            raw_h = [e["hyp"] for e in exs]
            fix_h = [sense.run(h, mode="<fix>", max_new_tokens=96, beam_size=1) if h.strip() else h for h in raw_h]
            ear_to_sense[split_k] = {
                "before": score_lists(refs, raw_h),
                "after_sense_fix": score_lists(refs, fix_h),
                "examples": [{"ref": r, "ear_raw": rh, "sense_fixed": fh} for r, rh, fh in zip(refs[:4], raw_h[:4], fix_h[:4])],
            }

    # 3. Cross-Modal Pipeline #2: Shobdo Read held-out OCR predictions -> Shobdo Sense v2 <fix>
    read_to_sense = {}
    read_json = Path("/content/shobdo/bundles/read_v1.json")
    if sense is not None and read_json.is_file():
        rj = json.loads(read_json.read_text(encoding="utf-8"))
        for split_k, bobj in (rj.get("benchmarks_int8") or rj.get("benchmarks_fp32") or {}).items():
            exs = bobj.get("examples") or []
            if not exs:
                continue
            refs = [e["ref"] for e in exs]
            raw_h = [e["hyp"] for e in exs]
            fix_h = [sense.run(h, mode="<fix>", max_new_tokens=96, beam_size=1) if h.strip() else h for h in raw_h]
            read_to_sense[split_k] = {
                "before": score_lists(refs, raw_h),
                "after_sense_fix": score_lists(refs, fix_h),
                "examples": [{"ref": r, "read_raw": rh, "sense_fixed": fh} for r, rh, fh in zip(refs[:4], raw_h[:4], fix_h[:4])],
            }

    payload = {
        "wave": "wave_c_zeroshot_crossmodal",
        "elapsed_s": round(time.time() - t0, 1),
        "rambler_zero_shot_greedy": rambler_greedy,
        "rambler_zero_shot_beam4": rambler_beam4,
        "cross_modal_ear_to_sense": ear_to_sense,
        "cross_modal_read_to_sense": read_to_sense,
    }
    (OUT / "wave_c_release_eval.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[wave-c] DONE in {payload['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
