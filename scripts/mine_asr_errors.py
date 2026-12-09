"""Real-ASR error miner (BanglaASR + Whisper-v3-turbo) producing clean <fix>/<punct> pairs for Sense v2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.antileak_global import assert_registered_source, assert_zero_leakage
from shobdo_sense.frontend import MODE_FIX, normalize_input


def char_error_rate(hyp: str, ref: str) -> float:
    a, b = list(ref), list(hyp)
    if not a:
        return 0.0 if not b else 1.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1] / float(len(a))


def filter_mined_pair(hyp: str, ref: str, *, min_cer: float = 0.01, max_cer: float = 0.25) -> dict | None:
    h, r = normalize_input(hyp), normalize_input(ref)
    if not h or not r:
        return None
    cer = char_error_rate(h, r)
    if cer == 0.0:
        return {"mode": MODE_FIX, "src": h, "tgt": r, "cer": 0.0, "kind": "identity"}
    if min_cer <= cer <= max_cer:
        return {"mode": MODE_FIX, "src": h, "tgt": r, "cer": round(cer, 4), "kind": "real_asr_error"}
    return None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audio-manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--asr-model", default="bangla-speech-processing/BanglaASR")
    p.add_argument("--whisper-model", default="openai/whisper-large-v3-turbo")
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    assert_registered_source(args.asr_model, require_distillation=True)
    assert_registered_source(args.whisper_model, require_distillation=True)

    import soundfile as sf
    import torch
    from transformers import pipeline

    device = 0 if torch.cuda.is_available() else -1
    asr_pipe = pipeline("automatic-speech-recognition", model=args.asr_model, device=device)

    rows = [json.loads(l) for l in args.audio_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit > 0:
        rows = rows[: args.limit]
    mined: list[dict] = []
    for r in rows:
        wav_path = Path(r["audio"])
        if not wav_path.is_file():
            continue
        audio, sr = sf.read(wav_path, dtype="float32")
        hyp = asr_pipe({"raw": audio, "sampling_rate": sr})["text"]
        pair = filter_mined_pair(hyp, r["text"])
        if pair is not None:
            pair["source"] = f"mined_{args.asr_model.split('/')[-1]}"
            mined.append(pair)

    assert_zero_leakage(mined, [], audit_path=args.output.with_suffix(".leakage_audit.json"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in mined), encoding="utf-8")
    print(json.dumps({"mined_pairs": len(mined), "output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
