"""Command-line entrypoints for Shobdo (`shobdo-phonology`, `shobdo-voice`, `shobdo-sense`).
License: Apache-2.0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import Phonology, SenseONNX, VoiceONNX


def main_phonology(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Inspect deterministic Bengali phonological rules.")
    parser.add_argument("text", help="Bangla text to analyze")
    parser.add_argument("--json", action="store_true", help="Output structured JSON trace")
    args = parser.parse_args(argv)
    tr = Phonology.trace(args.text)
    if args.json:
        print(json.dumps(tr, ensure_ascii=False, indent=2))
        return
    print("Symbols:", " ".join(tr["symbols"]))
    for wd in tr["words"]:
        rules = "; ".join(r["detail"] for r in wd["rules"]) if wd["rules"] else "direct"
        marker = "*" if wd["changed"] else " "
        print(f"{marker} {wd['word']:<14} naive={' '.join(wd['naive']):<18} phon={' '.join(wd['phonological']):<18} [{rules}]")


def main_voice(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Synthesize 24 kHz Bangla WAV locally via Shobdo Voice ONNX.")
    parser.add_argument("text", help="Bangla text to speak")
    parser.add_argument("--model", type=Path, default=Path("web/models/shobdo-voice-v0.1.onnx"), help="Path to voice ONNX model")
    parser.add_argument("--voice", choices=("female", "male"), default="female")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", "-o", type=Path, default=Path("shobdo_out.wav"))
    args = parser.parse_args(argv)
    engine = VoiceONNX(args.model, threads=args.threads)
    out = engine.speak_to_wav(args.text, args.output, voice=args.voice, speed=args.speed)
    print(f"Wrote 24 kHz WAV -> {out}")


def main_sense(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Shobdo Sense split INT8 ONNX locally on CPU.")
    parser.add_argument("text", help="Input text (Banglish, code-mix, regional dialect, or noisy Bangla)")
    parser.add_argument("--mode", choices=("<bn>", "<mix>", "<dialect>", "<fix>"), default="<bn>")
    parser.add_argument("--models-dir", type=Path, default=Path("web/models"))
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    engine = SenseONNX(args.models_dir, threads=args.threads)
    print(engine.run(args.text, mode=args.mode, max_new_tokens=args.max_tokens))
