"""Command-line entrypoints for Shobdo (`shobdo-phonology`, `shobdo-voice`, `shobdo-sense`)."""

from __future__ import annotations
import argparse, json
from pathlib import Path
from . import Phonology, SenseONNX, VoiceONNX

def _parse(desc: str, text_help: str, *opts: tuple, argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("text", help=text_help)
    for flags, kw in opts:
        p.add_argument(*(flags if isinstance(flags, tuple) else (flags,)), **kw)
    return p.parse_args(argv)

def main_phonology(argv: list[str] | None = None) -> None:
    a = _parse("Inspect deterministic Bengali phonological rules.", "Bangla text to analyze",
               ("--json", {"action": "store_true", "help": "Output structured JSON trace"}), argv=argv)
    tr = Phonology.trace(a.text)
    if a.json:
        print(json.dumps(tr, ensure_ascii=False, indent=2)); return
    print("Symbols:", " ".join(tr["symbols"]))
    for w in tr["words"]:
        rules = "; ".join(r["detail"] for r in w["rules"]) if w["rules"] else "direct"
        print(f"{'*' if w['changed'] else ' '} {w['word']:<14} naive={' '.join(w['naive']):<18} phon={' '.join(w['phonological']):<18} [{rules}]")

def main_voice(argv: list[str] | None = None) -> None:
    a = _parse("Synthesize 24 kHz Bangla WAV locally via Shobdo Voice ONNX.", "Bangla text to speak",
               ("--model", {"type": Path, "default": Path("web/models/shobdo-voice-v0.1.onnx"), "help": "Path to voice ONNX model"}),
               ("--voice", {"default": "female", "help": "Speaker voice name from model sidecar metadata"}), ("--speed", {"type": float, "default": 1.0}),
               ("--threads", {"type": int, "default": 1}), (("--output", "-o"), {"type": Path, "default": Path("shobdo_out.wav")}), argv=argv)
    print(f"Wrote 24 kHz WAV -> {VoiceONNX(a.model, threads=a.threads).speak_to_wav(a.text, a.output, voice=a.voice, speed=a.speed)}")

def main_sense(argv: list[str] | None = None) -> None:
    a = _parse("Run Shobdo Sense split INT8 ONNX locally on CPU.", "Input text (Banglish, code-mix, regional dialect, or noisy Bangla)",
               ("--mode", {"choices": ("<bn>", "<mix>", "<dialect>", "<fix>"), "default": "<bn>"}),
               ("--models-dir", {"type": Path, "default": Path("web/models")}), ("--max-tokens", {"type": int, "default": 128}),
               ("--beam-size", {"type": int, "default": 1}), ("--threads", {"type": int, "default": 1}), argv=argv)
    print(SenseONNX(a.models_dir, threads=a.threads).run(a.text, mode=a.mode, max_new_tokens=a.max_tokens, beam_size=a.beam_size))
