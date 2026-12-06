"""Turnkey Example 1: Offline Regional Bangla Dialect Translator (Ear -> Sense <dialect> -> Voice)."""

from __future__ import annotations

import argparse
from pathlib import Path

from shobdo import EarONNX, SenseONNX, ShobdoPipeline, VoiceONNX, write_pcm16_wav


def main() -> None:
    p = argparse.ArgumentParser(description="Translate regional Bangla speech/text to Standard Bangla WAV offline.")
    p.add_argument("--text", default="", help="Optional dialect text input (bypasses Ear ASR)")
    p.add_argument("--audio", type=Path, default=None, help="Optional 16 kHz WAV input for Shobdo Ear")
    p.add_argument("--models-dir", type=Path, default=Path("web/models"))
    p.add_argument("--output", "-o", type=Path, default=Path("standard_bangla.wav"))
    args = p.parse_args()

    sense = SenseONNX(args.models_dir)
    voice = VoiceONNX(args.models_dir / "shobdo-voice-lite-v0.1.onnx")
    if args.audio is not None:
        ear = EarONNX(args.models_dir / "shobdo-ear-fc22-int8.onnx")
        pipe = ShobdoPipeline(voice=voice, sense=sense, ear=ear)
        res = pipe.speech_to_speech(args.audio.read_bytes(), sense_mode="<dialect>")
        write_pcm16_wav(args.output, res["audio"], res["sample_rate"])
        print("Ear:", res["ear_text"], "| Standard:", res["sense_text"], "| WAV:", args.output)
    else:
        std = sense.run(args.text or "afne kila asoin?", mode="<dialect>", beam_size=4)
        voice.speak_to_wav(std, args.output)
        print("Standard:", std, "| WAV:", args.output)


if __name__ == "__main__":
    main()
