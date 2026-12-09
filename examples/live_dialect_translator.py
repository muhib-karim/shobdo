"""Turnkey Example 1: Offline Regional Bangla Dialect Translator (Ear -> Sense <dialect> -> Voice)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shobdo import EarONNX, SenseONNX, ShobdoPipeline, VoiceONNX, write_pcm16_wav  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Translate regional Bangla speech/text to Standard Bangla WAV offline.")
    p.add_argument("--text", default="", help="Optional dialect text input (bypasses Ear ASR)")
    p.add_argument("--audio", type=Path, default=None, help="Optional 16 kHz WAV input for Shobdo Ear")
    p.add_argument("--models-dir", type=Path, default=Path("web/models"))
    p.add_argument("--output", "-o", type=Path, default=Path("standard_bangla.wav"))
    args = p.parse_args()

    sense = SenseONNX(args.models_dir)
    voice_path = args.models_dir / "shobdo-voice-v2-lite-int8.onnx"
    if not voice_path.is_file():
        voice_path = args.models_dir / "shobdo-voice-lite-v0.1.onnx"
    voice = VoiceONNX(voice_path)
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
