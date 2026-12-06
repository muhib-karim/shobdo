"""Turnkey Example 3: Offline Desktop Accessibility Bangla Text-to-WAV Reader."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from shobdo import VoiceONNX
from shobdo_norm import normalize_text


def main() -> None:
    p = argparse.ArgumentParser(description="Read Bangla text from stdin or CLI argument into a local 24 kHz WAV.")
    p.add_argument("text", nargs="?", default="", help="Bangla text (or pipe via stdin)")
    p.add_argument("--model", type=Path, default=Path("web/models/shobdo-voice-lite-v0.1.onnx"))
    p.add_argument("--voice", default="female")
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--output", "-o", type=Path, default=Path("a11y_readout.wav"))
    args = p.parse_args()

    src = args.text.strip() or sys.stdin.read().strip()
    if not src:
        raise SystemExit("Provide Bangla text via argument or stdin.")
    clean = normalize_text(src)
    out = VoiceONNX(args.model).speak_to_wav(clean, args.output, voice=args.voice, speed=args.speed)
    print(f"Normalized: {clean}\nWrote: {out}")


if __name__ == "__main__":
    main()
