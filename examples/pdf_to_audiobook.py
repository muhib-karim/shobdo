"""Turnkey Example 2: Offline Bangla Document/Image-to-Audiobook Narrator (Read -> Sense <fix> -> Voice)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shobdo import ReadONNX, SenseONNX, ShobdoPipeline, VoiceONNX, write_pcm16_wav  # noqa: E402
from shobdo_norm import normalize_text  # noqa: E402
from shobdo_voice.text import split_utterances  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Convert Bangla page image or text file to 24 kHz audiobook WAV offline.")
    p.add_argument("input_path", type=Path, help="Path to Bangla .txt file or scanned image")
    p.add_argument("--models-dir", type=Path, default=Path("web/models"))
    p.add_argument("--output", "-o", type=Path, default=Path("audiobook.wav"))
    args = p.parse_args()

    voice_path = args.models_dir / "shobdo-voice-v2-lite-int8.onnx"
    if not voice_path.is_file():
        voice_path = args.models_dir / "shobdo-voice-lite-v0.1.onnx"
    voice = VoiceONNX(voice_path)
    sense = SenseONNX(args.models_dir)
    if args.input_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
        pipe = ShobdoPipeline(voice=voice, sense=sense, read=ReadONNX(args.models_dir))
        res = pipe.image_to_speech(args.input_path.read_bytes())
        write_pcm16_wav(args.output, res["audio"], res["sample_rate"])
        print(f"Narrated {len(res['lines'])} OCR lines -> {args.output}")
    else:
        raw = args.input_path.read_text(encoding="utf-8")
        clauses = split_utterances(normalize_text(raw))
        full_pcm: list[float] = []
        sr = 24000
        for clause in clauses:
            pcm, sr = voice.speak(clause, normalize=True)
            full_pcm.extend(float(x) for x in pcm)
            full_pcm.extend([0.0] * int(0.18 * sr))
        write_pcm16_wav(args.output, full_pcm, sr)
        print(f"Narrated {len(clauses)} normalized clauses -> {args.output}")


if __name__ == "__main__":
    main()
