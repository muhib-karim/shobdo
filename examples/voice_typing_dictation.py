"""Turnkey Example 4: Offline Bangla Voice Typing & Dictation Repair (Ear -> Sense <fix>)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shobdo import EarONNX, SenseONNX  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Transcribe Bangla WAV offline and apply Sense <fix> dictation repair.")
    p.add_argument("wav_path", type=Path, help="Input 16 kHz mono WAV file")
    p.add_argument("--models-dir", type=Path, default=Path("web/models"))
    p.add_argument("--no-fix", action="store_true", help="Skip Sense <fix> post-repair")
    args = p.parse_args()

    ear = EarONNX(args.models_dir / "shobdo-ear-fc22-int8.onnx")
    raw_text = ear.transcribe(args.wav_path.read_bytes())
    if args.no_fix or not raw_text:
        print(raw_text)
        return
    fixed = SenseONNX(args.models_dir).run(raw_text, mode="<fix>", beam_size=4)
    print(f"Raw:   {raw_text}\nFixed: {fixed}")


if __name__ == "__main__":
    main()
