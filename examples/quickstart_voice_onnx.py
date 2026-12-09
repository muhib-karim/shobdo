"""Synthesize 24 kHz Bengali speech locally on CPU with Shobdo Voice ONNX.
Supports Voice v2.0 Safe-INT8 (shobdo-voice-v2-lite-int8.onnx, shobdo-voice-v2-pro-int8.onnx)
as well as legacy v0.3 Full/Lite models (shobdo-voice-v0.1.onnx, shobdo-voice-lite-v0.1.onnx).
"""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shobdo import VoiceONNX  # noqa: E402

MODEL = Path("web/models/shobdo-voice-v2-lite-int8.onnx")
if not MODEL.is_file():
    MODEL = Path("web/models/shobdo-voice-v0.1.onnx")
voice = VoiceONNX(MODEL, threads=1)

out = voice.speak_to_wav(
    "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির, জ্ঞান যেথা মুক্ত, যেথা গৃহের প্রাচীর।",
    "tagore_female.wav",
    voice="female",
    speed=1.0,
)
print("Synthesized 24 kHz audio ->", out)
