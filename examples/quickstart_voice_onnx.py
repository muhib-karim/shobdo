"""Synthesize 24 kHz Bengali speech locally on CPU with Shobdo Voice ONNX.
Supports both Full Flagship (shobdo-voice-v0.1.onnx) and Pruned Lite (shobdo-voice-lite-v0.1.onnx).
"""

from pathlib import Path
from shobdo import VoiceONNX

MODEL = Path("web/models/shobdo-voice-v0.1.onnx")
voice = VoiceONNX(MODEL, threads=1)

out = voice.speak_to_wav(
    "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির, জ্ঞান যেথা মুক্ত, যেথা গৃহের প্রাচীর।",
    "tagore_female.wav",
    voice="female",
    speed=1.0,
)
print("Synthesized 24 kHz audio ->", out)
