"""End-to-end local Bangla pipeline: Banglish / Dialect / Noisy text -> Shobdo Sense -> Shobdo Voice WAV."""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shobdo import SenseONNX, VoiceONNX  # noqa: E402

models_dir = Path("web/models")
voice_path = models_dir / "shobdo-voice-v2-lite-int8.onnx"
if not voice_path.is_file():
    voice_path = models_dir / "shobdo-voice-v0.1.onnx"

sense = SenseONNX(models_dir, threads=1)
voice = VoiceONNX(voice_path, threads=1)

raw_input = "kal amar office e meeting ache, tai sokale dekha korbo"
bangla_text = sense.run(raw_input, mode="<mix>")
print("Input :", raw_input)
print("Sense :", bangla_text)

wav_path = voice.speak_to_wav(bangla_text, "chained_output.wav", voice="male")
print("Audio :", wav_path)
