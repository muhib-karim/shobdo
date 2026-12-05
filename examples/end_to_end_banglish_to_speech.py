"""End-to-end local Bangla pipeline: Banglish / Dialect / Noisy text -> Shobdo Sense -> Shobdo Voice WAV."""

from shobdo import SenseONNX, VoiceONNX

sense = SenseONNX("web/models", threads=1)
voice = VoiceONNX("web/models/shobdo-voice-v0.1.onnx", threads=1)

raw_input = "kal amar office e meeting ache, tai sokale dekha korbo"
bangla_text = sense.run(raw_input, mode="<mix>")
print("Input :", raw_input)
print("Sense :", bangla_text)

wav_path = voice.speak_to_wav(bangla_text, "chained_output.wav", voice="male")
print("Audio :", wav_path)
