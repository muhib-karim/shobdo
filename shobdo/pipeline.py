"""Cross-modality offline ShobdoPipeline chaining Ear -> Sense -> Voice and Read -> Sense -> Voice."""

from __future__ import annotations

from typing import Any

from shobdo_ear import route_to_sense_mode
from shobdo_read.postprocess import should_route_to_sense_fix


class ShobdoPipeline:
    """Composable offline 4-modality pipeline (zero top-level heavy deps)."""

    def __init__(self, voice: Any = None, sense: Any = None, ear: Any = None, read: Any = None):
        self.voice = voice
        self.sense = sense
        self.ear = ear
        self.read = read

    def _default_sample_rate(self) -> int:
        meta = getattr(self.voice, "meta", None)
        if isinstance(meta, dict) and "sample_rate" in meta:
            return int(meta["sample_rate"])
        return 24000

    def speech_to_speech(
        self,
        pcm,
        sample_rate: int = 16000,
        sense_mode: str | None = "<mix>",
        voice: str = "female",
        speed: float = 1.0,
    ) -> dict[str, Any]:
        if self.ear is None or self.voice is None:
            raise ValueError("speech_to_speech requires ear and voice engines")
        ear_text = self.ear.transcribe(pcm, sample_rate=sample_rate)
        if not str(ear_text or "").strip():
            return {
                "ear_text": "",
                "sense_text": "",
                "audio": [],
                "sample_rate": self._default_sample_rate(),
            }
        if self.sense is not None and sense_mode:
            eff_mode = (
                route_to_sense_mode(ear_text)
                if sense_mode == "auto" and not hasattr(self.sense, "dialect_hint")
                else sense_mode
            )
            sense_text = self.sense.run(ear_text, mode=eff_mode)
        else:
            sense_text = ear_text
        if not str(sense_text or "").strip():
            return {
                "ear_text": ear_text,
                "sense_text": "",
                "audio": [],
                "sample_rate": self._default_sample_rate(),
            }
        audio, sr = self.voice.speak(sense_text, voice=voice, speed=speed)
        return {
            "ear_text": ear_text,
            "sense_text": sense_text,
            "audio": audio,
            "sample_rate": sr,
        }

    def image_to_speech(
        self,
        image_bytes,
        sense_mode: str | None = "<fix>",
        conf_threshold: float = 0.92,
        voice: str = "female",
        speed: float = 1.0,
        force_sense: bool = False,
    ) -> dict[str, Any]:
        if self.read is None or self.voice is None:
            raise ValueError("image_to_speech requires read and voice engines")
        lines = self.read.read_image(image_bytes)
        joined = " ".join(item["text"] for item in lines if item.get("text"))
        needs_fix = any(
            should_route_to_sense_fix(str(item.get("text", "")), float(item.get("conf", 1.0)), threshold=conf_threshold)
            for item in lines
            if item.get("text")
        )
        use_sense = self.sense is not None and bool(sense_mode) and bool(joined) and (needs_fix or force_sense)
        final_text = self.sense.run(joined, mode=sense_mode) if use_sense else joined
        if not str(final_text or "").strip():
            return {
                "lines": lines,
                "raw_text": joined,
                "text": "",
                "audio": [],
                "sample_rate": self._default_sample_rate(),
            }
        audio, sr = self.voice.speak(final_text, voice=voice, speed=speed)
        return {
            "lines": lines,
            "raw_text": joined,
            "text": final_text,
            "audio": audio,
            "sample_rate": sr,
        }

    def text_to_speech(
        self,
        text: str,
        sense_mode: str | None = None,
        voice: str = "female",
        speed: float = 1.0,
    ) -> dict[str, Any]:
        if self.voice is None:
            raise ValueError("text_to_speech requires a voice engine")
        out_text = self.sense.run(text, mode=sense_mode) if (self.sense is not None and sense_mode) else text
        audio, sr = self.voice.speak(out_text, voice=voice, speed=speed)
        return {"text": out_text, "audio": audio, "sample_rate": sr}


__all__ = ["ShobdoPipeline"]
