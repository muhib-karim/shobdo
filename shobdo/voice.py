"""Shobdo Voice SDK facade with in-memory WAV encoding."""

from __future__ import annotations

from array import array
import io
import sys
import wave

from shobdo import VoiceONNX, write_pcm16_wav

_PCM_LO = -32767.5 / 32767.0


def encode_pcm16_wav_bytes(pcm, sample_rate: int = 24000) -> bytes:
    """Encode mono float32 [-1, 1] samples into an in-memory 16-bit PCM WAV buffer."""
    samples = list(pcm) if not isinstance(pcm, (list, tuple)) else pcm
    _r, lo = round, _PCM_LO
    try:
        buf = array("h", [_r(float(x) * 32767.0) for x in samples])
    except OverflowError:
        buf = array("h", [32767 if float(x) >= 1.0 else -32768 if float(x) <= lo else _r(float(x) * 32767.0) for x in samples])
    if sys.byteorder != "little":
        buf.byteswap()
    bio = io.BytesIO()
    with wave.open(bio, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(buf.tobytes())
    return bio.getvalue()


__all__ = ["VoiceONNX", "encode_pcm16_wav_bytes", "write_pcm16_wav"]
