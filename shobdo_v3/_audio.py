"""Unified pure-stdlib-at-import audio loading, PCM16 helpers, and resampling for Shobdo v3."""

from __future__ import annotations

from array import array
import io
import math
from pathlib import Path
import struct
import sys
from typing import Any
import wave

TARGET_SAMPLE_RATE = 16000
NON_WAV_SUFFIXES = frozenset({".mp3", ".flac", ".ogg", ".opus", ".m4a", ".webm", ".aac", ".wma", ".mp4"})


def pcm16_to_int16_array(raw_pcm: bytes) -> array:
    """Convert little-endian PCM16 bytes into a signed int16 array."""
    usable_len = len(raw_pcm) - (len(raw_pcm) % 2)
    samples = array("h")
    if usable_len > 0:
        samples.frombytes(raw_pcm[:usable_len])
        if sys.byteorder != "little":
            samples.byteswap()
    return samples


def downmix_pcm16_to_mono(raw_pcm: bytes, channels: int) -> bytes:
    """Downmix interleaved little-endian PCM16 audio to mono."""
    if channels <= 1:
        return raw_pcm
    samples = pcm16_to_int16_array(raw_pcm)
    total_frames = len(samples) // channels
    if total_frames <= 0:
        return b""
    mono = [
        max(-32768, min(32767, sum(samples[i * channels : (i + 1) * channels]) // channels))
        for i in range(total_frames)
    ]
    return struct.pack(f"<{len(mono)}h", *mono)


def encode_pcm16_wav_bytes(
    pcm_bytes: bytes,
    sample_rate: int = TARGET_SAMPLE_RATE,
    channels: int = 1,
) -> bytes:
    """Wrap raw little-endian PCM16 bytes in a standard RIFF WAV container."""
    sr = int(sample_rate)
    ch = int(channels)
    if sr <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if ch < 1:
        raise ValueError(f"channels must be >= 1, got {channels}")
    usable_len = len(pcm_bytes) - (len(pcm_bytes) % (2 * ch))
    bio = io.BytesIO()
    with wave.open(bio, "wb") as wf:
        wf.setnchannels(ch)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        if usable_len > 0:
            wf.writeframes(pcm_bytes[:usable_len])
    return bio.getvalue()


def write_pcm16_wav(
    path: str | Path,
    pcm_bytes: bytes,
    *,
    sample_rate: int = TARGET_SAMPLE_RATE,
    channels: int = 1,
) -> Path:
    """Write raw little-endian PCM16 bytes to a WAV file, creating parent directories."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(encode_pcm16_wav_bytes(pcm_bytes, sample_rate=sample_rate, channels=channels))
    return out


def probe_wav_metadata(path: str | Path) -> tuple[float, int]:
    """Return ``(duration_s, sample_rate)`` for a WAV file via stdlib wave, else ``(0.0, 16000)``."""
    p = Path(path)
    if not p.is_file():
        return 0.0, TARGET_SAMPLE_RATE
    try:
        with wave.open(str(p), "rb") as wf:
            sr = int(wf.getframerate() or TARGET_SAMPLE_RATE)
            n_frames = int(wf.getnframes() or 0)
            dur = (float(n_frames) / float(sr)) if sr > 0 and n_frames >= 0 else 0.0
            return dur, sr
    except (wave.Error, OSError, EOFError, ValueError):
        return 0.0, TARGET_SAMPLE_RATE


def resample_float32_mono(samples: Any, orig_sr: int, target_sr: int = TARGET_SAMPLE_RATE) -> Any:
    """Downmix (N, C) if needed and resample float32 audio using SciPy polyphase or NumPy interp."""
    import numpy as np

    src_sr = int(orig_sr)
    dst_sr = int(target_sr)
    if src_sr <= 0:
        raise ValueError(f"orig_sr must be positive, got {orig_sr}")
    if dst_sr <= 0:
        raise ValueError(f"target_sr must be positive, got {target_sr}")

    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1, dtype=np.float32)
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if src_sr == dst_sr or arr.size == 0:
        return arr

    try:
        from scipy.signal import resample_poly

        divisor = math.gcd(src_sr, dst_sr)
        up = dst_sr // divisor
        down = src_sr // divisor
        out = resample_poly(arr, up, down)
        return np.ascontiguousarray(out, dtype=np.float32)
    except Exception:
        n_out = max(1, int(round(float(arr.size) * float(dst_sr) / float(src_sr))))
        x_old = np.linspace(0.0, 1.0, arr.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
        out = np.interp(x_new, x_old, arr)
        return np.ascontiguousarray(out, dtype=np.float32)


def _decode_wav_stdlib_float32(path: Path, np: Any) -> tuple[Any, int]:
    with wave.open(str(path), "rb") as wf:
        ch = int(wf.getnchannels())
        sw = int(wf.getsampwidth())
        sr = int(wf.getframerate())
        comptype = str(wf.getcomptype())
        n_frames = int(wf.getnframes())
        if ch < 1 or sw not in (1, 2, 3, 4) or sr <= 0 or n_frames < 0:
            raise ValueError(
                f"Invalid WAV metadata in {path}: ch={ch}, sw={sw}, sr={sr}, frames={n_frames}"
            )
        if comptype != "NONE":
            raise ValueError(f"Unsupported compressed WAV type {comptype!r} in {path}")
        raw = wf.readframes(n_frames) if n_frames > 0 else b""

    if not raw:
        return np.zeros((0,), dtype=np.float32), sr

    if sw == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 3:
        usable = len(raw) - (len(raw) % 3)
        b = np.frombuffer(raw[:usable], dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        vals = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        vals = np.where(vals >= 0x800000, vals - 0x1000000, vals)
        arr = vals.astype(np.float32) / 8388608.0
    else:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0

    if ch > 1:
        usable = (arr.size // ch) * ch
        arr = arr[:usable].reshape(-1, ch).mean(axis=1, dtype=np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32), sr


def _decode_with_soundfile(path: Path, np: Any) -> tuple[Any, int]:
    import soundfile as sf

    arr, sr = sf.read(str(path), dtype="float32", always_2d=False)
    arr_np = np.asarray(arr, dtype=np.float32)
    if arr_np.ndim > 1:
        arr_np = arr_np.mean(axis=-1, dtype=np.float32)
    return np.ascontiguousarray(arr_np, dtype=np.float32), int(sr)


def _decode_with_av(path: Path, target_sr: int, np: Any) -> tuple[Any, int]:
    import av

    resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=int(target_sr))
    chunks: list[Any] = []
    with av.open(str(path)) as container:
        if not container.streams.audio:
            raise ValueError(f"No audio stream found in {path}")
        stream = container.streams.audio[0]
        for frame in container.decode(stream):
            for out_frame in resampler.resample(frame):
                chunks.append(out_frame.to_ndarray().reshape(-1).astype(np.float32, copy=False))
        for out_frame in resampler.resample(None):
            chunks.append(out_frame.to_ndarray().reshape(-1).astype(np.float32, copy=False))
    if not chunks:
        return np.zeros((0,), dtype=np.float32), int(target_sr)
    return np.ascontiguousarray(np.concatenate(chunks), dtype=np.float32), int(target_sr)


def load_audio_float32(audio_path: str | Path, *, target_sr: int = TARGET_SAMPLE_RATE) -> tuple[Any, int]:
    """Load WAV or non-WAV audio into a contiguous mono float32 ndarray at ``target_sr``."""
    p = Path(audio_path)
    if not p.is_file():
        raise FileNotFoundError(f"Audio file not found: {p}")
    dst_sr = int(target_sr)
    if dst_sr <= 0:
        raise ValueError(f"target_sr must be positive, got {target_sr}")

    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "numpy is required to decode audio into float32 arrays; install numpy"
        ) from exc

    errors: list[str] = []
    if p.suffix.lower() == ".wav":
        try:
            arr, src_sr = _decode_wav_stdlib_float32(p, np)
            return resample_float32_mono(arr, src_sr, dst_sr), dst_sr
        except Exception as exc:
            errors.append(f"wave: {exc}")

    try:
        arr, src_sr = _decode_with_soundfile(p, np)
        return resample_float32_mono(arr, src_sr, dst_sr), dst_sr
    except Exception as exc:
        errors.append(f"soundfile: {exc}")

    try:
        arr, src_sr = _decode_with_av(p, dst_sr, np)
        return resample_float32_mono(arr, src_sr, dst_sr), dst_sr
    except Exception as exc:
        errors.append(f"av: {exc}")

    detail = "; ".join(errors)
    raise RuntimeError(
        f"Failed to decode audio file {p} ({detail}). "
        "For .mp3/.flac/.ogg/.m4a/.webm or compressed WAV files, install 'soundfile' or 'av'."
    )


def load_audio_for_faster_whisper(
    audio_path: str | Path,
    *,
    target_sr: int = TARGET_SAMPLE_RATE,
) -> Any:
    """Return 16 kHz mono float32 ndarray when decoding succeeds, else fall back to path string."""
    p = Path(audio_path)
    try:
        arr, _ = load_audio_float32(p, target_sr=target_sr)
        return arr
    except Exception:
        return str(p)


def load_audio_pcm16_mono(
    audio_path: str | Path,
    *,
    target_sr: int = TARGET_SAMPLE_RATE,
) -> tuple[bytes, int, float]:
    """Load audio as ``(mono_pcm16_bytes, sample_rate, duration_s)``.

    Uses pure stdlib for uncompressed PCM16 WAV files and falls back to
    ``load_audio_float32`` (soundfile/av) for non-WAV or compressed inputs.
    """
    p = Path(audio_path)
    if not p.is_file():
        raise FileNotFoundError(f"Audio file not found: {p}")

    wave_exc: Exception | None = None
    if p.suffix.lower() == ".wav":
        try:
            with wave.open(str(p), "rb") as wf:
                channels = int(wf.getnchannels())
                sampwidth = int(wf.getsampwidth())
                sample_rate = int(wf.getframerate())
                n_frames = int(wf.getnframes())
                comptype = str(wf.getcomptype())
                if channels < 1 or sampwidth not in (1, 2, 3, 4) or sample_rate <= 0 or n_frames < 0:
                    raise ValueError(
                        f"Invalid WAV metadata in {p}: "
                        f"channels={channels}, sampwidth={sampwidth}, sample_rate={sample_rate}, n_frames={n_frames}"
                    )
                if comptype != "NONE":
                    raise ValueError(f"Unsupported compressed WAV type {comptype!r} in {p}")
                duration_s = round(float(n_frames) / float(sample_rate), 4)
                if sampwidth == 2:
                    raw_frames = wf.readframes(n_frames) if n_frames > 0 else b""
                    mono_pcm = downmix_pcm16_to_mono(raw_frames, channels) if raw_frames else b""
                    return mono_pcm, sample_rate, duration_s
        except (wave.Error, EOFError, OSError, ValueError) as exc:
            wave_exc = exc

    try:
        import numpy as np

        arr, sr = load_audio_float32(p, target_sr=target_sr)
        if arr.size == 0:
            return b"", sr, 0.0
        pcm = np.rint(np.clip(arr * 32767.0, -32768.0, 32767.0)).astype("<i2").tobytes()
        dur_s = round(float(arr.size) / float(sr), 4)
        return pcm, sr, dur_s
    except Exception as exc:
        if wave_exc is not None:
            raise ValueError(f"Invalid WAV audio file {p}: {wave_exc}") from wave_exc
        raise RuntimeError(
            f"Unable to decode non-WAV audio file {p}: {exc}. "
            "Install 'numpy' plus 'soundfile' or 'av' for .mp3/.flac/.ogg/.m4a/.webm support."
        ) from exc


__all__ = [
    "NON_WAV_SUFFIXES",
    "TARGET_SAMPLE_RATE",
    "downmix_pcm16_to_mono",
    "encode_pcm16_wav_bytes",
    "load_audio_float32",
    "load_audio_for_faster_whisper",
    "load_audio_pcm16_mono",
    "pcm16_to_int16_array",
    "probe_wav_metadata",
    "resample_float32_mono",
    "write_pcm16_wav",
]
