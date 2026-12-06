"""Shobdo Ear local streaming Bangla ASR ONNX Runtime wrapper (zero top-level heavy deps)."""

from __future__ import annotations

import io
import json
from pathlib import Path
import struct
import wave

from shobdo_ear.frontend import SR, ctc_greedy_decode, extract_log_mel, resample_fir


def _decode_audio_input(audio) -> tuple[list[float], int]:
    """Decode WAV bytes or float PCM sequence to (samples, sample_rate)."""
    if isinstance(audio, (bytes, bytearray)):
        if audio[:4] == b"RIFF":
            try:
                with wave.open(io.BytesIO(audio), "rb") as wf:
                    sr = wf.getframerate()
                    ch = wf.getnchannels()
                    sw = wf.getsampwidth()
                    raw = wf.readframes(wf.getnframes())
                    if sw == 2:
                        vals = struct.unpack(f"<{len(raw) // 2}h", raw)
                        mono = vals[::ch] if ch > 1 else vals
                        return [v / 32768.0 for v in mono], sr
            except wave.Error:
                return [], SR
        return [], SR
    return [float(x) for x in audio], SR


class EarONNX:
    """Local CPU ONNX Runtime inference wrapper for ShobdoEar-FC22 streaming ASR."""

    def __init__(self, model_path: str | Path = "web/models/shobdo-ear-fc22-int8.onnx", threads: int = 1):
        self.model_path = Path(model_path)
        meta_path = self.model_path.with_suffix(".json")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        self.pieces: list[str] = self.meta.get("pieces", ["<blank>"])
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads, opts.inter_op_num_threads = threads, 1
        self.session = ort.InferenceSession(str(self.model_path), opts, providers=["CPUExecutionProvider"])

    def reset_caches(self):
        import numpy as np

        shapes = self.meta.get("cache_shapes", {
            "cache_k": [16, 1, 4, 24, 64],
            "cache_v": [16, 1, 4, 24, 64],
            "cache_conv": [16, 1, 256, 8],
        })
        return {k: np.zeros(tuple(v), dtype=np.float32) for k, v in shapes.items()}

    def transcribe(self, audio, sample_rate: int = SR) -> str:
        import numpy as np

        samples, sr = _decode_audio_input(audio)
        if isinstance(audio, (list, tuple)) or hasattr(audio, "__array__"):
            sr = sample_rate
        if not samples:
            return ""
        pcm16 = resample_fir(samples, sr, SR) if sr != SR else samples
        frames, _ = extract_log_mel(pcm16)
        if not frames:
            return ""
        chunk_frames = int(self.meta.get("chunk_mel_frames", 32))
        caches = self.reset_caches()
        ids: list[int] = []
        for st in range(0, len(frames), chunk_frames):
            chunk = frames[st : st + chunk_frames]
            if len(chunk) < chunk_frames:
                chunk = chunk + [[0.0] * len(chunk[0]) for _ in range(chunk_frames - len(chunk))]
            feed = {"mel": np.asarray([chunk], dtype=np.float32), **caches}
            outs = self.session.run(None, feed)
            log_probs = outs[0][0]
            caches = {"cache_k": outs[1], "cache_v": outs[2], "cache_conv": outs[3]}
            ids.extend(int(x) for x in np.argmax(log_probs, axis=-1).tolist())
        return ctc_greedy_decode(ids, self.pieces)


__all__ = ["EarONNX"]
