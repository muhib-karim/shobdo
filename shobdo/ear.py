"""Shobdo Ear local streaming Bangla ASR ONNX Runtime wrapper (zero top-level heavy deps)."""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
import struct
import wave

from shobdo_ear import EarConfig
from shobdo_ear.frontend import LOG_FLOOR, SR, ctc_greedy_decode, ctc_prefix_beam_decode, extract_log_mel, resample_fir


def _decode_audio_input(audio) -> tuple[list[float], int]:
    """Decode WAV path/bytes or float PCM sequence to (samples, sample_rate)."""
    if isinstance(audio, (str, Path)):
        audio = Path(audio).read_bytes()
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
    """Local CPU ONNX Runtime inference wrapper for ShobdoEar-FC22 streaming ASR (v1.0/v1.1/v1.2)."""

    def __init__(self, model_path: str | Path = "web/models/shobdo-ear-fc22-int8.onnx", threads: int = 1):
        self.model_path = Path(model_path)
        cand_meta = [self.model_path.parent / "shobdo-ear-meta.json", self.model_path.with_suffix(".json")]
        meta_path = next((p for p in cand_meta if p.is_file()), None)
        self.meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path else {}
        self.pieces: list[str] = self.meta.get("pieces", ["<blank>"])
        self.blank_id: int = int(self.meta.get("blank_id", 0))
        self.beam_size_default: int = int(self.meta.get("beam_size_default", 8))
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads, opts.inter_op_num_threads = threads, 1
        self.session = ort.InferenceSession(str(self.model_path), opts, providers=["CPUExecutionProvider"])
        self._input_names = [inp.name for inp in self.session.get_inputs()]
        self._cache_names = [n for n in self._input_names if n != "mel"]
        self._output_names = (
            [out.name for out in self.session.get_outputs()]
            if callable(getattr(self.session, "get_outputs", None))
            else []
        )

    def reset_caches(self):
        import numpy as np

        defaults = EarConfig().cache_shapes()
        shapes = {**defaults, **(self.meta.get("cache_shapes") or {})}
        return {k: np.zeros(tuple(shapes[k]), dtype=np.float32) for k in self._cache_names}

    def transcribe(self, audio, sample_rate: int = SR, beam_size: int | None = None) -> str:
        import numpy as np

        eff_beam = int(self.beam_size_default if beam_size is None else beam_size)
        samples, sr = _decode_audio_input(audio)
        if isinstance(audio, (list, tuple)) or hasattr(audio, "__array__"):
            sr = sample_rate
        if not samples:
            return ""
        pcm16 = resample_fir(samples, sr, SR) if sr != SR else samples
        frames, _ = extract_log_mel(pcm16)
        if not frames:
            return ""
        mel = np.asarray(frames, dtype=np.float32)
        log_floor = math.log(LOG_FLOOR)
        if (m_mean := self.meta.get("mel_mean")) and (m_inv := self.meta.get("mel_inv_std")):
            mean_v = np.asarray(m_mean, dtype=np.float32)
            inv_v = np.asarray(m_inv, dtype=np.float32)
            mel = (mel - mean_v[None, :]) * inv_v[None, :]
            pad_vec = ((log_floor - mean_v) * inv_v).astype(np.float32)
        else:
            pad_vec = np.full((mel.shape[1],), log_floor, dtype=np.float32)
        chunk_frames = int(self.meta.get("chunk_mel_frames", 32))
        caches = self.reset_caches()
        ids: list[int] = []
        lp_rows: list[list[float]] = []
        raw_len = len(mel)
        out_index = {name: idx for idx, name in enumerate(getattr(self, "_output_names", ()))}
        for st in range(0, raw_len, chunk_frames):
            chunk = mel[st : st + chunk_frames]
            if len(chunk) < chunk_frames:
                pad_n = chunk_frames - len(chunk)
                chunk = np.concatenate((chunk, np.broadcast_to(pad_vec[None, :], (pad_n, mel.shape[1]))), axis=0)
            feed = {"mel": chunk[None, :, :], **caches}
            outs = self.session.run(None, feed)
            lp_idx = out_index.get("log_probs", 0)
            log_probs = outs[lp_idx][0]
            caches = {k: outs[out_index.get(f"next_{k}", i + 1)] for i, k in enumerate(self._cache_names)}
            if eff_beam > 1:
                lp_rows.extend(log_probs.tolist())
            else:
                ids.extend(int(x) for x in np.argmax(log_probs, axis=-1).tolist())
        keep = max(raw_len // 8, 1)
        blank_id = int(getattr(self, "blank_id", self.meta.get("blank_id", 0)))
        if eff_beam > 1:
            return ctc_prefix_beam_decode(lp_rows[:keep], self.pieces, beam_size=eff_beam, blank_id=blank_id)
        return ctc_greedy_decode(ids[:keep], self.pieces, blank_id=blank_id)


__all__ = ["EarONNX"]
