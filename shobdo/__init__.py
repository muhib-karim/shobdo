"""Shobdo unified Python SDK: zero-dependency Bengali phonology plus local ONNX
inference engines for Shobdo Voice (24 kHz TTS) and Shobdo Sense (split INT8).
License: Apache-2.0
"""

from __future__ import annotations

import json
from pathlib import Path
import struct
import wave

from shobdo._version import __model_schema_version__, __version__
from shobdo_voice.text import Phonemized, phonemize, trace_text


class Phonology:
    """Deterministic Bengali phonology front-end (schwa deletion, vowel harmony,
    conjunct phala assimilation, and Hayes-Lahiri prosodic weight).
    Matches web/src/phonology.js 100% bit-for-bit.
    """

    @staticmethod
    def phonemize(text: str, mode: str = "phonological") -> Phonemized:
        return phonemize(text, mode=mode)

    @staticmethod
    def trace(text: str) -> dict:
        return trace_text(text)


def write_pcm16_wav(path: str | Path, pcm, sample_rate: int = 24000) -> Path:
    """Write a mono float32 [-1, 1] waveform to 16-bit PCM WAV using Python stdlib."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    samples = [max(-32768, min(32767, int(round(float(x) * 32767.0)))) for x in pcm]
    with wave.open(str(out), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return out


class VoiceONNX:
    """Local CPU ONNX Runtime inference wrapper for Shobdo Voice (Full or Pruned Lite)."""

    def __init__(self, model_path: str | Path = "web/models/shobdo-voice-v0.1.onnx", threads: int = 1):
        import onnxruntime as ort

        self.model_path = Path(model_path)
        meta_path = self.model_path.with_suffix(".json")
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing voice metadata sidecar: {meta_path}")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(self.model_path), opts, providers=["CPUExecutionProvider"])

    def speak(
        self,
        text: str,
        voice: str = "female",
        speed: float = 1.0,
        pitch_shift: float = 0.0,
        pitch_range: float = 1.0,
    ):
        """Synthesize Bengali text to (pcm_float32_ndarray, sample_rate)."""
        import numpy as np

        voices = self.meta["voices"]
        if voice not in voices:
            raise ValueError(f"Unknown voice {voice!r}; expected one of {voices}")
        ph = phonemize(text, mode="phonological")
        audio, _ = self.session.run(
            None,
            {
                "tokens": np.array([ph.ids], dtype=np.int64),
                "weight": np.array([ph.weight], dtype=np.int64),
                "voice": np.array([voices.index(voice)], dtype=np.int64),
                "speed": np.array([float(speed)], dtype=np.float32),
                "pitch_shift": np.array([float(pitch_shift)], dtype=np.float32),
                "pitch_range": np.array([float(pitch_range)], dtype=np.float32),
            },
        )
        return audio[0].astype(np.float32), int(self.meta["sample_rate"])

    def speak_to_wav(self, text: str, output_path: str | Path, **kwargs) -> Path:
        pcm, sr = self.speak(text, **kwargs)
        return write_pcm16_wav(output_path, pcm, sr)


class SenseONNX:
    """Local CPU ONNX Runtime inference wrapper for Shobdo Sense split INT8 models."""

    def __init__(self, models_dir: str | Path = "web/models", threads: int = 1):
        import onnxruntime as ort

        self.models_dir = Path(models_dir)
        self.meta = json.loads((self.models_dir / "shobdo-sense-meta.json").read_text(encoding="utf-8"))
        self.tok = json.loads((self.models_dir / "shobdo-sense-tokenizer.json").read_text(encoding="utf-8"))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.enc = ort.InferenceSession(
            str(self.models_dir / self.meta["encoder_file"]), opts, providers=["CPUExecutionProvider"]
        )
        self.dec = ort.InferenceSession(
            str(self.models_dir / self.meta["decoder_file"]), opts, providers=["CPUExecutionProvider"]
        )

    @staticmethod
    def _decode_sp(ids: list[int], pieces: list[str]) -> str:
        text = "".join(pieces[i] for i in ids if 0 <= i < len(pieces) and i > 3)
        return text.replace("\u2581", " ").strip()

    def run(self, text: str, mode: str = "<bn>", max_new_tokens: int = 128) -> str:
        """Run <bn>, <mix>, <dialect>, or <fix> inference locally via split INT8 ONNX."""
        import numpy as np
        from shobdo_sense.frontend import encode_source

        cfg = self.meta["config"]
        ids, feats = encode_source(text, mode, cfg["max_src_len"])
        src_ids = np.array([ids], dtype=np.int64)
        src_feats = np.array([feats], dtype=np.float32)
        src_mask = np.ones((1, len(ids)), dtype=np.float32)

        cross = self.enc.run(None, {"src_ids": src_ids, "src_feats": src_feats, "src_mask": src_mask})
        n_layers = int(cfg["dec_layers"])
        past = [
            np.zeros((1, int(cfg["dec_n_heads"]), 0, int(cfg["dec_d_kv"])), dtype=np.float32)
            for _ in range(2 * n_layers)
        ]

        cur_tok = int(cfg["bos_id"])
        eos_id = int(cfg["eos_id"])
        generated: list[int] = []
        limit = min(max_new_tokens, int(cfg["max_tgt_len"]) - 1)
        for step in range(limit):
            feed = {
                "token_id": np.array([[cur_tok]], dtype=np.int64),
                "step_pos": np.array([step], dtype=np.int64),
                "src_mask": src_mask,
            }
            for i in range(n_layers):
                feed[f"cross_k_{i}"] = cross[2 * i]
                feed[f"cross_v_{i}"] = cross[2 * i + 1]
                feed[f"past_k_{i}"] = past[2 * i]
                feed[f"past_v_{i}"] = past[2 * i + 1]
            outs = self.dec.run(None, feed)
            nxt = int(np.argmax(outs[0][0]))
            if nxt == eos_id:
                break
            generated.append(nxt)
            cur_tok = nxt
            past = outs[1:]
        return self._decode_sp(generated, self.tok["pieces"])


__all__ = ["Phonology", "SenseONNX", "VoiceONNX", "__model_schema_version__", "__version__", "write_pcm16_wav"]
