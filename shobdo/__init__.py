"""Shobdo unified Python SDK: zero-dependency Bengali phonology plus local ONNX engines."""

from __future__ import annotations
from array import array
import json, sys, wave
from pathlib import Path
from shobdo._version import __model_schema_version__, __version__
from shobdo_voice.text import Phonemized, phonemize, trace_text

_NP: object = ...
_PCM_LO = -32767.5 / 32767.0

class Phonology:
    """Deterministic Bengali phonology front-end matching web/src/phonology.js bit-for-bit."""
    phonemize = staticmethod(phonemize)
    trace = staticmethod(trace_text)

def write_pcm16_wav(path: str | Path, pcm, sample_rate: int = 24000) -> Path:
    """Write a mono float32 [-1, 1] waveform to 16-bit PCM WAV (NumPy fast-path + stdlib fallback)."""
    global _NP
    if _NP is ...:
        try: import numpy as _np; _NP = _np
        except ImportError: _NP = None
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if _NP is not None:
        src = pcm if isinstance(pcm, (list, tuple)) or hasattr(pcm, "__array__") else list(pcm)
        arr = _NP.asarray(src, dtype=_NP.float32 if getattr(pcm, "dtype", None) == _NP.float32 else _NP.float64)
        raw = _NP.rint(_NP.clip(arr * 32767.0, -32768.0, 32767.0)).astype("<i2").tobytes()
    else:
        _r, lo = round, _PCM_LO
        if not isinstance(pcm, (list, tuple)): pcm = list(pcm)
        try: buf = array("h", [_r(x * 32767.0) for x in pcm])
        except OverflowError: buf = array("h", [32767 if x >= 1.0 else -32768 if x <= lo else _r(x * 32767.0) for x in pcm])
        if sys.byteorder != "little": buf.byteswap()
        raw = buf
    with wave.open(str(out), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sample_rate); wf.writeframes(raw)
    return out

def _ort_session(path: Path, threads: int):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads, opts.inter_op_num_threads = threads, 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

class VoiceONNX:
    """Local CPU ONNX Runtime inference wrapper for Shobdo Voice (Full or Pruned Lite)."""
    def __init__(self, model_path: str | Path = "web/models/shobdo-voice-v0.1.onnx", threads: int = 1):
        self.model_path = Path(model_path)
        meta_path = self.model_path.with_suffix(".json")
        if not meta_path.exists(): raise FileNotFoundError(f"Missing voice metadata sidecar: {meta_path}")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.session = _ort_session(self.model_path, threads)

    def speak(self, text: str, voice: str = "female", speed: float = 1.0, pitch_shift: float = 0.0, pitch_range: float = 1.0):
        import numpy as np
        voices = self.meta["voices"]
        if voice not in voices: raise ValueError(f"Unknown voice {voice!r}; expected one of {voices}")
        ph = phonemize(text, mode="phonological")
        audio, _ = self.session.run(None, {
            "tokens": np.array([ph.ids], dtype=np.int64), "weight": np.array([ph.weight], dtype=np.int64),
            "voice": np.array([voices.index(voice)], dtype=np.int64), "speed": np.array([float(speed)], dtype=np.float32),
            "pitch_shift": np.array([float(pitch_shift)], dtype=np.float32), "pitch_range": np.array([float(pitch_range)], dtype=np.float32),
        })
        return audio[0].astype(np.float32), int(self.meta["sample_rate"])

    def speak_to_wav(self, text: str, output_path: str | Path, **kwargs) -> Path:
        pcm, sr = self.speak(text, **kwargs)
        return write_pcm16_wav(output_path, pcm, sr)

class SenseONNX:
    """Local CPU ONNX Runtime inference wrapper for Shobdo Sense split INT8 models."""
    def __init__(self, models_dir: str | Path = "web/models", threads: int = 1):
        self.models_dir = Path(models_dir)
        self.meta = json.loads((self.models_dir / "shobdo-sense-meta.json").read_text(encoding="utf-8"))
        self.tok = json.loads((self.models_dir / "shobdo-sense-tokenizer.json").read_text(encoding="utf-8"))
        self.enc = _ort_session(self.models_dir / self.meta["encoder_file"], threads)
        self.dec = _ort_session(self.models_dir / self.meta["decoder_file"], threads)

    @staticmethod
    def _decode_sp(ids: list[int], pieces: list[str]) -> str:
        return "".join(pieces[i] for i in ids if 3 < i < len(pieces)).replace("\u2581", " ").strip()

    def run(self, text: str, mode: str = "<bn>", max_new_tokens: int = 128) -> str:
        import numpy as np
        from shobdo_sense.frontend import encode_source
        cfg = self.meta["config"]
        ids, feats = encode_source(text, mode, cfg["max_src_len"])
        src_mask = np.ones((1, len(ids)), dtype=np.float32)
        cross = self.enc.run(None, {"src_ids": np.array([ids], dtype=np.int64), "src_feats": np.array([feats], dtype=np.float32), "src_mask": src_mask})
        n_layers, eos_id, cur_tok, gen = int(cfg["dec_layers"]), int(cfg["eos_id"]), int(cfg["bos_id"]), []
        past = [np.zeros((1, int(cfg["dec_n_heads"]), 0, int(cfg["dec_d_kv"])), dtype=np.float32) for _ in range(2 * n_layers)]
        base = {"src_mask": src_mask, **{f"cross_{'kv'[o]}_{i}": cross[2 * i + o] for i in range(n_layers) for o in (0, 1)}}
        tok_buf, step_buf = np.empty((1, 1), dtype=np.int64), np.empty((1,), dtype=np.int64)
        for step in range(min(max_new_tokens, int(cfg["max_tgt_len"]) - 1)):
            tok_buf[0, 0], step_buf[0] = cur_tok, step
            outs = self.dec.run(None, {**base, "token_id": tok_buf, "step_pos": step_buf, **{f"past_{'kv'[o]}_{i}": past[2 * i + o] for i in range(n_layers) for o in (0, 1)}})
            if (nxt := int(np.argmax(outs[0][0]))) == eos_id: break
            gen.append(nxt); cur_tok = nxt; past = outs[1:]
        return self._decode_sp(gen, self.tok["pieces"])

__all__ = ["Phonology", "SenseONNX", "VoiceONNX", "__model_schema_version__", "__version__", "write_pcm16_wav"]
