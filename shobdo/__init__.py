"""Shobdo unified Python SDK: zero-dependency Bengali phonology plus local ONNX engines."""

from __future__ import annotations
from array import array
import json, sys, time, unicodedata, wave
from pathlib import Path
from shobdo._version import __model_schema_version__, __version__
from shobdo_voice.text import (
    Phonemized,
    frontend_fingerprint as _voice_frontend_fingerprint,
    phonemize,
    trace_text,
    validate_schema_ids,
)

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
    """Local CPU ONNX Runtime inference wrapper for Shobdo Voice (v1 Full/Lite & v2 4-speaker Safe-INT8 + SSML-Lite)."""
    def __init__(self, model_path: str | Path = "web/models/shobdo-voice-v0.1.onnx", threads: int = 1):
        self.model_path = Path(model_path)
        meta_path = self.model_path.with_suffix(".json")
        if not meta_path.exists(): raise FileNotFoundError(f"Missing voice metadata sidecar: {meta_path}")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.symbol_schema = int(self.meta.get("symbol_schema", 1))
        if (meta_fp := self.meta.get("frontend_fingerprint")) is not None:
            exp_fp = _voice_frontend_fingerprint(self.symbol_schema)
            if meta_fp != exp_fp:
                raise ValueError(f"Voice frontend_fingerprint mismatch: model={meta_fp!r}, runtime={exp_fp!r}")
        self.session = _ort_session(self.model_path, threads)

    _VOICE_ALIASES = {
        "female": "in_female",
        "male": "in_male",
        "in_female": "female",
        "bd_female": "female",
        "in_male": "male",
        "bd_male": "male",
        "bn-IN": "in_female",
        "bn-BD": "bd_female",
        "bn-IN-female": "in_female",
        "bn-IN-male": "in_male",
        "bn-BD-female": "bd_female",
        "bn-BD-male": "bd_male",
    }

    def _resolve_voice(self, voice: str) -> str:
        voices = self.meta["voices"]
        if voice in voices:
            return voice
        alias = self._VOICE_ALIASES.get(voice)
        if alias is not None:
            if alias in voices:
                return alias
            alias2 = self._VOICE_ALIASES.get(alias)
            if alias2 is not None and alias2 in voices:
                return alias2
        raise ValueError(f"Unknown voice {voice!r}; expected one of {voices}")

    def _encode_ssml_segment(self, seg, use_norm: bool) -> Phonemized | None:
        from shobdo_voice.text import (
            BOS,
            EOS,
            SYMBOL_TO_ID,
            SYMBOL_TO_ID_V2,
            WEIGHT_NONE,
            _BOS_ID,
            _EOS_ID,
            _UNK_ID,
            _V2_TO_V1_MAP,
            _weights_for_phones,
        )

        schema = getattr(self, "symbol_schema", int(self.meta.get("symbol_schema", 1)))
        if seg.phonemes:
            s2i = SYMBOL_TO_ID_V2 if schema >= 2 else SYMBOL_TO_ID
            phones: list[str] = []
            for p in seg.phonemes:
                if p in s2i:
                    phones.append(p)
                elif schema == 1 and p in _V2_TO_V1_MAP:
                    phones.extend(_V2_TO_V1_MAP[p])
                else:
                    phones.append(p)
            syms = (BOS, *phones, EOS)
            ids = (_BOS_ID, *(s2i.get(p, _UNK_ID) for p in phones), _EOS_ID)
            weights = (WEIGHT_NONE, *_weights_for_phones(phones, schema=schema), WEIGHT_NONE)
            validate_schema_ids(ids, expected_schema=schema)
            return Phonemized(syms, ids, weights, ())
        if not seg.text:
            return None
        try:
            ph = phonemize(seg.text, mode="phonological", rules="v2" if schema >= 2 else "v1", schema=schema, normalize=use_norm)
        except ValueError as exc:
            if "nothing to pronounce" in str(exc):
                return None
            raise
        validate_schema_ids(ph.ids, expected_schema=schema)
        return ph

    def speak_ssml(self, ssml_text: str, voice: str = "female", speed: float = 1.0, pitch_shift: float = 0.0, pitch_range: float = 1.0, normalize: bool | None = None):
        import numpy as np
        from shobdo_voice.ssml import parse_ssml

        resolved = self._resolve_voice(voice)
        voice_idx = self.meta["voices"].index(resolved)
        sr = int(self.meta["sample_rate"])
        schema = getattr(self, "symbol_schema", int(self.meta.get("symbol_schema", 1)))
        use_norm = (schema >= 2) if normalize is None else bool(normalize)
        segments = parse_ssml(ssml_text)
        parts: list = []
        for seg in segments:
            if seg.break_ms > 0:
                n_sil = int(round(seg.break_ms * sr / 1000.0))
                if n_sil > 0:
                    parts.append(np.zeros((n_sil,), dtype=np.float32))
                continue
            ph = self._encode_ssml_segment(seg, use_norm)
            if ph is None:
                continue
            eff_speed = max(0.25, float(speed) * float(seg.rate))
            eff_pitch = float(pitch_shift) + float(seg.pitch_st)
            eff_range = float(pitch_range) * (1.15 if seg.emphasis else 1.0)
            audio, _ = self.session.run(None, {
                "tokens": np.array([ph.ids], dtype=np.int64), "weight": np.array([ph.weight], dtype=np.int64),
                "voice": np.array([voice_idx], dtype=np.int64), "speed": np.array([eff_speed], dtype=np.float32),
                "pitch_shift": np.array([eff_pitch], dtype=np.float32), "pitch_range": np.array([eff_range], dtype=np.float32),
            })
            parts.append(audio[0].astype(np.float32))
        if not parts:
            raise ValueError("nothing to pronounce")
        return (parts[0] if len(parts) == 1 else np.concatenate(parts).astype(np.float32)), sr

    def speak(self, text: str, voice: str = "female", speed: float = 1.0, pitch_shift: float = 0.0, pitch_range: float = 1.0, normalize: bool | None = None, ssml: bool | None = None):
        from shobdo_voice.ssml import _TAG_RE

        if ssml is True or (ssml is None and bool(_TAG_RE.search(text))):
            return self.speak_ssml(text, voice=voice, speed=speed, pitch_shift=pitch_shift, pitch_range=pitch_range, normalize=normalize)
        import numpy as np
        resolved = self._resolve_voice(voice)
        voices = self.meta["voices"]
        schema = getattr(self, "symbol_schema", int(self.meta.get("symbol_schema", 1)))
        use_norm = (schema >= 2) if normalize is None else bool(normalize)
        ph = phonemize(text, mode="phonological", rules="v2" if schema >= 2 else "v1", schema=schema, normalize=use_norm)
        validate_schema_ids(ph.ids, expected_schema=schema)
        audio, _ = self.session.run(None, {
            "tokens": np.array([ph.ids], dtype=np.int64), "weight": np.array([ph.weight], dtype=np.int64),
            "voice": np.array([voices.index(resolved)], dtype=np.int64), "speed": np.array([float(speed)], dtype=np.float32),
            "pitch_shift": np.array([float(pitch_shift)], dtype=np.float32), "pitch_range": np.array([float(pitch_range)], dtype=np.float32),
        })
        return audio[0].astype(np.float32), int(self.meta["sample_rate"])

    def speak_to_wav(self, text: str, output_path: str | Path, **kwargs) -> Path:
        pcm, sr = self.speak(text, **kwargs)
        return write_pcm16_wav(output_path, pcm, sr)

SENSE_ACT_EXIT_LOOP: dict[str, int] = {
    "<g2p>": 2,
    "<roman>": 2,
    "<norm>": 3,
    "<fix>": 3,
    "<register>": 3,
    "<en>": 3,
    "<dialect>": 4,
    "<bn>": 4,
    "<mix>": 4,
    "<punct>": 4,
}

def _sense_act_telemetry(mode: str, enc_loops: int) -> tuple[int, float]:
    loops = max(1, int(enc_loops))
    rec = min(loops, SENSE_ACT_EXIT_LOOP.get(str(mode), loops))
    saved_pct = round(max(0.0, (loops - rec) / float(loops)) * 100.0, 1)
    return rec, saved_pct

class SenseONNX:
    """Local CPU ONNX Runtime inference wrapper for Shobdo Sense split INT8 models."""
    def __init__(self, models_dir: str | Path = "web/models", threads: int = 1):
        self.models_dir = Path(models_dir)
        self.meta = json.loads((self.models_dir / "shobdo-sense-meta.json").read_text(encoding="utf-8"))
        from shobdo_sense.frontend import frontend_meta as _sense_frontend_meta
        self.frontend_schema = int((self.meta.get("frontend") or {}).get("version", 1))
        if (meta_fp := (self.meta.get("frontend") or {}).get("fingerprint")) is not None:
            exp_fp = _sense_frontend_meta(self.frontend_schema)["fingerprint"]
            if meta_fp != exp_fp:
                raise ValueError(f"Sense frontend fingerprint mismatch: model={meta_fp!r}, runtime={exp_fp!r}")
        self.tok = json.loads((self.models_dir / "shobdo-sense-tokenizer.json").read_text(encoding="utf-8"))
        self.enc = _ort_session(self.models_dir / self.meta["encoder_file"], threads)
        self.dec = _ort_session(self.models_dir / self.meta["decoder_file"], threads)
        self.last_telemetry: dict[str, object] | None = None

    @staticmethod
    def _decode_sp(ids: list[int], pieces: list[str]) -> str:
        raw = unicodedata.normalize("NFC", "".join(pieces[i] for i in ids if 2 < i < len(pieces)).replace("\u2581", " ").strip())
        if "\u09bc" in raw:
            raw = raw.replace("\u09a1\u09bc", "\u09dc").replace("\u09a2\u09bc", "\u09dd").replace("\u09af\u09bc", "\u09df")
        return raw

    def run_stream(self, text: str, mode: str = "<bn>", chunk_chars: int = 220, overlap_chars: int = 36, **kwargs):
        """Stream arbitrary-length Bangla/Banglish text without 256/384-char truncation."""
        from shobdo_sense.streaming import stream_chunks

        max_src = int((self.meta.get("config") or {}).get("max_src_len", 384))
        return stream_chunks(
            text,
            mode,
            lambda ch, m: self.run(ch, mode=m, **kwargs),
            chunk_chars=chunk_chars,
            overlap_chars=overlap_chars,
            max_len=max_src,
        )

    def _record_telemetry(self, text: str, mode: str, enc_loops: int, encode_ms: float, decode_ms: float) -> str:
        rec_loop, saved_pct = _sense_act_telemetry(mode, enc_loops)
        self.last_telemetry = {
            "text": text,
            "mode": mode,
            "enc_loops": int(enc_loops),
            "recommended_exit_loop": rec_loop,
            "estimated_flops_saved_pct": saved_pct,
            "encode_ms": round(float(encode_ms), 3),
            "decode_ms": round(float(decode_ms), 3),
        }
        return text

    def run_with_details(self, text: str, mode: str = "<bn>", max_new_tokens: int = 128, mix_bias: float = 1.5, beam_size: int = 1, length_penalty: float = 1.0) -> dict[str, object]:
        """Run Sense ONNX inference and return text plus loop-depth & EXP-INTERP-002 ACT telemetry."""
        self.run(text, mode=mode, max_new_tokens=max_new_tokens, mix_bias=mix_bias, beam_size=beam_size, length_penalty=length_penalty)
        assert isinstance(self.last_telemetry, dict)
        return dict(self.last_telemetry)

    def run(self, text: str, mode: str = "<bn>", max_new_tokens: int = 128, mix_bias: float = 1.5, beam_size: int = 1, length_penalty: float = 1.0) -> str:
        if beam_size < 1:
            raise ValueError(f"beam_size must be >= 1, got {beam_size!r}")
        import numpy as np
        from shobdo_sense.frontend import MODE_MIX, encode_source, mix_latin_bias_ids
        cfg = self.meta["config"]
        enc_loops = int(cfg.get("enc_loops", 4))
        schema = getattr(self, "frontend_schema", int((self.meta.get("frontend") or {}).get("version", 1)))
        ids, feats = encode_source(text, mode, cfg["max_src_len"], schema=schema)
        src_mask = np.ones((1, len(ids)), dtype=np.float32)
        t_enc0 = time.perf_counter()
        cross = self.enc.run(None, {"src_ids": np.array([ids], dtype=np.int64), "src_feats": np.array([feats], dtype=np.float32), "src_mask": src_mask})
        encode_ms = (time.perf_counter() - t_enc0) * 1000.0
        t_dec0 = time.perf_counter()
        n_layers, pad_id, eos_id, bos_id = int(cfg["dec_layers"]), int(cfg.get("pad_id", 0)), int(cfg["eos_id"]), int(cfg["bos_id"])
        bias_ids = mix_latin_bias_ids(text, self.tok["pieces"]) if (mode == MODE_MIX and mix_bias != 0.0) else []
        base = {"src_mask": src_mask, **{f"cross_{'kv'[o]}_{i}": cross[2 * i + o] for i in range(n_layers) for o in (0, 1)}}
        max_steps = min(max_new_tokens, int(cfg["max_tgt_len"]) - 1)
        past = [np.zeros((1, int(cfg["dec_n_heads"]), 0, int(cfg["dec_d_kv"])), dtype=np.float32) for _ in range(2 * n_layers)]
        if beam_size <= 1:
            cur_tok, gen = bos_id, []
            tok_buf, step_buf = np.empty((1, 1), dtype=np.int64), np.empty((1,), dtype=np.int64)
            for step in range(max_steps):
                tok_buf[0, 0], step_buf[0] = cur_tok, step
                outs = self.dec.run(None, {**base, "token_id": tok_buf, "step_pos": step_buf, **{f"past_{'kv'[o]}_{i}": past[2 * i + o] for i in range(n_layers) for o in (0, 1)}})
                logits = outs[0][0].astype(np.float32, copy=True)
                if pad_id >= 0: logits[pad_id] = -1e9
                if step == 0: logits[eos_id] = -1e9
                if bias_ids: logits[bias_ids] += mix_bias
                if (nxt := int(np.argmax(logits))) == eos_id: break
                gen.append(nxt); cur_tok = nxt; past = outs[1:]
            out_text = self._decode_sp(gen, self.tok["pieces"])
            return self._record_telemetry(out_text, mode, enc_loops, encode_ms, (time.perf_counter() - t_dec0) * 1000.0)

        # Batched Beam Search (falls back cleanly to per-beam stepping on legacy batch=1 ONNX decoders)
        dec_ins = self.dec.get_inputs() if callable(getattr(self.dec, "get_inputs", None)) else []
        tok_in = next((inp for inp in dec_ins if getattr(inp, "name", "") == "token_id"), dec_ins[0] if dec_ins else None)
        dyn_batch = tok_in is None or not tok_in.shape or not isinstance(tok_in.shape[0], int) or tok_in.shape[0] != 1
        scores, seqs, finished = [0.0], [[]], []
        tok_arr = np.array([[bos_id]], dtype=np.int64)
        lp_norm = lambda n: ((5.0 + n) / 6.0) ** length_penalty
        for step in range(max_steps):
            if not scores: break
            step_buf = np.array([step], dtype=np.int64)
            if dyn_batch or len(scores) == 1:
                outs = self.dec.run(None, {**base, "token_id": tok_arr, "step_pos": step_buf, **{f"past_{'kv'[o]}_{i}": past[2 * i + o] for i in range(n_layers) for o in (0, 1)}})
                lg, new_past = outs[0].astype(np.float32, copy=True), outs[1:]
            else:
                per = [self.dec.run(None, {**base, "token_id": tok_arr[b : b + 1], "step_pos": step_buf, **{f"past_{'kv'[o]}_{i}": past[2 * i + o][b : b + 1] for i in range(n_layers) for o in (0, 1)}}) for b in range(len(scores))]
                lg = np.concatenate([o[0] for o in per], axis=0).astype(np.float32, copy=True)
                new_past = [np.concatenate([o[k + 1] for o in per], axis=0) for k in range(2 * n_layers)]
            if pad_id >= 0: lg[:, pad_id] = -1e9
            if step == 0: lg[:, eos_id] = -1e9
            if bias_ids: lg[:, bias_ids] += mix_bias
            mx = lg.max(axis=-1, keepdims=True)
            log_p = lg - mx - np.log(np.exp(lg - mx).sum(axis=-1, keepdims=True))
            k = min(max(beam_size * 2, beam_size + 1), log_p.shape[-1])
            cands = []
            for bi, (sc, seq) in enumerate(zip(scores, seqs)):
                row = log_p[bi]
                top_idx = np.argpartition(row, -k)[-k:]
                top_idx = top_idx[np.argsort(row[top_idx])[::-1]]
                for tid in top_idx.tolist():
                    ns = sc + float(row[tid])
                    if tid == eos_id: finished.append((ns / lp_norm(max(len(seq), 1)), seq))
                    else: cands.append((ns, bi, seq + [tid], tid))
            if not cands: break
            cands.sort(key=lambda it: it[0], reverse=True)
            top_c = cands[:beam_size]
            if len(finished) >= beam_size and max(s for s, _ in finished) >= top_c[0][0] / lp_norm(step + 2): break
            p_idx = np.array([c[1] for c in top_c], dtype=np.int64)
            past = [t[p_idx] for t in new_past]
            scores, seqs = [c[0] for c in top_c], [c[2] for c in top_c]
            tok_arr = np.array([[c[3]] for c in top_c], dtype=np.int64)
        best = max(finished, key=lambda it: it[0])[1] if finished else (seqs[0] if seqs else [])
        out_text = self._decode_sp(best, self.tok["pieces"])
        return self._record_telemetry(out_text, mode, enc_loops, encode_ms, (time.perf_counter() - t_dec0) * 1000.0)

from shobdo.client import ShobdoClient, ShobdoClientError
from shobdo.ear import CompactBigramLM, EarONNX, ModifiedKneserNeyLM, load_ear_lm, resolve_ear_lm_path
from shobdo.hub import ModelHub
from shobdo.pipeline import CalibratedRepairGuard, ShobdoPipeline
from shobdo.read import ReadONNX

__all__ = [
    "CalibratedRepairGuard",
    "CompactBigramLM",
    "EarONNX",
    "ModelHub",
    "ModifiedKneserNeyLM",
    "Phonology",
    "ReadONNX",
    "SENSE_ACT_EXIT_LOOP",
    "SenseONNX",
    "ShobdoClient",
    "ShobdoClientError",
    "ShobdoPipeline",
    "VoiceONNX",
    "__model_schema_version__",
    "__version__",
    "load_ear_lm",
    "resolve_ear_lm_path",
    "write_pcm16_wav",
]
