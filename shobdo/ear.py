"""Shobdo Ear local streaming Bangla ASR ONNX Runtime wrapper (zero top-level heavy deps)."""

from __future__ import annotations
from collections.abc import Sequence
import io, json, math, struct, wave
from pathlib import Path
from typing import Any
from shobdo.hub import DEFAULT_CACHE_DIR
from shobdo.kn_lm import ModifiedKneserNeyLM, rescore_ctc_nbest_with_kn_lm
from shobdo_ear import EarConfig
from shobdo_ear.frontend import LOG_FLOOR, SR, ctc_greedy_decode, ctc_prefix_beam_decode, extract_log_mel, resample_fir
from shobdo_ear.lm_rescore import CompactBigramLM, ctc_prefix_beam_with_lm, rescore_ctc_beam_hypotheses

DEFAULT_LM_FILENAME = "shobdo-ear-lm-v1.json"
DEFAULT_KN3_LM_FILENAME = "shobdo-ear-kn3-lm.json.gz"
DEFAULT_LM_WEIGHT, DEFAULT_WORD_BONUS = 0.10, 0.20
DEFAULT_KN3_LM_WEIGHT, DEFAULT_KN3_WORD_BONUS = 0.20, 0.15


def _ear_lm_type(lm_obj: CompactBigramLM | ModifiedKneserNeyLM | None) -> str:
    return "none" if lm_obj is None else ("kn3" if isinstance(lm_obj, ModifiedKneserNeyLM) else "bigram")


def load_ear_lm(path: str | Path) -> CompactBigramLM | ModifiedKneserNeyLM:
    """Load either a ModifiedKneserNeyLM (.json.gz / 3-gram) or CompactBigramLM (.json)."""
    if (p := Path(path)).name.endswith(".gz"): return ModifiedKneserNeyLM.load(p)
    raw = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and ((raw.get("schema_version") == 2 and all(k in raw for k in ("v", "u", "b", "t")))
                                   or "trigrams" in raw or "char_ngrams" in raw or raw.get("format") == "shobdo_kn3_lm_v1"):
        return ModifiedKneserNeyLM.from_dict(raw)
    return CompactBigramLM.load(p)


def _validate_finite_float(name: str, value: float) -> float:
    out = float(value)
    if not math.isfinite(out): raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def resolve_ear_lm_path(lm_path: str | Path | None = None, *, models_dir: str | Path | None = None,
                        lm_filename: str = DEFAULT_LM_FILENAME, prefer_kn3: bool = True) -> Path:
    """Resolve Shobdo Ear N-best LM path (preferring KN3 .json.gz over bigram .json), failing closed if absent."""
    filenames = list(dict.fromkeys(([DEFAULT_KN3_LM_FILENAME] if prefer_kn3 else []) + ([lm_filename] if lm_filename else []) + [DEFAULT_LM_FILENAME]))
    if lm_path is not None:
        raw = Path(lm_path).expanduser()
        if raw.is_dir():
            cands = [raw / fn for fn in filenames]
            if (m := next((c for c in cands if c.is_file()), None)) is not None: return m
            raise FileNotFoundError(f"Shobdo Ear N-best LM artifact ({DEFAULT_KN3_LM_FILENAME} or {DEFAULT_LM_FILENAME}) not found in {raw}; searched: {', '.join(map(str, cands))}.")
        if raw.is_file(): return raw
        raise FileNotFoundError(f"Shobdo Ear N-best LM file not found: {raw}. Provide a valid lm_path or place {DEFAULT_KN3_LM_FILENAME} or {DEFAULT_LM_FILENAME} inside your models directory.")
    search_dirs = (Path(models_dir).expanduser(),) if models_dir is not None else (Path.cwd() / "web" / "models", Path(__file__).resolve().parents[1] / "web" / "models", DEFAULT_CACHE_DIR)
    cands = list(dict.fromkeys(base / fn for base in search_dirs for fn in filenames))
    if (m := next((c for c in cands if c.is_file()), None)) is not None: return m
    raise FileNotFoundError(f"Shobdo Ear N-best LM artifact ({DEFAULT_KN3_LM_FILENAME} or {DEFAULT_LM_FILENAME}) not found; searched: {', '.join(map(str, cands))}.")


def _decode_audio_input(audio) -> tuple[list[float], int]:
    """Decode WAV path/bytes or float PCM sequence to (samples, sample_rate)."""
    if isinstance(audio, (str, Path)): audio = Path(audio).read_bytes()
    if isinstance(audio, (bytes, bytearray)):
        if audio[:4] == b"RIFF":
            try:
                with wave.open(io.BytesIO(audio), "rb") as wf:
                    sr, ch, sw, raw = wf.getframerate(), wf.getnchannels(), wf.getsampwidth(), wf.readframes(wf.getnframes())
                    if sw == 2:
                        vals = struct.unpack(f"<{len(raw) // 2}h", raw)
                        return [v / 32768.0 for v in (vals[::ch] if ch > 1 else vals)], sr
            except wave.Error: return [], SR
        return [], SR
    return [float(x) for x in audio], SR


class EarONNX:
    """Local CPU ONNX Runtime inference wrapper for ShobdoEar-FC22 streaming ASR (v1.0/v1.1/v1.2)."""

    def __init__(self, model_path: str | Path = "web/models/shobdo-ear-fc22-int8.onnx", threads: int = 1,
                 nbest_lm: bool = False, lm_path: str | Path | None = None, lm_weight: float = DEFAULT_LM_WEIGHT,
                 word_bonus: float = DEFAULT_WORD_BONUS, char_backoff_weight: float | None = None):
        raw = Path(model_path)
        self.model_path = (raw / "shobdo-ear-fc22-int8.onnx") if raw.is_dir() else raw
        self.models_dir = self.model_path.parent
        mp = next((p for p in (self.models_dir / "shobdo-ear-meta.json", self.model_path.with_suffix(".json")) if p.is_file()), None)
        self.meta = json.loads(mp.read_text(encoding="utf-8")) if mp else {}
        self.pieces: list[str] = self.meta.get("pieces", ["<blank>"])
        self.blank_id: int = int(self.meta.get("blank_id", 0))
        self.beam_size_default: int = int(self.meta.get("beam_size_default", 8))
        self.nbest_lm, self.lm_path = bool(nbest_lm), Path(lm_path) if lm_path is not None else None
        self.lm_weight = _validate_finite_float("lm_weight", lm_weight)
        self.word_bonus = _validate_finite_float("word_bonus", word_bonus)
        self.char_backoff_weight = _validate_finite_float("char_backoff_weight", char_backoff_weight) if char_backoff_weight is not None else None
        self._lm_cache: dict[Path, CompactBigramLM | ModifiedKneserNeyLM] = {}
        self._lm: CompactBigramLM | ModifiedKneserNeyLM | None = None
        self._lm_default_path: Path | None = None
        self.last_result: dict[str, Any] | None = None
        if self.nbest_lm: self._get_lm(self.lm_path)
        from shobdo._core import create_ort_session
        self.session = create_ort_session(self.model_path, threads)
        self._input_names = [inp.name for inp in self.session.get_inputs()]
        self._cache_names = [n for n in self._input_names if n != "mel"]
        self._output_names = [o.name for o in self.session.get_outputs()] if callable(getattr(self.session, "get_outputs", None)) else []

    @property
    def lm(self) -> CompactBigramLM | ModifiedKneserNeyLM | None: return getattr(self, "_lm", None)

    def _resolve_lm_path(self, lm_path: str | Path | None = None, *, prefer_kn3: bool = True) -> Path:
        meta = getattr(self, "meta", None) or {}
        mdir = getattr(self, "models_dir", None) or (Path(getattr(self, "model_path")).parent if getattr(self, "model_path", None) is not None else None)
        return resolve_ear_lm_path(lm_path if lm_path is not None else getattr(self, "lm_path", None),
                                   models_dir=mdir, lm_filename=str(meta.get("lm_file") or DEFAULT_LM_FILENAME), prefer_kn3=prefer_kn3)

    def _get_lm(self, lm_path: str | Path | None = None) -> tuple[CompactBigramLM | ModifiedKneserNeyLM, Path]:
        if (cache := getattr(self, "_lm_cache", None)) is None: cache = {}; self._lm_cache = cache
        eff_path = lm_path if lm_path is not None else getattr(self, "lm_path", None)
        if eff_path is None and (cd := getattr(self, "_lm_default_path", None)) is not None and cd in cache:
            self._lm = cache[cd]; return self._lm, cd
        resolved = self._resolve_lm_path(eff_path).resolve()
        if (lm := cache.get(resolved)) is None: lm = cache[resolved] = load_ear_lm(resolved)
        if eff_path is None: self._lm_default_path = resolved
        self._lm = lm; return lm, resolved

    def reset_caches(self):
        import numpy as np
        shapes = {**EarConfig().cache_shapes(), **(self.meta.get("cache_shapes") or {})}
        return {k: np.zeros(tuple(shapes[k]), dtype=np.float32) for k in self._cache_names}

    def _resolve_decode_cfg(self, beam_size, nbest_lm, lm_path, lm_weight, word_bonus, char_backoff_weight):
        meta = getattr(self, "meta", None) or {}
        eff_beam = int(getattr(self, "beam_size_default", meta.get("beam_size_default", 8)) if beam_size is None else beam_size)
        use_lm = bool(getattr(self, "nbest_lm", False) if nbest_lm is None else nbest_lm)
        lm_w = _validate_finite_float("lm_weight", getattr(self, "lm_weight", DEFAULT_LM_WEIGHT) if lm_weight is None else lm_weight)
        wb = _validate_finite_float("word_bonus", getattr(self, "word_bonus", DEFAULT_WORD_BONUS) if word_bonus is None else word_bonus)
        rcbw = getattr(self, "char_backoff_weight", None) if char_backoff_weight is None else char_backoff_weight
        cbw = 0.0 if rcbw is None else _validate_finite_float("char_backoff_weight", rcbw)
        return eff_beam, use_lm, lm_w, wb, cbw, (self._get_lm(lm_path) if use_lm else None)

    def _store_result(self, text: str, eff_beam: int, rescored: bool, lm_kind: str, lm_w: float, wb: float, lm_path: Path | None, nbest: list, return_details: bool):
        res = {"text": text, "beam_size": eff_beam, "lm_rescored": rescored, "lm_type": lm_kind,
               "lm_weight": lm_w, "word_bonus": wb, "lm_path": str(lm_path) if lm_path is not None else None, "nbest": nbest}
        self.last_result = res
        return res if return_details else text

    def _decode_log_probs_impl(self, log_probs: Sequence[Sequence[float]], *, eff_beam: int, use_nbest_lm: bool, eff_lm_weight: float,
                               eff_word_bonus: float, eff_char_backoff_weight: float, lm_pair: tuple[CompactBigramLM | ModifiedKneserNeyLM, Path] | None,
                               return_details: bool) -> str | dict[str, Any]:
        rows = log_probs.tolist() if hasattr(log_probs, "tolist") else list(log_probs)
        meta = getattr(self, "meta", None) or {}
        pieces, blank_id = getattr(self, "pieces", meta.get("pieces", ["<blank>"])), int(getattr(self, "blank_id", meta.get("blank_id", 0)))
        lm_obj, resolved_lm_path = lm_pair if lm_pair is not None else (None, None)
        lm_kind = _ear_lm_type(lm_obj) if use_nbest_lm else "none"
        if not rows or eff_beam <= 0:
            return self._store_result("", eff_beam, False, lm_kind, eff_lm_weight if use_nbest_lm else 0.0, eff_word_bonus if use_nbest_lm else 0.0, resolved_lm_path, [], return_details)
        if use_nbest_lm:
            nbest = ctc_prefix_beam_with_lm(rows, pieces, blank_id=blank_id, beam_size=eff_beam, lm=None, lm_weight=0.0, word_bonus=0.0, return_nbest=True)
            pairs = [(str(h["text"]), float(h["acoustic_score"])) for h in nbest]
            if not pairs: ranked = []
            elif isinstance(lm_obj, ModifiedKneserNeyLM):
                ranked = rescore_ctc_nbest_with_kn_lm(pairs, lm_obj, lm_weight=eff_lm_weight, word_bonus=eff_word_bonus, char_backoff_weight=eff_char_backoff_weight)
            else:
                ranked = rescore_ctc_beam_hypotheses(pairs, lm_obj, lm_weight=eff_lm_weight, word_bonus=eff_word_bonus)
            return self._store_result(ranked[0]["text"] if ranked else "", eff_beam, True, lm_kind, eff_lm_weight, eff_word_bonus, resolved_lm_path, ranked, return_details)
        text = ctc_prefix_beam_decode(rows, pieces, beam_size=eff_beam, blank_id=blank_id) if eff_beam > 1 else ctc_greedy_decode([max(range(len(r)), key=lambda i: r[i]) for r in rows if r], pieces, blank_id=blank_id)
        return self._store_result(text, eff_beam, False, "none", 0.0, 0.0, None, [], return_details)

    def decode_log_probs(self, log_probs: Sequence[Sequence[float]], *, beam_size: int | None = None, nbest_lm: bool | None = None,
                         lm_path: str | Path | None = None, lm_weight: float | None = None, word_bonus: float | None = None,
                         char_backoff_weight: float | None = None, return_details: bool = False) -> str | dict[str, Any]:
        """Decode [T, V] CTC log-probs with pure Beam-K/greedy or opt-in N-best KN3/bigram LM rescoring."""
        b, ul, lw, wb, cbw, lp = self._resolve_decode_cfg(beam_size, nbest_lm, lm_path, lm_weight, word_bonus, char_backoff_weight)
        return self._decode_log_probs_impl(log_probs, eff_beam=b, use_nbest_lm=ul, eff_lm_weight=lw, eff_word_bonus=wb,
                                          eff_char_backoff_weight=cbw, lm_pair=lp, return_details=return_details)

    def transcribe(self, audio, sample_rate: int = SR, beam_size: int | None = None, nbest_lm: bool | None = None,
                   lm_path: str | Path | None = None, lm_weight: float | None = None, word_bonus: float | None = None,
                   char_backoff_weight: float | None = None, return_details: bool = False) -> str | dict[str, Any]:
        import numpy as np
        eff_beam, use_lm, lm_w, wb, cbw, lm_pair = self._resolve_decode_cfg(beam_size, nbest_lm, lm_path, lm_weight, word_bonus, char_backoff_weight)
        lm_obj, resolved_lm_path = lm_pair if lm_pair is not None else (None, None)
        lm_kind = _ear_lm_type(lm_obj) if use_lm else "none"
        samples, sr = _decode_audio_input(audio)
        if isinstance(audio, (list, tuple)) or hasattr(audio, "__array__"): sr = sample_rate
        frames = extract_log_mel(resample_fir(samples, sr, SR) if sr != SR else samples)[0] if samples else []
        if not frames:
            return self._store_result("", eff_beam, False, lm_kind, lm_w if use_lm else 0.0, wb if use_lm else 0.0, resolved_lm_path, [], return_details)
        meta, mel, log_floor = getattr(self, "meta", None) or {}, np.asarray(frames, dtype=np.float32), math.log(LOG_FLOOR)
        if (m_mean := meta.get("mel_mean")) and (m_inv := meta.get("mel_inv_std")):
            mv, iv = np.asarray(m_mean, dtype=np.float32), np.asarray(m_inv, dtype=np.float32)
            mel, pad_vec = (mel - mv[None, :]) * iv[None, :], ((log_floor - mv) * iv).astype(np.float32)
        else:
            pad_vec = np.full((mel.shape[1],), log_floor, dtype=np.float32)
        chunk_frames, caches, ids, lp_rows, raw_len = int(meta.get("chunk_mel_frames", 32)), self.reset_caches(), [], [], len(mel)
        out_idx, collect_lp = {n: i for i, n in enumerate(getattr(self, "_output_names", ()))}, (eff_beam > 1 or use_lm)
        for st in range(0, raw_len, chunk_frames):
            chunk = mel[st : st + chunk_frames]
            if len(chunk) < chunk_frames:
                chunk = np.concatenate((chunk, np.broadcast_to(pad_vec[None, :], (chunk_frames - len(chunk), mel.shape[1]))), axis=0)
            outs = self.session.run(None, {"mel": chunk[None, :, :], **caches})
            lp = outs[out_idx.get("log_probs", 0)][0]
            caches = {k: outs[out_idx.get(f"next_{k}", i + 1)] for i, k in enumerate(self._cache_names)}
            if collect_lp: lp_rows.extend(lp.tolist())
            else: ids.extend(int(x) for x in np.argmax(lp, axis=-1).tolist())
        keep = max(raw_len // 8, 1)
        if not collect_lp:
            text = ctc_greedy_decode(ids[:keep], self.pieces, blank_id=int(getattr(self, "blank_id", meta.get("blank_id", 0)))) if eff_beam == 1 else ""
            return self._store_result(text, eff_beam, False, "none", 0.0, 0.0, None, [], return_details)
        return self._decode_log_probs_impl(lp_rows[:keep], eff_beam=eff_beam, use_nbest_lm=use_lm, eff_lm_weight=lm_w,
                                          eff_word_bonus=wb, eff_char_backoff_weight=cbw, lm_pair=lm_pair, return_details=return_details)

    def transcribe_with_details(self, audio, sample_rate: int = SR, beam_size: int | None = None, nbest_lm: bool | None = None,
                                lm_path: str | Path | None = None, lm_weight: float | None = None, word_bonus: float | None = None,
                                char_backoff_weight: float | None = None) -> dict[str, Any]:
        """Transcribe audio and return structured metadata including lm_rescored, lm_type, lm_weight, and word_bonus."""
        res = self.transcribe(audio, sample_rate=sample_rate, beam_size=beam_size, nbest_lm=nbest_lm, lm_path=lm_path,
                              lm_weight=lm_weight, word_bonus=word_bonus, char_backoff_weight=char_backoff_weight, return_details=True)
        assert isinstance(res, dict)
        return res


__all__ = [
    "CompactBigramLM", "DEFAULT_KN3_LM_FILENAME", "DEFAULT_KN3_LM_WEIGHT", "DEFAULT_KN3_WORD_BONUS",
    "DEFAULT_LM_FILENAME", "DEFAULT_LM_WEIGHT", "DEFAULT_WORD_BONUS", "EarONNX", "ModifiedKneserNeyLM",
    "load_ear_lm", "resolve_ear_lm_path",
]
