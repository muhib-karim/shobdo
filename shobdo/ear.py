"""Shobdo Ear local streaming Bangla ASR ONNX Runtime wrapper (zero top-level heavy deps)."""

from __future__ import annotations

from collections.abc import Sequence
import io
import json
import math
from pathlib import Path
import struct
from typing import Any
import wave

from shobdo.hub import DEFAULT_CACHE_DIR
from shobdo.kn_lm import ModifiedKneserNeyLM, rescore_ctc_nbest_with_kn_lm
from shobdo_ear import EarConfig
from shobdo_ear.frontend import LOG_FLOOR, SR, ctc_greedy_decode, ctc_prefix_beam_decode, extract_log_mel, resample_fir
from shobdo_ear.lm_rescore import CompactBigramLM, ctc_prefix_beam_with_lm, rescore_ctc_beam_hypotheses

DEFAULT_LM_FILENAME = "shobdo-ear-lm-v1.json"
DEFAULT_KN3_LM_FILENAME = "shobdo-ear-kn3-lm.json.gz"
DEFAULT_LM_WEIGHT = 0.10
DEFAULT_WORD_BONUS = 0.20
DEFAULT_KN3_LM_WEIGHT = 0.20
DEFAULT_KN3_WORD_BONUS = 0.15


def _ear_lm_type(lm_obj: CompactBigramLM | ModifiedKneserNeyLM | None) -> str:
    if lm_obj is None:
        return "none"
    if isinstance(lm_obj, ModifiedKneserNeyLM):
        return "kn3"
    return "bigram"


def load_ear_lm(path: str | Path) -> CompactBigramLM | ModifiedKneserNeyLM:
    """Load either a ModifiedKneserNeyLM (.json.gz / 3-gram) or CompactBigramLM (.json)."""
    p = Path(path)
    if p.name.endswith(".gz"):
        return ModifiedKneserNeyLM.load(p)
    raw = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and (
        (raw.get("schema_version") == 2 and all(k in raw for k in ("v", "u", "b", "t")))
        or "trigrams" in raw
        or "char_ngrams" in raw
        or raw.get("format") == "shobdo_kn3_lm_v1"
    ):
        return ModifiedKneserNeyLM.from_dict(raw)
    return CompactBigramLM.load(p)


def _validate_finite_float(name: str, value: float) -> float:
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def resolve_ear_lm_path(
    lm_path: str | Path | None = None,
    *,
    models_dir: str | Path | None = None,
    lm_filename: str = DEFAULT_LM_FILENAME,
    prefer_kn3: bool = True,
) -> Path:
    """Resolve Shobdo Ear N-best LM path (preferring KN3 .json.gz over bigram .json), failing closed if absent."""
    filenames: list[str] = []
    if prefer_kn3:
        filenames.append(DEFAULT_KN3_LM_FILENAME)
    if lm_filename and lm_filename not in filenames:
        filenames.append(lm_filename)
    if DEFAULT_LM_FILENAME not in filenames:
        filenames.append(DEFAULT_LM_FILENAME)

    if lm_path is not None:
        raw = Path(lm_path).expanduser()
        if raw.is_dir():
            dir_cands = [raw / fname for fname in filenames]
            for cand in dir_cands:
                if cand.is_file():
                    return cand
            searched = ", ".join(str(c) for c in dir_cands)
            raise FileNotFoundError(
                f"Shobdo Ear N-best LM artifact ({DEFAULT_KN3_LM_FILENAME} or {DEFAULT_LM_FILENAME}) not found in "
                f"{raw}; searched: {searched}. Provide a valid lm_path or place {DEFAULT_KN3_LM_FILENAME} "
                f"or {DEFAULT_LM_FILENAME} inside your models directory."
            )
        if raw.is_file():
            return raw
        raise FileNotFoundError(
            f"Shobdo Ear N-best LM file not found: {raw}. "
            f"Provide a valid lm_path or place {DEFAULT_KN3_LM_FILENAME} or {DEFAULT_LM_FILENAME} "
            f"inside your models directory."
        )

    candidates: list[Path] = []
    if models_dir is not None:
        search_dirs = (Path(models_dir).expanduser(),)
    else:
        search_dirs = (
            Path.cwd() / "web" / "models",
            Path(__file__).resolve().parents[1] / "web" / "models",
            DEFAULT_CACHE_DIR,
        )

    for base in search_dirs:
        for fname in filenames:
            cand = base / fname
            if cand not in candidates:
                candidates.append(cand)

    for cand in candidates:
        if cand.is_file():
            return cand

    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Shobdo Ear N-best LM artifact ({DEFAULT_KN3_LM_FILENAME} or {DEFAULT_LM_FILENAME}) not found; "
        f"searched: {searched}. "
        f"Pass lm_path=... or place {DEFAULT_KN3_LM_FILENAME} or {DEFAULT_LM_FILENAME} inside models_dir."
    )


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

    def __init__(
        self,
        model_path: str | Path = "web/models/shobdo-ear-fc22-int8.onnx",
        threads: int = 1,
        nbest_lm: bool = False,
        lm_path: str | Path | None = None,
        lm_weight: float = DEFAULT_LM_WEIGHT,
        word_bonus: float = DEFAULT_WORD_BONUS,
        char_backoff_weight: float | None = None,
    ):
        raw_path = Path(model_path)
        self.model_path = (raw_path / "shobdo-ear-fc22-int8.onnx") if raw_path.is_dir() else raw_path
        self.models_dir = self.model_path.parent
        cand_meta = [self.models_dir / "shobdo-ear-meta.json", self.model_path.with_suffix(".json")]
        meta_path = next((p for p in cand_meta if p.is_file()), None)
        self.meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path else {}
        self.pieces: list[str] = self.meta.get("pieces", ["<blank>"])
        self.blank_id: int = int(self.meta.get("blank_id", 0))
        self.beam_size_default: int = int(self.meta.get("beam_size_default", 8))

        self.nbest_lm: bool = bool(nbest_lm)
        self.lm_path: Path | None = Path(lm_path) if lm_path is not None else None
        self.lm_weight: float = _validate_finite_float("lm_weight", lm_weight)
        self.word_bonus: float = _validate_finite_float("word_bonus", word_bonus)
        self.char_backoff_weight: float | None = (
            _validate_finite_float("char_backoff_weight", char_backoff_weight)
            if char_backoff_weight is not None
            else None
        )
        self._lm_cache: dict[Path, CompactBigramLM | ModifiedKneserNeyLM] = {}
        self._lm: CompactBigramLM | ModifiedKneserNeyLM | None = None
        self._lm_default_path: Path | None = None
        self.last_result: dict[str, Any] | None = None

        if self.nbest_lm:
            self._get_lm(self.lm_path)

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

    @property
    def lm(self) -> CompactBigramLM | ModifiedKneserNeyLM | None:
        """Return the cached Ear LM instance (ModifiedKneserNeyLM or CompactBigramLM) if loaded."""
        return getattr(self, "_lm", None)

    def _resolve_lm_path(
        self,
        lm_path: str | Path | None = None,
        *,
        prefer_kn3: bool = True,
    ) -> Path:
        eff_path = lm_path if lm_path is not None else getattr(self, "lm_path", None)
        meta = getattr(self, "meta", None) or {}
        lm_filename = str(meta.get("lm_file") or DEFAULT_LM_FILENAME)
        models_dir = getattr(self, "models_dir", None)
        if models_dir is None:
            model_path = getattr(self, "model_path", None)
            if model_path is not None:
                models_dir = Path(model_path).parent
        return resolve_ear_lm_path(
            eff_path,
            models_dir=models_dir,
            lm_filename=lm_filename,
            prefer_kn3=prefer_kn3,
        )

    def _get_lm(self, lm_path: str | Path | None = None) -> tuple[CompactBigramLM | ModifiedKneserNeyLM, Path]:
        cache: dict[Path, CompactBigramLM | ModifiedKneserNeyLM] | None = getattr(self, "_lm_cache", None)
        if cache is None:
            cache = {}
            self._lm_cache = cache

        eff_path = lm_path if lm_path is not None else getattr(self, "lm_path", None)
        if eff_path is None:
            cached_default: Path | None = getattr(self, "_lm_default_path", None)
            if cached_default is not None and cached_default in cache:
                lm = cache[cached_default]
                self._lm = lm
                return lm, cached_default
            resolved = self._resolve_lm_path(None).resolve()
            lm = cache.get(resolved)
            if lm is None:
                lm = load_ear_lm(resolved)
                cache[resolved] = lm
            self._lm_default_path = resolved
            self._lm = lm
            return lm, resolved

        resolved = self._resolve_lm_path(eff_path).resolve()
        lm = cache.get(resolved)
        if lm is None:
            lm = load_ear_lm(resolved)
            cache[resolved] = lm
        self._lm = lm
        return lm, resolved

    def reset_caches(self):
        import numpy as np

        defaults = EarConfig().cache_shapes()
        shapes = {**defaults, **(self.meta.get("cache_shapes") or {})}
        return {k: np.zeros(tuple(shapes[k]), dtype=np.float32) for k in self._cache_names}

    def _decode_log_probs_impl(
        self,
        log_probs: Sequence[Sequence[float]],
        *,
        eff_beam: int,
        use_nbest_lm: bool,
        eff_lm_weight: float,
        eff_word_bonus: float,
        eff_char_backoff_weight: float,
        lm_pair: tuple[CompactBigramLM | ModifiedKneserNeyLM, Path] | None,
        return_details: bool,
    ) -> str | dict[str, Any]:
        rows = log_probs.tolist() if hasattr(log_probs, "tolist") else list(log_probs)
        meta = getattr(self, "meta", None) or {}
        pieces = getattr(self, "pieces", meta.get("pieces", ["<blank>"]))
        blank_id = int(getattr(self, "blank_id", meta.get("blank_id", 0)))
        lm_obj = lm_pair[0] if lm_pair is not None else None
        resolved_lm_path = lm_pair[1] if lm_pair is not None else None
        lm_kind = _ear_lm_type(lm_obj) if use_nbest_lm else "none"

        if not rows or eff_beam <= 0:
            result: dict[str, Any] = {
                "text": "",
                "beam_size": eff_beam,
                "lm_rescored": False,
                "lm_type": lm_kind,
                "lm_weight": eff_lm_weight if use_nbest_lm else 0.0,
                "word_bonus": eff_word_bonus if use_nbest_lm else 0.0,
                "lm_path": str(resolved_lm_path) if resolved_lm_path is not None else None,
                "nbest": [],
            }
            self.last_result = result
            return result if return_details else ""

        if use_nbest_lm:
            # Strict two-pass N-best rescoring (EXP-EAR-006 / EXP-EAR-011):
            # 1) Acoustic-only CTC prefix beam search with lm=None (zero step-level shallow fusion).
            # 2) Millisecond N-best rescoring via KN3 ModifiedKneserNeyLM or CompactBigramLM.
            nbest = ctc_prefix_beam_with_lm(
                rows,
                pieces,
                blank_id=blank_id,
                beam_size=eff_beam,
                lm=None,
                lm_weight=0.0,
                word_bonus=0.0,
                return_nbest=True,
            )
            pairs = [(str(h["text"]), float(h["acoustic_score"])) for h in nbest]
            if not pairs:
                ranked = []
            elif isinstance(lm_obj, ModifiedKneserNeyLM):
                ranked = rescore_ctc_nbest_with_kn_lm(
                    pairs,
                    lm_obj,
                    lm_weight=eff_lm_weight,
                    word_bonus=eff_word_bonus,
                    char_backoff_weight=eff_char_backoff_weight,
                )
            else:
                ranked = rescore_ctc_beam_hypotheses(
                    pairs,
                    lm_obj,
                    lm_weight=eff_lm_weight,
                    word_bonus=eff_word_bonus,
                )
            text = ranked[0]["text"] if ranked else ""
            result = {
                "text": text,
                "beam_size": eff_beam,
                "lm_rescored": True,
                "lm_type": lm_kind,
                "lm_weight": eff_lm_weight,
                "word_bonus": eff_word_bonus,
                "lm_path": str(resolved_lm_path) if resolved_lm_path is not None else None,
                "nbest": ranked,
            }
            self.last_result = result
            return result if return_details else text

        if eff_beam > 1:
            text = ctc_prefix_beam_decode(rows, pieces, beam_size=eff_beam, blank_id=blank_id)
        else:
            ids = [max(range(len(r)), key=lambda i: r[i]) for r in rows if r]
            text = ctc_greedy_decode(ids, pieces, blank_id=blank_id)

        result = {
            "text": text,
            "beam_size": eff_beam,
            "lm_rescored": False,
            "lm_type": "none",
            "lm_weight": 0.0,
            "word_bonus": 0.0,
            "lm_path": None,
            "nbest": [],
        }
        self.last_result = result
        return result if return_details else text

    def decode_log_probs(
        self,
        log_probs: Sequence[Sequence[float]],
        *,
        beam_size: int | None = None,
        nbest_lm: bool | None = None,
        lm_path: str | Path | None = None,
        lm_weight: float | None = None,
        word_bonus: float | None = None,
        char_backoff_weight: float | None = None,
        return_details: bool = False,
    ) -> str | dict[str, Any]:
        """Decode [T, V] CTC log-probs with pure Beam-K/greedy or opt-in N-best KN3/bigram LM rescoring."""
        meta = getattr(self, "meta", None) or {}
        default_beam = int(getattr(self, "beam_size_default", meta.get("beam_size_default", 8)))
        eff_beam = int(default_beam if beam_size is None else beam_size)
        use_nbest_lm = bool(getattr(self, "nbest_lm", False) if nbest_lm is None else nbest_lm)
        eff_lm_weight = _validate_finite_float(
            "lm_weight", getattr(self, "lm_weight", DEFAULT_LM_WEIGHT) if lm_weight is None else lm_weight
        )
        eff_word_bonus = _validate_finite_float(
            "word_bonus", getattr(self, "word_bonus", DEFAULT_WORD_BONUS) if word_bonus is None else word_bonus
        )
        raw_cbw = getattr(self, "char_backoff_weight", None) if char_backoff_weight is None else char_backoff_weight
        eff_char_backoff_weight = 0.0 if raw_cbw is None else _validate_finite_float("char_backoff_weight", raw_cbw)
        lm_pair = self._get_lm(lm_path) if use_nbest_lm else None
        return self._decode_log_probs_impl(
            log_probs,
            eff_beam=eff_beam,
            use_nbest_lm=use_nbest_lm,
            eff_lm_weight=eff_lm_weight,
            eff_word_bonus=eff_word_bonus,
            eff_char_backoff_weight=eff_char_backoff_weight,
            lm_pair=lm_pair,
            return_details=return_details,
        )

    def transcribe(
        self,
        audio,
        sample_rate: int = SR,
        beam_size: int | None = None,
        nbest_lm: bool | None = None,
        lm_path: str | Path | None = None,
        lm_weight: float | None = None,
        word_bonus: float | None = None,
        char_backoff_weight: float | None = None,
        return_details: bool = False,
    ) -> str | dict[str, Any]:
        import numpy as np

        meta = getattr(self, "meta", None) or {}
        default_beam = int(getattr(self, "beam_size_default", meta.get("beam_size_default", 8)))
        eff_beam = int(default_beam if beam_size is None else beam_size)
        use_nbest_lm = bool(getattr(self, "nbest_lm", False) if nbest_lm is None else nbest_lm)
        eff_lm_weight = _validate_finite_float(
            "lm_weight", getattr(self, "lm_weight", DEFAULT_LM_WEIGHT) if lm_weight is None else lm_weight
        )
        eff_word_bonus = _validate_finite_float(
            "word_bonus", getattr(self, "word_bonus", DEFAULT_WORD_BONUS) if word_bonus is None else word_bonus
        )
        raw_cbw = getattr(self, "char_backoff_weight", None) if char_backoff_weight is None else char_backoff_weight
        eff_char_backoff_weight = 0.0 if raw_cbw is None else _validate_finite_float("char_backoff_weight", raw_cbw)
        lm_pair = self._get_lm(lm_path) if use_nbest_lm else None
        lm_obj = lm_pair[0] if lm_pair is not None else None
        resolved_lm_path = lm_pair[1] if lm_pair is not None else None
        lm_kind = _ear_lm_type(lm_obj) if use_nbest_lm else "none"

        samples, sr = _decode_audio_input(audio)
        if isinstance(audio, (list, tuple)) or hasattr(audio, "__array__"):
            sr = sample_rate
        if not samples:
            empty_res: dict[str, Any] = {
                "text": "",
                "beam_size": eff_beam,
                "lm_rescored": False,
                "lm_type": lm_kind,
                "lm_weight": eff_lm_weight if use_nbest_lm else 0.0,
                "word_bonus": eff_word_bonus if use_nbest_lm else 0.0,
                "lm_path": str(resolved_lm_path) if resolved_lm_path is not None else None,
                "nbest": [],
            }
            self.last_result = empty_res
            return empty_res if return_details else ""
        pcm16 = resample_fir(samples, sr, SR) if sr != SR else samples
        frames, _ = extract_log_mel(pcm16)
        if not frames:
            empty_res = {
                "text": "",
                "beam_size": eff_beam,
                "lm_rescored": False,
                "lm_type": lm_kind,
                "lm_weight": eff_lm_weight if use_nbest_lm else 0.0,
                "word_bonus": eff_word_bonus if use_nbest_lm else 0.0,
                "lm_path": str(resolved_lm_path) if resolved_lm_path is not None else None,
                "nbest": [],
            }
            self.last_result = empty_res
            return empty_res if return_details else ""
        mel = np.asarray(frames, dtype=np.float32)
        log_floor = math.log(LOG_FLOOR)
        if (m_mean := meta.get("mel_mean")) and (m_inv := meta.get("mel_inv_std")):
            mean_v = np.asarray(m_mean, dtype=np.float32)
            inv_v = np.asarray(m_inv, dtype=np.float32)
            mel = (mel - mean_v[None, :]) * inv_v[None, :]
            pad_vec = ((log_floor - mean_v) * inv_v).astype(np.float32)
        else:
            pad_vec = np.full((mel.shape[1],), log_floor, dtype=np.float32)
        chunk_frames = int(meta.get("chunk_mel_frames", 32))
        caches = self.reset_caches()
        ids: list[int] = []
        lp_rows: list[list[float]] = []
        raw_len = len(mel)
        out_index = {name: idx for idx, name in enumerate(getattr(self, "_output_names", ()))}
        collect_lp = eff_beam > 1 or use_nbest_lm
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
            if collect_lp:
                lp_rows.extend(log_probs.tolist())
            else:
                ids.extend(int(x) for x in np.argmax(log_probs, axis=-1).tolist())
        keep = max(raw_len // 8, 1)
        blank_id = int(getattr(self, "blank_id", meta.get("blank_id", 0)))
        if not collect_lp:
            text = ctc_greedy_decode(ids[:keep], self.pieces, blank_id=blank_id) if eff_beam == 1 else ""
            res: dict[str, Any] = {
                "text": text,
                "beam_size": eff_beam,
                "lm_rescored": False,
                "lm_type": "none",
                "lm_weight": 0.0,
                "word_bonus": 0.0,
                "lm_path": None,
                "nbest": [],
            }
            self.last_result = res
            return res if return_details else text
        return self._decode_log_probs_impl(
            lp_rows[:keep],
            eff_beam=eff_beam,
            use_nbest_lm=use_nbest_lm,
            eff_lm_weight=eff_lm_weight,
            eff_word_bonus=eff_word_bonus,
            eff_char_backoff_weight=eff_char_backoff_weight,
            lm_pair=lm_pair,
            return_details=return_details,
        )

    def transcribe_with_details(
        self,
        audio,
        sample_rate: int = SR,
        beam_size: int | None = None,
        nbest_lm: bool | None = None,
        lm_path: str | Path | None = None,
        lm_weight: float | None = None,
        word_bonus: float | None = None,
        char_backoff_weight: float | None = None,
    ) -> dict[str, Any]:
        """Transcribe audio and return structured metadata including lm_rescored, lm_type, lm_weight, and word_bonus."""
        res = self.transcribe(
            audio,
            sample_rate=sample_rate,
            beam_size=beam_size,
            nbest_lm=nbest_lm,
            lm_path=lm_path,
            lm_weight=lm_weight,
            word_bonus=word_bonus,
            char_backoff_weight=char_backoff_weight,
            return_details=True,
        )
        assert isinstance(res, dict)
        return res


__all__ = [
    "CompactBigramLM",
    "DEFAULT_KN3_LM_FILENAME",
    "DEFAULT_KN3_LM_WEIGHT",
    "DEFAULT_KN3_WORD_BONUS",
    "DEFAULT_LM_FILENAME",
    "DEFAULT_LM_WEIGHT",
    "DEFAULT_WORD_BONUS",
    "EarONNX",
    "ModifiedKneserNeyLM",
    "load_ear_lm",
    "resolve_ear_lm_path",
]
