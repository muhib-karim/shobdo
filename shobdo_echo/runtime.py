"""1-Thread ONNX Runtime & Pure-Python Diarization/Verification Wrapper (`EchoONNX`)."""

from __future__ import annotations

from collections.abc import Sequence
import json
import math
from pathlib import Path
from typing import Any

from shobdo_ear.frontend import extract_log_mel, resample_fir
from shobdo_echo.config import (
    DEFAULT_ECHO_MRL_DIM,
    EchoConfig,
    cosine_similarity_py,
    l2_normalize_py,
)


def _extract_echo_mels_40(samples: Sequence[float], cfg: EchoConfig) -> list[list[float]]:
    """Compute centered 40-bin log-mel features cleanly via grouping 80-bin HTK mel bins."""
    if cfg.n_mels == 40 and cfg.sample_rate == 16000 and cfg.n_fft == 512 and cfg.hop_length == 160 and cfg.win_length == 400:
        try:
            from shobdo._core import fast_log_mel_40_centered

            fast = fast_log_mel_40_centered(samples)
            if fast is not None:
                return fast.tolist()
        except Exception:
            pass
    mel80, _ = extract_log_mel(samples)
    if not mel80:
        return []
    out: list[list[float]] = []
    step = max(1, len(mel80[0]) // cfg.n_mels)
    for row in mel80:
        r40 = [
            0.5 * (row[2 * i] + row[2 * i + 1]) if (step >= 2 and 2 * i + 1 < len(row)) else row[min(i, len(row) - 1)]
            for i in range(cfg.n_mels)
        ]
        out.append(r40)
    # Utterance-level CMVN (zero-mean per frequency bin for channel invariance)
    t_len = len(out)
    means = [sum(out[t][b] for t in range(t_len)) / float(t_len) for b in range(cfg.n_mels)]
    return [[out[t][b] - means[b] for b in range(cfg.n_mels)] for t in range(t_len)]


def _cluster_embeddings_cosine(embs: Sequence[Sequence[float]], threshold: float = 0.46, max_speakers: int = 6) -> list[int]:
    """Deterministic anti-chaining spherical K-means speaker clusterer with transition pruning."""
    if not embs:
        return []
    vecs = [l2_normalize_py(v) for v in embs]
    n = len(vecs)
    if n <= 2 or max_speakers <= 1:
        return [0] * n
    dim = len(vecs[0])

    # Prune lowest-continuity boundary windows before fitting speaker centroids so transitions cannot chain speakers.
    if n >= 6:
        scores = []
        for i in range(n):
            adj = []
            if i > 0:
                adj.append(cosine_similarity_py(vecs[i], vecs[i - 1]))
            if i + 1 < n:
                adj.append(cosine_similarity_py(vecs[i], vecs[i + 1]))
            scores.append((min(adj), i))
        k_keep = max(4, int(round(n * 0.78)))
        core = [vecs[idx] for _, idx in sorted(scores, reverse=True)[:k_keep]]
    else:
        core = vecs

    def _fit_k(pts: list[list[float]], k: int) -> tuple[list[list[float]], list[int], float, float]:
        if k == 1:
            c = l2_normalize_py([sum(p[d] for p in pts) for d in range(dim)])
            return [c], [0] * len(pts), sum(cosine_similarity_py(p, c) for p in pts) / float(len(pts)), -1.0
        mu = l2_normalize_py([sum(p[d] for p in pts) for d in range(dim)])
        seeds = [min(range(len(pts)), key=lambda idx: cosine_similarity_py(pts[idx], mu))]
        for _ in range(1, k):
            seeds.append(min(range(len(pts)), key=lambda idx: max(cosine_similarity_py(pts[idx], pts[s]) for s in seeds)))
        cents = [list(pts[s]) for s in seeds]
        assign = [0] * len(pts)
        for it in range(15):
            new_a = [max(range(k), key=lambda ci: cosine_similarity_py(p, cents[ci])) for p in pts]
            if it > 0 and new_a == assign:
                break
            assign = new_a
            cents = [
                l2_normalize_py([sum(pts[idx][d] for idx, a in enumerate(assign) if a == ci) for d in range(dim)])
                if any(a == ci for a in assign) else cents[ci]
                for ci in range(k)
            ]
        sc = sum(cosine_similarity_py(pts[idx], cents[assign[idx]]) for idx in range(len(pts))) / float(len(pts))
        max_cc = max(cosine_similarity_py(cents[i], cents[j]) for i in range(k) for j in range(i + 1, k))
        return cents, assign, sc, max_cc

    best_cents, _, best_score, _ = _fit_k(core, 1)
    for k in range(2, min(int(max_speakers), len(core) // 2) + 1):
        cents, assign, sk, max_cc = _fit_k(core, k)
        if min(sum(1 for a in assign if a == ci) for ci in range(k)) < 2:
            continue
        disp_prev = max(1e-6, 1.0 - best_score)
        rel_gain = (sk - best_score) / disp_prev
        min_rel = 0.34 if k == 2 else 0.24
        if max_cc <= float(threshold) + 0.04 and rel_gain >= min_rel:
            best_cents, best_score = cents, sk
        else:
            break

    raw = [max(range(len(best_cents)), key=lambda ci: cosine_similarity_py(v, best_cents[ci])) for v in vecs]
    ordered: dict[int, int] = {}
    labels = [ordered.setdefault(r, len(ordered)) for r in raw]
    if n >= 3:
        smoothed = list(labels)
        for i in range(1, n - 1):
            if smoothed[i - 1] == smoothed[i + 1] and smoothed[i] != smoothed[i - 1]:
                smoothed[i] = smoothed[i - 1]
        labels = smoothed
    return labels


class EchoONNX:
    """Bangla Speaker Verification & Multi-Speaker Diarization (`<6.5 MB` INT8 + zero-dep fallback)."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        threads: int = 1,
        config: EchoConfig | None = None,
        fallback_mode: bool | None = None,
        default_threshold: float = 0.55,
    ) -> None:
        self.threads = max(1, int(threads))
        self.meta: dict[str, Any] = {}
        self.session: Any = None
        self._np: Any = None
        self.model_path: Path | None = None
        self.default_threshold = float(default_threshold)
        self.diarization_threshold = 0.46

        resolved: Path | None = None
        if model_path is not None:
            rp = Path(model_path)
            resolved = (rp / "shobdo-echo-v1-int8.onnx") if rp.is_dir() else rp

        if fallback_mode is True or model_path is None:
            self.fallback_mode = True
        elif fallback_mode is False:
            if resolved is None or not resolved.is_file():
                raise FileNotFoundError(f"Shobdo Echo ONNX model not found: {resolved}")
            self.fallback_mode = False
        else:
            self.fallback_mode = not (resolved is not None and resolved.is_file())

        if not self.fallback_mode and resolved is not None:
            self.model_path = resolved
            for cand in (resolved.parent / "shobdo-echo-meta.json", resolved.with_suffix(".json")):
                if cand.is_file():
                    self.meta = json.loads(cand.read_text(encoding="utf-8"))
                    if "recommended_threshold" in self.meta:
                        self.default_threshold = float(self.meta["recommended_threshold"])
                    if "diarization_threshold" in self.meta:
                        self.diarization_threshold = float(self.meta["diarization_threshold"])
                    break

        if config is not None:
            self.config = config
        else:
            cfg_meta = self.meta.get("config") if isinstance(self.meta.get("config"), dict) else {}
            valid_keys = {
                "sample_rate", "n_mels", "win_length", "hop_length", "n_fft",
                "channels", "se_bottleneck", "d_model", "window_sec", "hop_sec", "dropout",
            }
            filt = {k: cfg_meta[k] for k in valid_keys if k in cfg_meta}
            self.config = EchoConfig(**filt) if filt else EchoConfig()

        if not self.fallback_mode:
            try:
                import numpy as np
                from shobdo._core import create_ort_session

                self._np = np
                self.session = create_ort_session(self.model_path, self.threads)
            except ImportError:
                if fallback_mode is False:
                    raise
                self.fallback_mode = True
                self.session = None
                self._np = None

    def _prep_audio(self, pcm_samples: Sequence[float], sample_rate: int | None) -> list[float]:
        sr = int(sample_rate or self.config.sample_rate)
        raw = [float(x) if math.isfinite(float(x)) else 0.0 for x in pcm_samples]
        if sr != self.config.sample_rate:
            raw = resample_fir(raw, sr, self.config.sample_rate)
        return raw

    def _embed_fallback(self, mels: Sequence[Sequence[float]], dim: int) -> list[float]:
        d_full = self.config.d_model
        vec = [0.0] * d_full
        if not mels:
            vec[0] = 1.0
            return l2_normalize_py(vec, dim=dim)
        nb = len(mels[0])
        # Deterministic spectral-formant & delta stats embedding projected into d_model
        for b in range(nb):
            vals = [row[b] for row in mels]
            mu = sum(vals) / float(len(vals))
            sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / float(len(vals)))
            vec[(b * 3) % d_full] += mu
            vec[(b * 5 + 17) % d_full] += sd
        for t in range(1, len(mels)):
            for b in range(0, nb, 2):
                vec[(b * 7 + 41) % d_full] += (mels[t][b] - mels[t - 1][b]) * 0.25
        return l2_normalize_py(vec, dim=dim)

    def embed_audio(
        self,
        pcm_samples: Sequence[float],
        *,
        sample_rate: int | None = None,
        dim: int = DEFAULT_ECHO_MRL_DIM,
    ) -> list[float]:
        """Extract MRL (`64/128/192-d`) L2-normalized speaker embedding."""
        if dim not in self.config.mrl_dims:
            raise ValueError(f"Unsupported Echo MRL dim {dim!r}; expected one of {self.config.mrl_dims}")
        wav = self._prep_audio(pcm_samples, sample_rate)
        mels = _extract_echo_mels_40(wav, self.config)
        if not mels:
            return [1.0] + [0.0] * (dim - 1)
        if self.fallback_mode:
            return self._embed_fallback(mels, dim=dim)
        np = self._np
        arr = np.asarray([mels], dtype=np.float32)
        emb = self.session.run(None, {"log_mel": arr})[0][0].tolist()
        return l2_normalize_py(emb, dim=dim)

    def verify(
        self,
        pcm_a: Sequence[float],
        pcm_b: Sequence[float],
        *,
        sample_rate: int | None = None,
        dim: int = DEFAULT_ECHO_MRL_DIM,
        threshold: float | None = None,
    ) -> dict[str, Any]:
        """Verify whether two speech segments belong to the same Bangla speaker."""
        th = float(self.default_threshold if threshold is None else threshold)
        ea = self.embed_audio(pcm_a, sample_rate=sample_rate, dim=dim)
        eb = self.embed_audio(pcm_b, sample_rate=sample_rate, dim=dim)
        sim = cosine_similarity_py(ea, eb)
        return {
            "same_speaker": bool(sim >= th),
            "cosine_similarity": round(sim, 6),
            "threshold": round(th, 4),
            "dim": int(dim),
            "fallback_mode": self.fallback_mode,
        }

    def diarize_audio(
        self,
        pcm_samples: Sequence[float],
        *,
        sample_rate: int | None = None,
        dim: int = DEFAULT_ECHO_MRL_DIM,
        cluster_threshold: float | None = None,
        max_speakers: int = 6,
    ) -> dict[str, Any]:
        """Segment multi-speaker audio into timestamped speaker turns (`segments`)."""
        wav = self._prep_audio(pcm_samples, sample_rate)
        sr = self.config.sample_rate
        dur = len(wav) / float(sr)
        if dur < 0.4:
            return {"duration_s": round(dur, 3), "num_speakers": 0, "segments": [], "fallback_mode": self.fallback_mode}

        win_n = max(int(self.config.window_sec * sr), 8000)
        hop_n = max(int(self.config.hop_sec * sr), 4000)
        th = float(self.diarization_threshold if cluster_threshold is None else cluster_threshold)

        windows: list[tuple[float, float, list[float]]] = []
        pos = 0
        while pos < len(wav):
            end = min(len(wav), pos + win_n)
            seg = wav[pos:end]
            if len(seg) < 4800 and windows:
                break
            emb = self.embed_audio(seg, sample_rate=sr, dim=dim)
            windows.append((pos / float(sr), end / float(sr), emb))
            if end == len(wav):
                break
            pos += hop_n

        if not windows:
            return {"duration_s": round(dur, 3), "num_speakers": 1, "segments": [{"speaker": "SPK_00", "start_s": 0.0, "end_s": round(dur, 3)}], "fallback_mode": self.fallback_mode}

        labels = _cluster_embeddings_cosine([w[2] for w in windows], threshold=th, max_speakers=max_speakers)
        mids = [0.5 * (st + en) for st, en, _ in windows]
        merged: list[dict[str, Any]] = []
        for idx_w, lbl in enumerate(labels):
            own_st = 0.0 if idx_w == 0 else 0.5 * (mids[idx_w - 1] + mids[idx_w])
            own_en = dur if idx_w == len(windows) - 1 else 0.5 * (mids[idx_w] + mids[idx_w + 1])
            spk = f"SPK_{lbl:02d}"
            if merged and merged[-1]["speaker"] == spk:
                merged[-1]["end_s"] = round(own_en, 3)
            else:
                merged.append({"speaker": spk, "start_s": round(own_st, 3), "end_s": round(own_en, 3)})

        unique_spk = sorted({s["speaker"] for s in merged})
        return {
            "duration_s": round(dur, 3),
            "num_speakers": len(unique_spk),
            "speakers": unique_spk,
            "segments": merged,
            "fallback_mode": self.fallback_mode,
        }

    def diarize_and_transcribe(
        self,
        pcm_samples: Sequence[float],
        *,
        ear_runtime: Any = None,
        sample_rate: int | None = None,
    ) -> dict[str, Any]:
        """Compose speaker diarization turns with optional EarONNX Bengali transcription."""
        wav = self._prep_audio(pcm_samples, sample_rate)
        diar = self.diarize_audio(wav, sample_rate=self.config.sample_rate)
        sr = self.config.sample_rate
        enriched = []
        for seg in diar["segments"]:
            s_idx = int(max(0, round(seg["start_s"] * sr)))
            e_idx = int(min(len(wav), round(seg["end_s"] * sr)))
            txt = ""
            if ear_runtime is not None and e_idx > s_idx:
                res = ear_runtime.transcribe(wav[s_idx:e_idx])
                txt = str(res.get("text", "") if isinstance(res, dict) else res)
            enriched.append({**seg, "text": txt})
        return {**diar, "segments": enriched}
