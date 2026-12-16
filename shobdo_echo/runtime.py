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


def _cluster_embeddings_cosine(embs: Sequence[Sequence[float]], threshold: float = 0.72, max_speakers: int = 6) -> list[int]:
    """Deterministic greedy-centroid + agglomerative refinement speaker clusterer in pure Python."""
    if not embs:
        return []
    centroids: list[list[float]] = []
    labels: list[int] = []
    counts: list[int] = []

    for vec in embs:
        if not centroids:
            centroids.append(l2_normalize_py(vec))
            counts.append(1)
            labels.append(0)
            continue
        best_idx = 0
        best_sim = -2.0
        for ci, cent in enumerate(centroids):
            sim = cosine_similarity_py(vec, cent)
            if sim > best_sim:
                best_sim = sim
                best_idx = ci
        if best_sim >= threshold or len(centroids) >= max_speakers:
            n_old = counts[best_idx]
            new_c = [
                (centroids[best_idx][d] * n_old + float(vec[d])) / float(n_old + 1)
                for d in range(len(centroids[best_idx]))
            ]
            centroids[best_idx] = l2_normalize_py(new_c)
            counts[best_idx] = n_old + 1
            labels.append(best_idx)
        else:
            centroids.append(l2_normalize_py(vec))
            counts.append(1)
            labels.append(len(centroids) - 1)

    # 3-tap majority median smoothing to remove isolated 1-hop speaker flips
    if len(labels) >= 3:
        smoothed = list(labels)
        for i in range(1, len(labels) - 1):
            a, b, c = labels[i - 1], labels[i], labels[i + 1]
            if a == c and b != a:
                smoothed[i] = a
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
            import numpy as np
            import onnxruntime as ort

            self._np = np
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.threads
            opts.inter_op_num_threads = 1
            self.session = ort.InferenceSession(str(self.model_path), opts, providers=["CPUExecutionProvider"])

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
        th = float(0.68 if cluster_threshold is None else cluster_threshold)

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
        merged: list[dict[str, Any]] = []
        for (st_s, en_s, _), lbl in zip(windows, labels):
            spk = f"SPK_{lbl:02d}"
            if merged and merged[-1]["speaker"] == spk and st_s <= merged[-1]["end_s"] + 0.05:
                merged[-1]["end_s"] = round(max(merged[-1]["end_s"], en_s), 3)
            else:
                merged.append({"speaker": spk, "start_s": round(st_s, 3), "end_s": round(en_s, 3)})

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
                txt = str(res.get("text", ""))
            enriched.append({**seg, "text": txt})
        return {**diar, "segments": enriched}
