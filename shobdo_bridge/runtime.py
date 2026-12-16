"""1-Thread ONNX Runtime & Pure-Python Tri-Modal Retrieval Wrapper (`BridgeONNX`)."""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from shobdo_bridge.config import (
    DEFAULT_BRIDGE_DIM,
    BridgeConfig,
    cosine_similarity_py,
    encode_bridge_text,
    l2_normalize_py,
    pack_binary_code_py,
)
from shobdo_ear.frontend import extract_log_mel, resample_fir


class BridgeONNX:
    """Unified Bangla Tri-Modal Audio + Document/Scene Image + Text Embedding Space (`<15 MB` INT8)."""

    def __init__(
        self,
        models_dir: str | Path | None = None,
        *,
        threads: int = 1,
        config: BridgeConfig | None = None,
        fallback_mode: bool | None = None,
    ) -> None:
        self.threads = max(1, int(threads))
        self.meta: dict[str, Any] = {}
        self.sessions: dict[str, Any] = {}
        self._np: Any = None
        self.models_dir: Path | None = Path(models_dir) if models_dir is not None else None

        expected = {
            "audio": "shobdo-bridge-audio-v1-int8.onnx",
            "vision": "shobdo-bridge-vision-v1-int8.onnx",
            "text": "shobdo-bridge-text-v1-int8.onnx",
        }
        has_all = self.models_dir is not None and all((self.models_dir / fn).is_file() for fn in expected.values())

        if fallback_mode is True or models_dir is None:
            self.fallback_mode = True
        elif fallback_mode is False:
            if not has_all:
                raise FileNotFoundError(f"Shobdo Bridge ONNX models missing inside {self.models_dir}")
            self.fallback_mode = False
        else:
            self.fallback_mode = not has_all

        if not self.fallback_mode and self.models_dir is not None:
            mp = self.models_dir / "shobdo-bridge-meta.json"
            if mp.is_file():
                self.meta = json.loads(mp.read_text(encoding="utf-8"))

        if config is not None:
            self.config = config
        else:
            cfg_meta = self.meta.get("config") if isinstance(self.meta.get("config"), dict) else {}
            self.config = BridgeConfig(
                **{k: cfg_meta[k] for k in ("embed_dim", "sample_rate", "n_mels", "vision_height") if k in cfg_meta}
            ) if cfg_meta else BridgeConfig()

        if not self.fallback_mode and self.models_dir is not None:
            try:
                import numpy as np
                from shobdo._core import create_ort_session

                self._np = np
                for t_name, fn in expected.items():
                    self.sessions[t_name] = create_ort_session(self.models_dir / fn, self.threads)
            except ImportError:
                if fallback_mode is False:
                    raise
                self.fallback_mode = True
                self.sessions.clear()
                self._np = None

    def _fallback_vec(self, payload_key: str, dim: int) -> list[float]:
        d_full = self.config.embed_dim
        vec = [0.0] * d_full
        for tok in payload_key.lower().split():
            h = hashlib.sha256(tok.encode("utf-8")).digest()
            for j in range(0, len(h), 2):
                idx = ((h[j] << 8) | h[j + 1]) % d_full
                vec[idx] += 1.0 if (h[j] & 1) == 0 else -1.0
        if not any(vec):
            vec[0] = 1.0
        return l2_normalize_py(vec, dim=dim)

    def _check_dim(self, dim: int) -> int:
        if int(dim) not in self.config.mrl_dims:
            raise ValueError(f"Unsupported Bridge MRL dim {dim!r}; expected one of {self.config.mrl_dims}")
        return int(dim)

    def encode_text(self, texts: Sequence[str], *, dim: int = DEFAULT_BRIDGE_DIM) -> list[list[float]]:
        d = self._check_dim(dim)
        if not texts:
            return []
        if self.fallback_mode:
            return [self._fallback_vec(t, d) for t in texts]
        np = self._np
        bids, ngids, masks = [], [], []
        for t in texts:
            b, ng, m = encode_bridge_text(t, self.config)
            bids.append(b)
            ngids.append(ng)
            masks.append(m)
        out = self.sessions["text"].run(
            None,
            {
                "input_ids": np.asarray(bids, dtype=np.int64),
                "ngram_ids": np.asarray(ngids, dtype=np.int64),
                "attention_mask": np.asarray(masks, dtype=np.int64),
            },
        )[0]
        return [l2_normalize_py(row.tolist(), dim=d) for row in out]

    def encode_audio(
        self,
        clips: Sequence[Sequence[float]],
        *,
        sample_rate: int | None = None,
        dim: int = DEFAULT_BRIDGE_DIM,
    ) -> list[list[float]]:
        d = self._check_dim(dim)
        if not clips:
            return []
        sr = int(sample_rate or self.config.sample_rate)
        from shobdo._core import fast_log_mel_40_centered, fast_resample_fir

        res: list[list[float]] = []
        for wav in clips:
            raw = [float(x) if math.isfinite(float(x)) else 0.0 for x in wav]
            if sr != self.config.sample_rate:
                fast_r = fast_resample_fir(raw, sr, self.config.sample_rate)
                raw = fast_r if fast_r is not None else resample_fir(raw, sr, self.config.sample_rate)
            if self.fallback_mode:
                mel80, _ = extract_log_mel(raw)
                if not mel80:
                    res.append(self._fallback_vec(f"audio_len:{len(raw) // 1600}", d))
                    continue
                res.append(self._fallback_vec(f"audio_len:{len(raw) // 1600}", d))
                continue
            np = self._np
            m40_np = fast_log_mel_40_centered(raw) if self.config.n_mels == 40 else None
            if m40_np is not None:
                if m40_np.shape[0] == 0:
                    res.append(self._fallback_vec(f"audio_len:{len(raw) // 1600}", d))
                    continue
                inp = m40_np[None, :, :]
            else:
                mel80, _ = extract_log_mel(raw)
                if not mel80:
                    res.append(self._fallback_vec(f"audio_len:{len(raw) // 1600}", d))
                    continue
                m40 = [[0.5 * (row[2 * i] + row[2 * i + 1]) for i in range(self.config.n_mels)] for row in mel80]
                t_len = len(m40)
                means = [sum(m40[t][b] for t in range(t_len)) / float(t_len) for b in range(self.config.n_mels)]
                centered = [[m40[t][b] - means[b] for b in range(self.config.n_mels)] for t in range(t_len)]
                inp = np.asarray([centered], dtype=np.float32)
            out = self.sessions["audio"].run(None, {"log_mel": inp})[0][0]
            res.append(l2_normalize_py(out.tolist(), dim=d))
        return res

    def encode_image(
        self,
        images: Sequence[Any],
        *,
        dim: int = DEFAULT_BRIDGE_DIM,
    ) -> list[list[float]]:
        """Encode PIL Images or `[H, W]` float matrices normalized to `[0, 1]` -> `[N, dim]`."""
        d = self._check_dim(dim)
        if not images:
            return []
        if self.fallback_mode:
            return [self._fallback_vec(f"vision_item_{i}", d) for i in range(len(images))]
        np = self._np
        res: list[list[float]] = []
        for im in images:
            if hasattr(im, "convert"):
                g = im.convert("L")
                w = max(24, min(self.config.vision_max_w, int(round(g.width * (self.config.vision_height / max(g.height, 1))))))
                w = ((w + 7) // 8) * 8
                g = g.resize((w, self.config.vision_height))
                arr = (np.asarray(g, dtype=np.float32) / 255.0 - 0.5) / 0.5
            else:
                arr = np.asarray(im, dtype=np.float32)
                if arr.ndim == 3:
                    arr = arr.mean(axis=-1)
            ten = arr[None, None, :, :].astype(np.float32)
            out = self.sessions["vision"].run(None, {"image": ten})[0][0]
            res.append(l2_normalize_py(out.tolist(), dim=d))
        return res

    def cross_modal_search(
        self,
        query_vec: Sequence[float],
        corpus_vecs: Sequence[Sequence[float]],
        *,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        k = max(1, int(top_k))
        if corpus_vecs:
            try:
                from shobdo._core import cosine_topk_fast

                res = cosine_topk_fast(query_vec, corpus_vecs, top_k=k)
                if res is not None:
                    idxs, scs = res
                    return [{"index": int(i), "score": round(float(s), 6)} for i, s in zip(idxs.tolist(), scs.tolist())]
            except Exception:
                pass
        scored = [
            {"index": i, "score": round(cosine_similarity_py(query_vec, cv), 6)}
            for i, cv in enumerate(corpus_vecs)
        ]
        scored.sort(key=lambda r: r["score"], reverse=True)
        return scored[:k]

    @staticmethod
    def binarize(vec: Sequence[float]) -> bytes:
        return pack_binary_code_py(vec)
