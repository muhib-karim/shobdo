"""Top-K Sparse Autoencoder (SAE) monosemantic feature discovery & causal steering for Shobdo Sense v2.0."""

from __future__ import annotations
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
import heapq, math, operator, random
from typing import Any

BANGLA_DIALECTS: tuple[str, ...] = ("Barishal", "Chittagong", "Mymensingh", "Noakhali", "Sylhet")
SENSE_CORE_MODES: tuple[str, ...] = ("<bn>", "<dialect>", "<mix>", "<fix>", "<roman>")
DEFAULT_STEERING_ALPHAS: tuple[float, ...] = (-2.0, 0.0, 1.0, 2.0, 3.0)
_MUL, _HAS_SUMPROD = operator.mul, hasattr(math, "sumprod")


def _sumprod(a: Sequence[float], b: Sequence[float]) -> float:
    return float(math.sumprod(a, b)) if _HAS_SUMPROD else float(sum(map(_MUL, a, b)))

def _try_import_numpy() -> Any | None:
    try: import numpy as np; return np
    except ImportError: return None

def _try_import_torch() -> Any | None:
    try: import torch; return torch
    except ImportError: return None


def assert_finite_structure(obj: Any, path: str = "$") -> None:
    """Recursively verify that a JSON-serializable structure contains zero NaN or Inf values."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)): return
    if isinstance(obj, float):
        if not math.isfinite(obj): raise ValueError(f"Non-finite float at {path}: {obj!r}")
        return
    if isinstance(obj, dict):
        for k, v in obj.items(): assert_finite_structure(v, f"{path}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj): assert_finite_structure(v, f"{path}[{i}]")
        return
    raise TypeError(f"Non-JSON type {type(obj).__name__} at {path}")


def _to_2d_list(x: Any) -> list[list[float]]:
    if hasattr(x, "detach") and callable(x.detach): x = x.detach().cpu()
    if hasattr(x, "tolist") and callable(x.tolist): x = x.tolist()
    if not isinstance(x, (list, tuple)) or not x: return []
    return [[float(v) for v in x]] if isinstance(x[0], (int, float)) else [[float(v) for v in r] for r in x]


def _to_1d_list(x: Any) -> list[float]:
    if hasattr(x, "detach") and callable(x.detach): x = x.detach().cpu()
    if hasattr(x, "tolist") and callable(x.tolist): x = x.tolist()
    return [float(v) for v in x]


def vector_cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    a, b = _to_1d_list(vec_a), _to_1d_list(vec_b)
    if len(a) != len(b) or not a: raise ValueError(f"vector_cosine_similarity requires equal nonempty lengths, got {len(a)} and {len(b)}")
    na, nb = math.sqrt(max(_sumprod(a, a), 0.0)), math.sqrt(max(_sumprod(b, b), 0.0))
    return 0.0 if (na <= 1e-12 or nb <= 1e-12) else max(-1.0, min(1.0, float(_sumprod(a, b) / (na * nb))))


def char_ngram_jaccard_and_cosine(text_a: str, text_b: str, n: int = 3) -> dict[str, float]:
    sa, sb = " ".join((text_a or "").strip().split()), " ".join((text_b or "").strip().split())
    if not sa and not sb: return {"char_ngram_cosine": 1.0, "char_ngram_jaccard": 1.0}
    if not sa or not sb: return {"char_ngram_cosine": 0.0, "char_ngram_jaccard": 0.0}
    if sa == sb: return {"char_ngram_cosine": 1.0, "char_ngram_jaccard": 1.0}
    en = max(1, min(int(n), len(sa), len(sb)))
    ca, cb = Counter(sa[i : i + en] for i in range(len(sa) - en + 1)), Counter(sb[i : i + en] for i in range(len(sb) - en + 1))
    if not (keys := set(ca) | set(cb)): return {"char_ngram_cosine": 0.0, "char_ngram_jaccard": 0.0}
    na, nb = math.sqrt(sum(v * v for v in ca.values())), math.sqrt(sum(v * v for v in cb.values()))
    cos = float(sum(ca[k] * cb[k] for k in ca if k in cb) / (na * nb)) if (na > 0.0 and nb > 0.0) else 0.0
    union = sum(max(ca[k], cb[k]) for k in keys)
    jac = float(sum(min(ca[k], cb[k]) for k in keys) / union) if union > 0 else 0.0
    return {"char_ngram_cosine": round(max(0.0, min(1.0, cos)), 6), "char_ngram_jaccard": round(max(0.0, min(1.0, jac)), 6)}


def softmax_probs(logits: Mapping[str, float]) -> dict[str, float]:
    if not logits: return {}
    mv = max(float(v) for v in logits.values())
    exps = {k: math.exp(max(-700.0, min(700.0, float(v) - mv))) for k, v in logits.items()}
    tot = sum(exps.values())
    return {k: 1.0 / len(logits) for k in logits} if tot <= 0.0 else {k: float(v / tot) for k, v in exps.items()}


def _spearman_rank_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2 or n != len(ys): return 0.0
    def _ranks(vals: Sequence[float]) -> list[float]:
        idx, ranks, i = sorted(enumerate(map(float, vals)), key=lambda kv: kv[1]), [0.0] * n, 0
        while i < n:
            j = i
            while j + 1 < n and idx[j + 1][1] == idx[i][1]: j += 1
            ar = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1): ranks[idx[k][0]] = ar
            i = j + 1
        return ranks
    rx, ry = _ranks(xs), _ranks(ys); mx, my = sum(rx) / n, sum(ry) / n
    dx, dy = math.sqrt(sum((a - mx) ** 2 for a in rx)), math.sqrt(sum((b - my) ** 2 for b in ry))
    return 0.0 if (dx <= 1e-12 or dy <= 1e-12) else max(-1.0, min(1.0, float(sum((rx[i] - mx) * (ry[i] - my) for i in range(n)) / (dx * dy))))


def _normalize_vec_py(vec: list[float], rng: random.Random) -> list[float]:
    if (ns := _sumprod(vec, vec)) <= 1e-24:
        vec = [rng.gauss(0.0, 1.0) for _ in range(len(vec))]; ns = _sumprod(vec, vec)
    inv = 1.0 / math.sqrt(max(ns, 1e-24))
    return [v * inv for v in vec]


def _topk_indices_and_values_py(pre: list[float], k: int) -> tuple[list[int], list[float]]:
    pairs = sorted(((pre[j], j) for j in range(len(pre))), reverse=True) if k >= len(pre) else heapq.nlargest(k, ((pre[j], j) for j in range(len(pre))))
    idxs, vals = [], []
    for v, j in pairs:
        if v > 0.0: idxs.append(j); vals.append(v)
    return idxs, vals


class TopKSparseAutoencoder:
    """Overcomplete Top-K Sparse Autoencoder with exact unit-norm decoder columns and dead-latent tracking."""

    def __init__(self, d_in: int, expansion: int = 4, top_k: int = 16, *, n_latents: int | None = None,
                 seed: int = 42, backend: str = "auto", device: str = "auto", dead_steps_threshold: int = 120,
                 aux_k_coeff: float = 1.0 / 32.0) -> None:
        if int(d_in) < 1 or int(expansion) < 1: raise ValueError("d_in and expansion must be >= 1")
        rl = int(n_latents) if n_latents is not None else int(d_in) * int(expansion)
        if rl < 1 or not (1 <= int(top_k) <= rl): raise ValueError(f"Invalid n_latents={rl}, top_k={top_k}")
        if backend not in ("auto", "torch", "numpy", "python"): raise ValueError(f"Unsupported backend {backend!r}")
        self.d_in, self.n_latents, self.expansion = int(d_in), rl, round(rl / float(d_in), 4)
        self.top_k, self.seed, self.dead_steps_threshold, self.aux_k_coeff = int(top_k), int(seed), max(5, int(dead_steps_threshold)), max(0.0, float(aux_k_coeff))
        self._torch = _try_import_torch() if backend in ("auto", "torch") else None
        self._np = _try_import_numpy() if backend in ("auto", "numpy", "torch") else None
        if backend in ("torch", "numpy") and getattr(self, f"_{'torch' if backend == 'torch' else 'np'}") is None:
            raise RuntimeError(f"backend={backend!r} requested but unavailable")
        self.backend = backend if backend != "auto" else ("torch" if self._torch is not None else ("numpy" if self._np is not None else "python"))
        if self.backend == "torch":
            t = self._torch
            self.device = ("cuda" if t.cuda.is_available() else ("mps" if hasattr(t.backends, "mps") and t.backends.mps.is_available() else "cpu")) if device == "auto" else str(device)
        else: self.device = "cpu"
        self._steps_trained, self._resample_events = 0, 0
        self._steps_since_fired, self._train_fire_counts = [0] * rl, [0] * rl
        self._rng = random.Random(self.seed)
        self._init_parameters()

    def _init_parameters(self) -> None:
        es = 1.0 / math.sqrt(float(self.top_k))
        if self.backend == "python":
            rng = random.Random(self.seed)
            self._b_pre, self._b_enc = [0.0] * self.d_in, [0.0] * self.n_latents
            self._dec_cols = [_normalize_vec_py([rng.gauss(0.0, 1.0) for _ in range(self.d_in)], rng) for _ in range(self.n_latents)]
            self._enc_cols = [[v * es for v in col] for col in self._dec_cols]
        elif self.backend == "numpy":
            np = self._np; wd = np.random.default_rng(self.seed).standard_normal((self.d_in, self.n_latents)).astype(np.float64)
            self._w_dec = wd / np.maximum(np.linalg.norm(wd, axis=0, keepdims=True), 1e-12)
            self._w_enc, self._b_pre, self._b_enc = (self._w_dec * es).copy(), np.zeros((self.d_in,), dtype=np.float64), np.zeros((self.n_latents,), dtype=np.float64)
        else:
            t = self._torch; gen = t.Generator(device="cpu"); gen.manual_seed(self.seed)
            wd = t.randn((self.d_in, self.n_latents), generator=gen, dtype=t.float32); wd /= t.clamp(t.linalg.norm(wd, dim=0, keepdim=True), min=1e-12)
            dev = t.device(self.device)
            self._w_dec, self._w_enc = wd.to(dev).requires_grad_(True), (wd * es).clone().to(dev).requires_grad_(True)
            self._b_pre, self._b_enc = t.zeros((self.d_in,), dtype=t.float32, device=dev, requires_grad=True), t.zeros((self.n_latents,), dtype=t.float32, device=dev, requires_grad=True)
        self.normalize_decoder_columns()

    def normalize_decoder_columns(self) -> None:
        if self.backend == "python":
            self._dec_cols = [_normalize_vec_py(c, self._rng) for c in self._dec_cols]
        elif self.backend == "numpy":
            np = self._np; norms = np.linalg.norm(self._w_dec, axis=0, keepdims=True); zm = norms[0] <= 1e-12
            if bool(np.any(zm)):
                repl = np.random.default_rng(self.seed + self._steps_trained + 17).standard_normal((self.d_in, int(np.sum(zm)))).astype(np.float64)
                self._w_dec[:, zm] = repl / np.maximum(np.linalg.norm(repl, axis=0, keepdims=True), 1e-12)
                norms = np.linalg.norm(self._w_dec, axis=0, keepdims=True)
            self._w_dec /= np.maximum(norms, 1e-12)
        else:
            t = self._torch
            with t.no_grad():
                norms = t.linalg.norm(self._w_dec.data, dim=0, keepdim=True); zm = norms[0] <= 1e-12
                if bool(t.any(zm).item()):
                    repl = t.randn((self.d_in, int(zm.sum().item())), device=self._w_dec.device, dtype=self._w_dec.dtype)
                    self._w_dec.data[:, zm] = repl / t.clamp(t.linalg.norm(repl, dim=0, keepdim=True), min=1e-12)
                    norms = t.linalg.norm(self._w_dec.data, dim=0, keepdim=True)
                self._w_dec.data.div_(t.clamp(norms, min=1e-12))

    def decoder_column_norms(self) -> list[float]:
        if self.backend == "python": return [math.sqrt(max(_sumprod(c, c), 0.0)) for c in self._dec_cols]
        if self.backend == "numpy": return [float(v) for v in self._np.linalg.norm(self._w_dec, axis=0).tolist()]
        with self._torch.no_grad(): return [float(v) for v in self._torch.linalg.norm(self._w_dec.data, dim=0).detach().cpu().tolist()]

    def get_decoder_column(self, latent_idx: int) -> list[float]:
        j = int(latent_idx)
        if not (0 <= j < self.n_latents): raise IndexError(f"latent_idx {j} out of range 0..{self.n_latents - 1}")
        if self.backend == "python": return list(self._dec_cols[j])
        if self.backend == "numpy": return [float(v) for v in self._w_dec[:, j].tolist()]
        with self._torch.no_grad(): return [float(v) for v in self._torch.as_tensor(self._w_dec.data[:, j]).detach().cpu().tolist()]

    def _init_from_data_python(self, rows: list[list[float]]) -> None:
        n, d, rng = len(rows), self.d_in, random.Random(self.seed + 101)
        self._b_pre = [sum(r[i] for r in rows) / float(n) for i in range(d)]
        centered = [[r[i] - self._b_pre[i] for i in range(d)] for r in rows]
        rms = math.sqrt(max(sum(_sumprod(c, c) for c in centered) / float(n * d), 1e-12))
        perm = list(range(n)); rng.shuffle(perm); es = 1.0 / math.sqrt(float(self.top_k))
        for j in range(self.n_latents):
            if j < n: vec = [centered[perm[j]][i] + rng.gauss(0.0, 0.10 * rms) for i in range(d)]
            else:
                a, b = centered[perm[j % n]], centered[perm[(j * 7 + 3) % n]]
                vec = [(a[i] - b[i] if j % 2 == 0 else 0.5 * (a[i] + b[i])) + rng.gauss(0.0, 0.25 * rms) for i in range(d)]
            col = _normalize_vec_py(vec, rng); self._dec_cols[j], self._enc_cols[j] = col, [v * es for v in col]
        self._b_enc = [0.0] * self.n_latents; self.normalize_decoder_columns()

    def _init_from_data_numpy(self, arr: Any) -> None:
        np = self._np; n = int(arr.shape[0]); self._b_pre = np.mean(arr, axis=0).astype(np.float64, copy=True)
        centered = arr - self._b_pre[None, :]; rms = float(math.sqrt(max(float(np.mean(centered * centered)), 1e-12)))
        gen = np.random.default_rng(self.seed + 101); perm = gen.permutation(n); wd = np.empty((self.d_in, self.n_latents), dtype=np.float64)
        nd = min(n, self.n_latents); wd[:, :nd] = centered[perm[:nd]].T + gen.normal(0.0, 0.10 * rms, size=(self.d_in, nd))
        if self.n_latents > nd:
            rem = self.n_latents - nd; ar = np.arange(rem); ev = (ar % 2) == 0
            wd[:, nd:] = (centered[perm[ar % n]] * np.where(ev, 1.0, 0.5)[:, None] + centered[perm[(ar * 7 + 3) % n]] * np.where(ev, -1.0, 0.5)[:, None] + gen.normal(0.0, 0.25 * rms, size=(rem, self.d_in))).T
        self._w_dec = wd / np.maximum(np.linalg.norm(wd, axis=0, keepdims=True), 1e-12)
        self._w_enc, self._b_enc = (self._w_dec / math.sqrt(float(self.top_k))).copy(), np.zeros((self.n_latents,), dtype=np.float64)
        self.normalize_decoder_columns()

    def _init_from_data_torch(self, xt: Any) -> None:
        t = self._torch
        with t.no_grad():
            n = int(xt.shape[0]); mean = xt.mean(dim=0); self._b_pre.data.copy_(mean); centered = xt - mean.unsqueeze(0)
            rms = float(math.sqrt(max(float((centered * centered).mean().item()), 1e-12)))
            gen = t.Generator(device="cpu"); gen.manual_seed(self.seed + 101); perm = t.randperm(n, generator=gen).to(xt.device)
            wd = t.empty((self.d_in, self.n_latents), device=xt.device, dtype=t.float32); nd = min(n, self.n_latents)
            wd[:, :nd] = centered[perm[:nd]].T + (0.10 * rms) * t.randn((self.d_in, nd), generator=gen, dtype=t.float32).to(xt.device)
            if self.n_latents > nd:
                rem = self.n_latents - nd; ar = t.arange(rem, device=xt.device); ev = (ar % 2) == 0
                wd[:, nd:] = (centered[perm[ar % n]] * t.where(ev, 1.0, 0.5).unsqueeze(1) + centered[perm[(ar * 7 + 3) % n]] * t.where(ev, -1.0, 0.5).unsqueeze(1) + (0.25 * rms) * t.randn((rem, self.d_in), generator=gen, dtype=t.float32).to(xt.device)).T
            wd /= t.clamp(t.linalg.norm(wd, dim=0, keepdim=True), min=1e-12)
            self._w_dec.data.copy_(wd); self._w_enc.data.copy_(wd / math.sqrt(float(self.top_k))); self._b_enc.data.zero_()
        self.normalize_decoder_columns()

    def _encode_single_sparse_py(self, row: list[float]) -> tuple[list[float], list[int], list[float], list[float]]:
        xc = [row[i] - self._b_pre[i] for i in range(self.d_in)]
        pre = [_sumprod(xc, self._enc_cols[j]) + self._b_enc[j] for j in range(self.n_latents)]
        return xc, *_topk_indices_and_values_py(pre, self.top_k), pre

    def _decode_single_sparse_py(self, idxs: list[int], vals: list[float]) -> list[float]:
        out = list(self._b_pre)
        for j, v in zip(idxs, vals):
            col = self._dec_cols[j]
            for i in range(self.d_in): out[i] += v * col[i]
        return out

    def encode(self, x: Any, *, as_list: bool = False) -> Any:
        if self.backend == "python":
            res = []
            for r in _to_2d_list(x):
                _, idxs, vals, _ = self._encode_single_sparse_py(r); z = [0.0] * self.n_latents
                for j, v in zip(idxs, vals): z[j] = v
                res.append(z)
            return res
        if self.backend == "numpy":
            arr = self._np.asarray(x, dtype=self._np.float64)
            z = self._topk_relu_numpy((arr[None, :] if arr.ndim == 1 else arr) - self._b_pre[None, :] @ 1 if False else ((arr[None, :] if arr.ndim == 1 else arr) - self._b_pre[None, :]) @ self._w_enc + self._b_enc[None, :], self.top_k)
            return z.tolist() if as_list else z
        with self._torch.no_grad():
            z = self._topk_relu_torch((self._to_torch_2d(x) - self._b_pre.unsqueeze(0)) @ self._w_enc + self._b_enc.unsqueeze(0), self.top_k)
            out = z.detach().cpu().numpy().astype(self._np.float64) if self._np is not None else z.detach().cpu().tolist()
            return out.tolist() if (as_list and hasattr(out, "tolist")) else out

    def decode(self, z: Any, *, as_list: bool = False) -> Any:
        if self.backend == "python":
            return [self._decode_single_sparse_py((idxs := [j for j, v in enumerate(zr) if v != 0.0]), [zr[j] for j in idxs]) for zr in _to_2d_list(z)]
        if self.backend == "numpy":
            za = self._np.asarray(z, dtype=self._np.float64)
            xh = (za[None, :] if za.ndim == 1 else za) @ self._w_dec.T + self._b_pre[None, :]
            return xh.tolist() if as_list else xh
        with self._torch.no_grad():
            xh = self._to_torch_2d(z) @ self._w_dec.T + self._b_pre.unsqueeze(0)
            out = xh.detach().cpu().numpy().astype(self._np.float64) if self._np is not None else xh.detach().cpu().tolist()
            return out.tolist() if (as_list and hasattr(out, "tolist")) else out

    def forward(self, x: Any, *, as_list: bool = False) -> tuple[Any, Any]:
        if self.backend == "python":
            xhs, zs = [], []
            for r in _to_2d_list(x):
                _, idxs, vals, _ = self._encode_single_sparse_py(r); z = [0.0] * self.n_latents
                for j, v in zip(idxs, vals): z[j] = v
                zs.append(z); xhs.append(self._decode_single_sparse_py(idxs, vals))
            return xhs, zs
        z = self.encode(x, as_list=False); xh = self.decode(z, as_list=as_list)
        return xh, (z.tolist() if as_list and hasattr(z, "tolist") else z)

    def steer_activations(self, x: Any, feature_indices: Sequence[int], alpha: float, *, feature_scales: Mapping[int, float] | Sequence[float] | None = None, clamp_mode: str = "additive") -> Any:
        if clamp_mode not in ("additive", "clamp"): raise ValueError(f"Unsupported clamp_mode {clamp_mode!r}")
        feats = [int(j) for j in feature_indices]
        for j in feats:
            if not (0 <= j < self.n_latents): raise IndexError(f"Steering feature {j} out of range 0..{self.n_latents - 1}")
        if feature_scales is None: scales = {j: 1.0 for j in feats}
        elif isinstance(feature_scales, Mapping): scales = {j: float(feature_scales.get(j, 1.0)) for j in feats}
        else:
            if len(feature_scales) != len(feats): raise ValueError("feature_scales sequence length must match feature_indices length")
            scales = {j: float(s) for j, s in zip(feats, feature_scales)}
        av = float(alpha)
        if self._np is not None and isinstance(x, self._np.ndarray):
            np = self._np; od, os = x.dtype, x.shape
            if abs(av) <= 1e-12 or not feats: return x.copy()
            f2d = x.reshape(-1, self.d_in).astype(np.float64, copy=False)
            if clamp_mode == "additive":
                delta = sum(((av * scales[j]) * np.asarray(self.get_decoder_column(j), dtype=np.float64) for j in feats), np.zeros((self.d_in,), dtype=np.float64))
                return (f2d + delta[None, :]).reshape(os).astype(od, copy=False)
            z = np.asarray(self.encode(f2d), dtype=np.float64); err = f2d - np.asarray(self.decode(z), dtype=np.float64); zm = z.copy()
            for j in feats: zm[:, j] = np.maximum(zm[:, j], av * scales[j]) if av > 0.0 else np.maximum(0.0, zm[:, j] + av * scales[j])
            return (np.asarray(self.decode(zm), dtype=np.float64) + err).reshape(os).astype(od, copy=False)
        w1 = isinstance(x, (list, tuple)) and len(x) > 0 and isinstance(x[0], (int, float))
        w3 = isinstance(x, (list, tuple)) and len(x) > 0 and isinstance(x[0], (list, tuple)) and len(x[0]) > 0 and isinstance(x[0][0], (list, tuple))
        if w3: return [self.steer_activations(s, feats, av, feature_scales=scales, clamp_mode=clamp_mode) for s in x]
        rows = _to_2d_list(x)
        if abs(av) <= 1e-12 or not feats: return list(rows[0]) if w1 else [list(r) for r in rows]
        d = self.d_in
        if clamp_mode == "additive":
            delta = [0.0] * d
            for j in feats:
                col, c = self.get_decoder_column(j), av * scales[j]
                for i in range(d): delta[i] += c * col[i]
            sr = [[r[i] + delta[i] for i in range(d)] for r in rows]
        else:
            xh, zr = self.forward(rows, as_list=True); zmr = []
            for zrow in zr:
                zm = list(zrow)
                for j in feats: zm[j] = max(zm[j], av * scales[j]) if av > 0.0 else max(0.0, zm[j] + av * scales[j])
                zmr.append(zm)
            sh = self.decode(zmr, as_list=True); sr = [[sh[b][i] + (rows[b][i] - xh[b][i]) for i in range(d)] for b in range(len(rows))]
        return sr[0] if w1 else sr

    def _topk_relu_numpy(self, pre: Any, k: int) -> Any:
        np = self._np; nr, m = pre.shape
        if k >= m: return np.maximum(pre, 0.0)
        z = np.zeros_like(pre); part = np.argpartition(pre, -k, axis=1)[:, -k:]; ri = np.arange(nr)[:, None]
        z[ri, part] = np.maximum(pre[ri, part], 0.0); return z

    def _topk_relu_torch(self, pre: Any, k: int) -> Any:
        t = self._torch
        if k >= int(pre.shape[1]): return t.relu(pre)
        tv, ti = t.topk(pre, k=k, dim=1); z = t.zeros_like(pre); return z.scatter_(1, ti, t.relu(tv))

    def _to_torch_2d(self, x: Any) -> Any:
        t = self._torch
        tens = x.to(device=self.device, dtype=t.float32) if isinstance(x, t.Tensor) else (t.from_numpy(x.astype(self._np.float32, copy=False)).to(self.device) if (self._np is not None and isinstance(x, self._np.ndarray)) else t.tensor(_to_2d_list(x), dtype=t.float32, device=self.device))
        return tens.unsqueeze(0) if tens.ndim == 1 else tens

    def fit(self, x: Any, *, steps: int = 500, batch_size: int = 64, lr: float = 3e-3, init_from_data: bool = True, resample_dead: bool = True) -> dict[str, Any]:
        ns, bs, lv = int(steps), max(1, int(batch_size)), float(lr)
        if ns < 1 or lv <= 0.0: raise ValueError("steps >= 1 and lr > 0 required")
        fn = self._fit_python if self.backend == "python" else (self._fit_numpy if self.backend == "numpy" else self._fit_torch)
        lh = fn(x, steps=ns, batch_size=bs, lr=lv, init_from_data=init_from_data, resample_dead=resample_dead)
        met = self.evaluate(x); met.update({"steps_trained": self._steps_trained, "resample_events": self._resample_events,
                                          "initial_loss": round(float(lh[0]), 6) if lh else 0.0, "final_loss": round(float(lh[-1]), 6) if lh else 0.0,
                                          "loss_curve_samples": [round(float(v), 6) for v in lh]})
        return met

    def _fit_python(self, x: Any, *, steps: int, batch_size: int, lr: float, init_from_data: bool, resample_dead: bool) -> list[float]:
        rows = _to_2d_list(x); n = len(rows)
        if n == 0 or len(rows[0]) != self.d_in: raise ValueError(f"Expected nonempty dataset of dim {self.d_in}")
        if init_from_data and self._steps_trained == 0: self._init_from_data_python(rows)
        d, m, bs, rng = self.d_in, self.n_latents, min(batch_size, n), random.Random(self.seed + self._steps_trained + 7)
        dt, rs = min(self.dead_steps_threshold, max(4, steps // 5)), ({steps // 3, (2 * steps) // 3} if (resample_dead and steps >= 6) else set())
        b1, b2, eps = 0.9, 0.999, 1e-8
        me, ve, md, vd = [[0.0] * d for _ in range(m)], [[0.0] * d for _ in range(m)], [[0.0] * d for _ in range(m)], [[0.0] * d for _ in range(m)]
        mbe, vbe, tlat, mbp, vbp = [0.0] * m, [0.0] * m, [0] * m, [0.0] * d, [0.0] * d
        ls, stride, order, cur = [], max(1, steps // 10), list(range(n)), n
        for step in range(1, steps + 1):
            if cur + bs > n: rng.shuffle(order); cur = 0
            bids = order[cur : cur + bs]; cur += bs
            slr = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / float(max(steps - 1, 1)))))
            sc, gd_m, ge_m, gbe_m, gbp, mse_s, fired, wesq, wres = 2.0 / float(bs * d), {}, {}, {}, [0.0] * d, 0.0, set(), -1.0, None
            dc, ec = self._dec_cols, self._enc_cols
            for idx in bids:
                xc, ai, av, _ = self._encode_single_sparse_py(rows[idx]); xh = self._decode_single_sparse_py(ai, av)
                err = [xh[i] - rows[idx][i] for i in range(d)]; esq = _sumprod(err, err); mse_s += esq / float(d)
                if esq > wesq: wesq, wres = esq, [-e for e in err]
                gx = [sc * e for e in err]
                for i in range(d): gbp[i] += gx[i]
                for j, zv in zip(ai, av):
                    fired.add(j)
                    if (gd := gd_m.get(j)) is None: gd = gd_m[j] = [0.0] * d
                    if (ge := ge_m.get(j)) is None: ge = ge_m[j] = [0.0] * d
                    gz = _sumprod(gx, dc[j]); gbe_m[j] = gbe_m.get(j, 0.0) + gz
                    for i in range(d): gd[i] += gx[i] * zv; ge[i] += gz * xc[i]
            for j, gb in gbe_m.items():
                for i in range(d): gbp[i] -= gb * ec[j][i]
            for j in range(m):
                if j in fired: self._steps_since_fired[j] = 0; self._train_fire_counts[j] += 1
                else: self._steps_since_fired[j] += 1
            for j in fired:
                tlat[j] += 1; tj = tlat[j]; bc1, bc2 = 1.0 - (b1 ** tj), 1.0 - (b2 ** tj)
                dcol, gd, proj = dc[j], gd_m[j], _sumprod(gd_m[j], dc[j])
                for pvec, gvec, mv, vv in ((dcol, [gd[i] - proj * dcol[i] for i in range(d)], md[j], vd[j]), (ec[j], ge_m[j], me[j], ve[j])):
                    for i in range(d):
                        mv[i] = b1 * mv[i] + (1.0 - b1) * gvec[i]; vv[i] = b2 * vv[i] + (1.0 - b2) * (gvec[i] * gvec[i])
                        pvec[i] -= slr * (mv[i] / bc1) / (math.sqrt(vv[i] / bc2) + eps)
                dc[j] = _normalize_vec_py(dcol, self._rng)
                gb = gbe_m[j]; mbe[j] = b1 * mbe[j] + (1.0 - b1) * gb; vbe[j] = b2 * vbe[j] + (1.0 - b2) * (gb * gb)
                self._b_enc[j] -= slr * (mbe[j] / bc1) / (math.sqrt(vbe[j] / bc2) + eps)
            b1p, b2p = 1.0 - (b1 ** step), 1.0 - (b2 ** step)
            for i in range(d):
                mbp[i] = b1 * mbp[i] + (1.0 - b1) * gbp[i]; vbp[i] = b2 * vbp[i] + (1.0 - b2) * (gbp[i] * gbp[i])
                self._b_pre[i] -= (0.25 * slr) * (mbp[i] / b1p) / (math.sqrt(vbp[i] / b2p) + eps)
            if step in rs and wres is not None and (dids := [j for j in range(m) if self._steps_since_fired[j] >= dt]):
                esc = 1.0 / math.sqrt(float(self.top_k))
                for j in dids:
                    sr = rows[rng.randrange(n)]
                    col = _normalize_vec_py([0.6 * wres[i] + 0.4 * (sr[i] - self._b_pre[i]) + rng.gauss(0.0, 0.05) for i in range(d)], rng)
                    dc[j], ec[j], self._b_enc[j] = col, [v * esc for v in col], 0.0
                    me[j], ve[j], md[j], vd[j], mbe[j], vbe[j], tlat[j], self._steps_since_fired[j] = [0.0] * d, [0.0] * d, [0.0] * d, [0.0] * d, 0.0, 0.0, 0, 0
                self._resample_events += 1
            self._steps_trained += 1
            if step == 1 or step == steps or step % stride == 0: ls.append(mse_s / float(bs))
        self.normalize_decoder_columns(); return ls

    def _fit_numpy(self, x: Any, *, steps: int, batch_size: int, lr: float, init_from_data: bool, resample_dead: bool) -> list[float]:
        np = self._np; arr = np.asarray(x, dtype=np.float64); arr = arr[None, :] if arr.ndim == 1 else arr
        n, d = arr.shape
        if n == 0 or d != self.d_in: raise ValueError(f"Expected nonempty dataset of dim {self.d_in}")
        if init_from_data and self._steps_trained == 0: self._init_from_data_numpy(arr)
        bs, gen = min(batch_size, n), np.random.default_rng(self.seed + self._steps_trained + 7)
        dt, rs = min(self.dead_steps_threshold, max(5, steps // 5)), ({steps // 3, (2 * steps) // 3} if (resample_dead and steps >= 10) else set())
        b1, b2, eps = 0.9, 0.999, 1e-8
        mw_e, vw_e, mw_d, vw_d, mbe, vbe, mbp, vbp = [np.zeros_like(p) for p in (self._w_enc, self._w_enc, self._w_dec, self._w_dec, self._b_enc, self._b_enc, self._b_pre, self._b_pre)]
        ss, fc, ls, stride, order, cur = np.asarray(self._steps_since_fired, dtype=np.int64), np.asarray(self._train_fire_counts, dtype=np.int64), [], max(1, steps // 10), gen.permutation(n), 0
        for step in range(1, steps + 1):
            if cur + bs > n: order = gen.permutation(n); cur = 0
            xb = arr[order[cur : cur + bs]]; cur += bs
            slr = lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / float(max(steps - 1, 1)))))
            xc = xb - self._b_pre[None, :]; pre = xc @ self._w_enc + self._b_enc[None, :]; z = self._topk_relu_numpy(pre, self.top_k); err = (z @ self._w_dec.T + self._b_pre[None, :]) - xb
            gx = (2.0 / float(bs * d)) * err; gw_d, gpre = gx.T @ z, (gx @ self._w_dec) * (z > 0.0)
            gw_e, gbe = xc.T @ gpre, np.sum(gpre, axis=0); gbp = np.sum(gx, axis=0) - (self._w_enc @ gbe)
            dm = ss >= dt; nd = int(np.sum(dm))
            if self.aux_k_coeff > 0.0 and nd > 0:
                za = self._topk_relu_numpy(np.where(dm[None, :], pre, -1e9), min(2 * self.top_k, nd))
                if float(np.max(za)) > 0.0:
                    gxa = (self.aux_k_coeff * 2.0 / float(bs * d)) * (za @ self._w_dec.T + err); gw_d += gxa.T @ za
                    gpa = (gxa @ self._w_dec) * (za > 0.0); gw_e += xc.T @ gpa; gbe += np.sum(gpa, axis=0)
            gw_d = gw_d - np.sum(gw_d * self._w_dec, axis=0, keepdims=True) * self._w_dec; bc1, bc2 = 1.0 - (b1 ** step), 1.0 - (b2 ** step)
            for p, g, mv, vv, lr_m in ((self._w_dec, gw_d, mw_d, vw_d, 1.0), (self._w_enc, gw_e, mw_e, vw_e, 1.0), (self._b_enc, gbe, mbe, vbe, 1.0), (self._b_pre, gbp, mbp, vbp, 0.25)):
                mv[:] = b1 * mv + (1.0 - b1) * g; vv[:] = b2 * vv + (1.0 - b2) * (g * g); p -= (lr_m * slr) * (mv / bc1) / (np.sqrt(vv / bc2) + eps)
            self.normalize_decoder_columns(); fired = np.any(z > 0.0, axis=0); ss = np.where(fired, 0, ss + 1); fc += fired.astype(np.int64)
            if step in rs and (dids := np.flatnonzero(ss >= dt)).size > 0:
                resq = np.sum(err * err, axis=1); ch = gen.choice(bs, size=dids.size, replace=True, p=resq / max(float(np.sum(resq)), 1e-12))
                rd = -err[ch].T + gen.normal(0.0, 0.05, size=(d, dids.size)); rd /= np.maximum(np.linalg.norm(rd, axis=0, keepdims=True), 1e-12); am = ~dm
                men = float(np.mean(np.linalg.norm(self._w_enc[:, am], axis=0))) if bool(np.any(am)) else (1.0 / math.sqrt(float(self.top_k)))
                self._w_dec[:, dids], self._w_enc[:, dids], self._b_enc[dids] = rd, rd * (0.5 * men), 0.0
                mw_d[:, dids] = vw_d[:, dids] = mw_e[:, dids] = vw_e[:, dids] = mbe[dids] = vbe[dids] = 0.0; ss[dids] = 0; self._resample_events += 1
            self._steps_trained += 1
            if step == 1 or step == steps or step % stride == 0: ls.append(float(np.mean(err * err)))
        self._steps_since_fired, self._train_fire_counts = [int(v) for v in ss.tolist()], [int(v) for v in fc.tolist()]; self.normalize_decoder_columns(); return ls

    def _fit_torch(self, x: Any, *, steps: int, batch_size: int, lr: float, init_from_data: bool, resample_dead: bool) -> list[float]:
        t = self._torch; xt = self._to_torch_2d(x); n, d = int(xt.shape[0]), int(xt.shape[1])
        if n == 0 or d != self.d_in: raise ValueError(f"Expected nonempty dataset of dim {self.d_in}")
        if init_from_data and self._steps_trained == 0: self._init_from_data_torch(xt)
        bs, dt, rs = min(batch_size, n), min(self.dead_steps_threshold, max(5, steps // 5)), ({steps // 3, (2 * steps) // 3} if (resample_dead and steps >= 10) else set())
        opt = t.optim.Adam([{"params": [self._w_enc, self._w_dec, self._b_enc], "lr": lr}, {"params": [self._b_pre], "lr": 0.25 * lr}])
        gen = t.Generator(device="cpu"); gen.manual_seed(self.seed + self._steps_trained + 7)
        ss, fc = t.tensor(self._steps_since_fired, dtype=t.long, device=self.device), t.tensor(self._train_fire_counts, dtype=t.long, device=self.device)
        ls, stride, order, cur = [], max(1, steps // 10), t.randperm(n, generator=gen).to(self.device), 0
        for step in range(1, steps + 1):
            if cur + bs > n: order = t.randperm(n, generator=gen).to(self.device); cur = 0
            xb = xt[order[cur : cur + bs]]; cur += bs
            lm = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / float(max(steps - 1, 1))))
            opt.param_groups[0]["lr"], opt.param_groups[1]["lr"] = lr * lm, 0.25 * lr * lm; opt.zero_grad(set_to_none=True)
            pre = (xb - self._b_pre.unsqueeze(0)) @ self._w_enc + self._b_enc.unsqueeze(0)
            z = self._topk_relu_torch(pre, self.top_k); xh = z @ self._w_dec.T + self._b_pre.unsqueeze(0)
            mse_l = t.mean((xh - xb) ** 2); loss = mse_l; dm = ss >= dt; nd = int(dm.sum().item())
            if self.aux_k_coeff > 0.0 and nd > 0:
                za = self._topk_relu_torch(t.where(dm.unsqueeze(0), pre, t.full_like(pre, -1e9)), min(2 * self.top_k, nd))
                if float(za.max().item()) > 0.0: loss = loss + self.aux_k_coeff * t.mean((za @ self._w_dec.T - (xb - xh).detach()) ** 2)
            loss.backward()
            with t.no_grad():
                if self._w_dec.grad is not None: self._w_dec.grad.sub_((self._w_dec.grad * self._w_dec.data).sum(dim=0, keepdim=True) * self._w_dec.data)
            opt.step(); self.normalize_decoder_columns()
            with t.no_grad():
                fired = (z > 0.0).any(dim=0); ss = t.where(fired, t.zeros_like(ss), ss + 1); fc.add_(fired.long())
                if step in rs and (dids := t.nonzero(ss >= dt, as_tuple=False).flatten()).numel() > 0:
                    err = xb - xh; resq = (err * err).sum(dim=1).clamp_min(1e-12); ndd = int(dids.numel())
                    ch = t.multinomial((resq / resq.sum()).detach().cpu(), ndd, replacement=True, generator=gen).to(self.device)
                    rd = err[ch].T + 0.05 * t.randn((d, ndd), generator=gen, dtype=t.float32).to(self.device); rd /= t.clamp(t.linalg.norm(rd, dim=0, keepdim=True), min=1e-12); am = ~dm
                    men = float(t.linalg.norm(self._w_enc.data[:, am], dim=0).mean().item()) if bool(am.any().item()) else (1.0 / math.sqrt(float(self.top_k)))
                    self._w_dec.data[:, dids], self._w_enc.data[:, dids], self._b_enc.data[dids] = rd, rd * (0.5 * men), 0.0
                    ss[dids] = 0; self._resample_events += 1
            self._steps_trained += 1
            if step == 1 or step == steps or step % stride == 0: ls.append(float(mse_l.item()))
        self._steps_since_fired, self._train_fire_counts = [int(v) for v in ss.detach().cpu().tolist()], [int(v) for v in fc.detach().cpu().tolist()]
        self.normalize_decoder_columns(); return ls

    def evaluate(self, x: Any) -> dict[str, Any]:
        norms = self.decoder_column_norms()
        nmin, nmax, nerr = (min(norms), max(norms), max(abs(v - 1.0) for v in norms)) if norms else (0.0, 0.0, 0.0)
        if self.backend == "python":
            rows = _to_2d_list(x); n, d = len(rows), self.d_in
            if n == 0: raise ValueError("Cannot evaluate on empty dataset")
            mx = [sum(rows[i][c] for i in range(n)) / float(n) for c in range(d)]
            sse = sst = 0.0; l0s, coss, efc, esv = [], [], [0] * self.n_latents, [0.0] * d
            for r in rows:
                _, ai, av, _ = self._encode_single_sparse_py(r); xh = self._decode_single_sparse_py(ai, av); l0s.append(len(ai))
                for j in ai: efc[j] += 1
                er, dm = [r[c] - xh[c] for c in range(d)], [r[c] - mx[c] for c in range(d)]
                sse += _sumprod(er, er); sst += _sumprod(dm, dm)
                for c in range(d): esv[c] += er[c]
                coss.append(vector_cosine_similarity(r, xh))
            mse, bvar = sse / float(n * d), sst / float(n * d)
            r2, ev = 1.0 - (sse / max(sst, 1e-12)), 1.0 - (max(0.0, mse - _sumprod(esv, esv) / float(n * n * d)) / max(bvar, 1e-12))
            cos_m, ml0, minl0, maxl0, dc = sum(coss) / float(n), sum(l0s) / float(n), min(l0s), max(l0s), sum(1 for c in efc if c == 0)
        else:
            np = self._np; arr = np.asarray(x.detach().cpu().numpy() if hasattr(x, "detach") else x, dtype=np.float64); arr = arr[None, :] if arr.ndim == 1 else arr
            if (n := int(arr.shape[0])) == 0: raise ValueError("Cannot evaluate on empty dataset")
            xh, z = self.forward(arr, as_list=False); xhn, zn = np.asarray(xh, dtype=np.float64), np.asarray(z, dtype=np.float64); err = arr - xhn
            mse, bvar = float(np.mean(err * err)), float(np.mean((arr - np.mean(arr, axis=0, keepdims=True)) ** 2))
            evar = float(np.mean((err - np.mean(err, axis=0, keepdims=True)) ** 2))
            r2, ev = 1.0 - (mse / max(bvar, 1e-12)), 1.0 - (evar / max(bvar, 1e-12))
            cos_m = float(np.mean(np.sum(arr * xhn, axis=1) / (np.maximum(np.linalg.norm(arr, axis=1), 1e-12) * np.maximum(np.linalg.norm(xhn, axis=1), 1e-12))))
            am = zn > 0.0; l0r = np.sum(am, axis=1); ml0, minl0, maxl0, dc = float(np.mean(l0r)), int(np.min(l0r)), int(np.max(l0r)), int(np.sum(np.sum(am, axis=0) == 0))
        td = sum(1 for c in self._train_fire_counts if c == 0)
        return {
            "backend": self.backend, "device": self.device, "n_samples": n, "d_in": self.d_in, "n_latents": self.n_latents, "expansion": self.expansion,
            "target_top_k": self.top_k, "mse": round(mse, 6), "baseline_variance": round(bvar, 6), "r2": round(r2, 6), "explained_variance": round(ev, 6),
            "cosine_similarity_mean": round(max(-1.0, min(1.0, cos_m)), 6), "mean_l0": round(ml0, 4), "min_l0": minl0, "max_l0": maxl0,
            "dead_latent_count": dc, "active_latent_count": self.n_latents - dc, "dead_latent_pct": round(100.0 * dc / float(self.n_latents), 2),
            "training_dead_latent_count": td, "training_dead_latent_pct": round(100.0 * td / float(self.n_latents), 2),
            "decoder_norm_min": round(nmin, 6), "decoder_norm_max": round(nmax, 6), "decoder_norm_max_err": round(nerr, 8),
        }


def score_monosemantic_features(latents: Any, labels: Sequence[str], *, examples: Sequence[str | Mapping[str, Any]] | None = None,
                                target_classes: Sequence[str] | None = None, activation_threshold: float | None = None,
                                top_k_features_per_class: int = 5, top_k_examples_per_feature: int = 3, min_fires: int = 1) -> dict[str, Any]:
    zr = _to_2d_list(latents); n = len(zr)
    if n == 0 or len(labels) != n or (examples is not None and len(examples) != n): raise ValueError("latents, labels, examples lengths must be equal and nonempty")
    m, slbls = len(zr[0]), [str(l) for l in labels]
    classes = [str(c) for c in target_classes] if target_classes is not None else sorted({l for l in slbls if l})
    cidx = {c: [i for i, l in enumerate(slbls) if l == c] for c in classes}
    pcc, mlat, mcnt = {c: [] for c in classes}, set(), {c: 0 for c in classes}
    for j in range(m):
        col = [zr[i][j] for i in range(n)]; mv = max(col)
        if mv <= 1e-12: continue
        th = float(activation_threshold) if activation_threshold is not None else max(1e-8, 0.10 * mv)
        fidx = [i for i, v in enumerate(col) if v > th]; tf = len(fidx)
        if tf < min_fires: continue
        tas, fbl, asl, aasl = sum(col), Counter(slbls[i] for i in fidx), {}, {}
        for i, v in enumerate(col):
            if v > 0.0:
                l = slbls[i]; asl[l] = asl.get(l, 0.0) + v
                if v > th: aasl[l] = aasl.get(l, 0.0) + v
        top_ex = []
        for i in heapq.nlargest(top_k_examples_per_feature, fidx, key=lambda i: col[i]):
            ent: dict[str, Any] = {"index": i, "label": slbls[i], "activation": round(col[i], 5)}
            if examples is not None:
                ex = examples[i]
                if isinstance(ex, Mapping):
                    ent["text"] = str(ex.get("text", ex.get("src", "")))
                    for kf in ("mode", "region"):
                        if kf in ex: ent[kf] = str(ex[kf])
                else: ent["text"] = str(ex)
            top_ex.append(ent)
        for c in classes:
            nc, tp = len(cidx[c]), fbl.get(c, 0)
            if nc == 0 or tp == 0: continue
            fp, fn = tf - tp, nc - tp; prec, rec = tp / float(tp + fp), tp / float(tp + fn)
            f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
            ins = asl.get(c, 0.0); mi, mo = ins / float(nc), max(0.0, tas - ins) / float(max(1, n - nc))
            sr, pur = (mi / (mo + 1e-3) if mi > 0.0 else 0.0), mi / max(mi + mo, 1e-12)
            if f1 >= 0.50: mcnt[c] += 1; mlat.add(j)
            pcc[c].append({"latent_id": j, "class": c, "precision": round(prec, 5), "recall": round(rec, 5), "f1": round(f1, 5),
                           "selectivity_ratio": round(min(sr, 10000.0), 4), "activation_purity": round(pur, 5), "tp": tp, "fp": fp, "fn": fn,
                           "fire_count": tf, "mean_act_in_class": round(mi, 5), "mean_act_out_of_class": round(mo, 5),
                           "mean_active_in_class": round(aasl.get(c, 0.0) / float(tp), 5), "threshold": round(th, 6), "top_examples": top_ex})
    pco, bf1, bpr, brc, bsl = {}, [], [], [], []
    for c in classes:
        cands = sorted(pcc[c], key=lambda r: (r["f1"], r["selectivity_ratio"], r["precision"], -r["latent_id"]), reverse=True)[:top_k_features_per_class]
        b = cands[0] if cands else None
        bf1.append(b["f1"] if b else 0.0); bpr.append(b["precision"] if b else 0.0); brc.append(b["recall"] if b else 0.0); bsl.append(b["selectivity_ratio"] if b else 0.0)
        pco[c] = {"n_examples": len(cidx[c]), "best_latent": b["latent_id"] if b else None, "best_f1": bf1[-1], "best_precision": bpr[-1],
                  "best_recall": brc[-1], "best_selectivity_ratio": bsl[-1], "monosemantic_count_f1_ge_05": mcnt[c], "top_features": cands}
    nc_div = float(max(len(classes), 1))
    return {
        "n_examples": n, "n_latents": m, "classes": classes, "class_counts": {c: len(cidx[c]) for c in classes}, "per_class": pco,
        "summary": {"macro_best_f1": round(sum(bf1) / nc_div, 5), "min_class_best_f1": round(min(bf1), 5) if bf1 else 0.0,
                    "max_class_best_f1": round(max(bf1), 5) if bf1 else 0.0, "mean_best_precision": round(sum(bpr) / nc_div, 5),
                    "mean_best_recall": round(sum(brc) / nc_div, 5), "mean_best_selectivity_ratio": round(sum(bsl) / nc_div, 4),
                    "total_monosemantic_features_f1_ge_05": sum(mcnt.values()), "unique_monosemantic_latents_f1_ge_05": len(mlat)},
    }


def evaluate_causal_steering(sae: TopKSparseAutoencoder, examples: Sequence[Mapping[str, Any]], target_features: Mapping[str, Sequence[int]],
                             forward_fn: Callable[[Any, Mapping[str, Any]], Mapping[str, Any]], *, alphas: Sequence[float] = DEFAULT_STEERING_ALPHAS,
                             feature_scales: Mapping[int, float] | None = None, clamp_mode: str = "additive",
                             regions: Sequence[str] = BANGLA_DIALECTS, max_qualitative: int = 5) -> dict[str, Any]:
    sas = sorted({float(a) for a in alphas} | {0.0}); rlist = [str(r) for r in regions]; trials = []
    for ex in examples:
        sr = str(ex["source_region"]); trs = [str(ex["target_region"])] if ex.get("target_region") else [r for r in rlist if r != sr and r in target_features]
        for tr in trs:
            if fs := [int(j) for j in target_features.get(tr, [])]: trials.append((ex, tr, fs))
    if not trials: raise ValueError("No valid steering trials constructed from examples and target_features")
    bcache = {}
    for ex, _, _ in trials:
        if id(ex) not in bcache: bcache[id(ex)] = forward_fn(sae.steer_activations(ex["hidden"], [], 0.0, clamp_mode=clamp_mode), ex)
    ks = ("target_logit", "target_logit_shift", "target_prob", "target_prob_shift", "logit_margin_shift", "target_flipped",
          "char_ngram_cosine", "char_ngram_jaccard", "semantic_embedding_cosine", "semantic_preservation")
    paa = {a: {k: [] for k in ks} for a in sas}
    pta = {r: {a: {"logit_shift": [], "prob_shift": [], "flipped": [], "sem_pres": []} for a in sas} for r in rlist}; qual = []
    for ti, (ex, tr, fs) in enumerate(trials):
        sr, bo = str(ex["source_region"]), bcache[id(ex)]; bl = {r: float(bo["region_logits"][r]) for r in rlist}; bp = softmax_probs(bl)
        btl, btp, bmar, btxt, bemb = bl[tr], bp[tr], bl[tr] - bl.get(sr, bl[tr]), bo.get("decoded_text"), bo.get("semantic_embedding")
        qr = {"source_region": sr, "target_region": tr, "steered_latents": fs, "source_text": str(ex.get("source_text", ex.get("text", ""))), "standard_bangla": str(ex.get("standard_bangla", "")), "by_alpha": {}} if ti < max_qualitative else None
        for a in sas:
            out = bo if a == 0.0 else forward_fn(sae.steer_activations(ex["hidden"], fs, a, feature_scales=feature_scales, clamp_mode=clamp_mode), ex)
            lg = {r: float(out["region_logits"][r]) for r in rlist}; pr = softmax_probs(lg); preg = max(rlist, key=lambda r: lg[r])
            tl, tp = lg[tr], pr[tr]; ls, ps = tl - btl, tp - btp; fl = 1.0 if preg == tr else 0.0; bk = paa[a]
            for k, v in (("target_logit", tl), ("target_logit_shift", ls), ("target_prob", tp), ("target_prob_shift", ps), ("logit_margin_shift", (lg[tr] - lg.get(sr, tl)) - bmar), ("target_flipped", fl)): bk[k].append(v)
            otxt, oemb = out.get("decoded_text"), out.get("semantic_embedding"); cc = ec = None
            if isinstance(btxt, str) and isinstance(otxt, str): sim = char_ngram_jaccard_and_cosine(btxt, otxt, n=3); cc = sim["char_ngram_cosine"]; bk["char_ngram_cosine"].append(cc); bk["char_ngram_jaccard"].append(sim["char_ngram_jaccard"])
            if bemb is not None and oemb is not None: ec = vector_cosine_similarity(bemb, oemb); bk["semantic_embedding_cosine"].append(ec)
            sp = 0.5 * (cc + ec) if (cc is not None and ec is not None) else (cc if cc is not None else (ec if ec is not None else (1.0 if a == 0.0 else 0.0)))
            bk["semantic_preservation"].append(sp)
            if tr in pta:
                for k, v in (("logit_shift", ls), ("prob_shift", ps), ("flipped", fl), ("sem_pres", sp)): pta[tr][a][k].append(v)
            if qr is not None:
                qe = {"pred_region": preg, "target_logit": round(tl, 4), "target_logit_shift": round(ls, 4), "target_prob": round(tp, 5), "semantic_preservation": round(sp, 4)}
                if isinstance(otxt, str): qe["decoded_text"] = otxt
                qr["by_alpha"][f"{a:g}"] = qe
        if qr is not None: qual.append(qr)
    _mn = lambda vs: round(sum(vs) / float(len(vs)), 6) if vs else None
    pao, lsc, psc = {}, [], []
    for a in sas:
        b = paa[a]; mls, mps = sum(b["target_logit_shift"]) / float(len(b["target_logit_shift"])), sum(b["target_prob_shift"]) / float(len(b["target_prob_shift"]))
        lsc.append(mls); psc.append(mps)
        pao[f"{a:g}"] = {
            "alpha": a, "n_trials": len(b["target_logit"]), "mean_target_logit": _mn(b["target_logit"]), "mean_target_logit_shift": round(mls, 6),
            "mean_target_prob": _mn(b["target_prob"]), "mean_target_prob_shift": round(mps, 6), "mean_logit_margin_shift": _mn(b["logit_margin_shift"]),
            "target_flip_rate_pct": round(100.0 * sum(b["target_flipped"]) / float(len(b["target_flipped"])), 2),
            "mean_char_ngram_cosine": _mn(b["char_ngram_cosine"]), "mean_char_ngram_jaccard": _mn(b["char_ngram_jaccard"]),
            "mean_semantic_embedding_cosine": _mn(b["semantic_embedding_cosine"]), "mean_semantic_preservation": _mn(b["semantic_preservation"]),
        }
    pto = {r: {"steered_latents": [int(j) for j in target_features.get(r, [])], "per_alpha": {f"{a:g}": {
        "mean_target_logit_shift": _mn(pta[r][a]["logit_shift"]), "mean_target_prob_shift": _mn(pta[r][a]["prob_shift"]),
        "target_flip_rate_pct": round(100.0 * sum(pta[r][a]["flipped"]) / float(max(len(pta[r][a]["flipped"]), 1)), 2),
        "mean_semantic_preservation": _mn(pta[r][a]["sem_pres"]),
    } for a in sas}} for r in rlist if pta[r][0.0]["logit_shift"]}
    pa_max, na_min = max(sas), min(sas); pls, nls = pao[f"{pa_max:g}"]["mean_target_logit_shift"], pao[f"{na_min:g}"]["mean_target_logit_shift"]
    return {
        "alphas": sas, "clamp_mode": clamp_mode, "n_trials": len(trials), "per_alpha": pao, "per_target_dialect": pto,
        "summary": {"spearman_alpha_vs_logit_shift": round(_spearman_rank_corr(sas, lsc), 6), "spearman_alpha_vs_prob_shift": round(_spearman_rank_corr(sas, psc), 6),
                    "monotonic_logit_shift_strict": all(lsc[i] < lsc[i + 1] for i in range(len(lsc) - 1)),
                    "monotonic_logit_shift_non_decreasing": all(lsc[i] <= lsc[i + 1] + 1e-9 for i in range(len(lsc) - 1)),
                    "steering_sign_correct": bool((pa_max > 0.0 and pls > 0.0) and (na_min < 0.0 and nls < 0.0)),
                    "positive_boost_alpha": pa_max, "positive_boost_logit_shift": pls, "positive_boost_prob_shift": pao[f"{pa_max:g}"]["mean_target_prob_shift"],
                    "positive_boost_flip_rate_pct": pao[f"{pa_max:g}"]["target_flip_rate_pct"], "positive_boost_semantic_preservation": pao[f"{pa_max:g}"]["mean_semantic_preservation"],
                    "negative_suppress_alpha": na_min, "negative_suppress_logit_shift": nls, "negative_suppress_prob_shift": pao[f"{na_min:g}"]["mean_target_prob_shift"]},
        "qualitative_examples": qual,
    }
