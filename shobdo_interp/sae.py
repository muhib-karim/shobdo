"""Top-K Sparse Autoencoder (SAE) monosemantic feature discovery & causal steering for Shobdo Sense v2.0.

Implements EXP-INTERP-003 mechanistic interpretability primitives:
  - TopKSparseAutoencoder: overcomplete d_in -> (expansion * d_in) sparse autoencoder with exact
    Top-K non-negative activation, unit-norm decoder columns (||W_dec[:, j]||_2 == 1), AuxK
    dead-latent revival, dead-latent tracking, and L0 / MSE / R^2 / explained-variance metrics.
  - Three execution backends with identical mathematical contracts:
      1. PyTorch (GPU CUDA / MPS / CPU fast training path when torch is installed)
      2. NumPy (vectorized BLAS CPU training path when numpy is installed)
      3. Pure Python stdlib (zero external dependencies; uses math.sumprod + sparse backward pass)
  - score_monosemantic_features: per-latent precision, recall, F1, selectivity ratio, activation
    purity, and top firing examples for Bangla dialects and Sense mode/script tags.
  - evaluate_causal_steering: quantifies target-dialect probability / logit shift and semantic
    similarity preservation (character n-gram cosine + representation cosine) when clamping top
    monosemantic SAE features at Loop 2 across alpha in {-2, 0, +1, +2, +3}.

Top-level imports are strictly Python standard library only.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
import heapq
import math
import operator
import random
from typing import Any

BANGLA_DIALECTS: tuple[str, ...] = (
    "Barishal",
    "Chittagong",
    "Mymensingh",
    "Noakhali",
    "Sylhet",
)

SENSE_CORE_MODES: tuple[str, ...] = (
    "<bn>",
    "<dialect>",
    "<mix>",
    "<fix>",
    "<roman>",
)

DEFAULT_STEERING_ALPHAS: tuple[float, ...] = (-2.0, 0.0, 1.0, 2.0, 3.0)

_MUL = operator.mul
_HAS_SUMPROD = hasattr(math, "sumprod")


def _sumprod(a: Sequence[float], b: Sequence[float]) -> float:
    if _HAS_SUMPROD:
        return float(math.sumprod(a, b))
    return float(sum(map(_MUL, a, b)))


def _try_import_numpy() -> Any | None:
    try:
        import numpy as np

        return np
    except ImportError:
        return None


def _try_import_torch() -> Any | None:
    try:
        import torch

        return torch
    except ImportError:
        return None


def assert_finite_structure(obj: Any, path: str = "$") -> None:
    """Recursively verify that a JSON-serializable structure contains zero NaN or Inf values."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert_finite_structure(v, f"{path}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_finite_structure(v, f"{path}[{i}]")
        return
    raise TypeError(f"Non-JSON type {type(obj).__name__} at {path}")


def _to_2d_list(x: Any) -> list[list[float]]:
    """Convert 1D/2D array-like (list, tuple, numpy.ndarray, torch.Tensor) to 2D list of floats."""
    if hasattr(x, "detach") and callable(x.detach):
        x = x.detach().cpu()
    if hasattr(x, "tolist") and callable(x.tolist):
        x = x.tolist()
    if not isinstance(x, (list, tuple)) or len(x) == 0:
        return []
    first = x[0]
    if isinstance(first, (int, float)):
        return [[float(v) for v in x]]
    return [[float(v) for v in row] for row in x]


def _to_1d_list(x: Any) -> list[float]:
    if hasattr(x, "detach") and callable(x.detach):
        x = x.detach().cpu()
    if hasattr(x, "tolist") and callable(x.tolist):
        x = x.tolist()
    return [float(v) for v in x]


def vector_cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute exact cosine similarity between two 1D float sequences, bounded to [-1.0, 1.0]."""
    a = _to_1d_list(vec_a)
    b = _to_1d_list(vec_b)
    if len(a) != len(b) or not a:
        raise ValueError(f"vector_cosine_similarity requires equal nonempty lengths, got {len(a)} and {len(b)}")
    dot = _sumprod(a, b)
    na = math.sqrt(max(_sumprod(a, a), 0.0))
    nb = math.sqrt(max(_sumprod(b, b), 0.0))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    val = dot / (na * nb)
    return max(-1.0, min(1.0, float(val)))


def char_ngram_jaccard_and_cosine(text_a: str, text_b: str, n: int = 3) -> dict[str, float]:
    """Compute character n-gram cosine and Jaccard similarity between two Unicode strings."""
    sa = " ".join((text_a or "").strip().split())
    sb = " ".join((text_b or "").strip().split())
    if not sa and not sb:
        return {"char_ngram_cosine": 1.0, "char_ngram_jaccard": 1.0}
    if not sa or not sb:
        return {"char_ngram_cosine": 0.0, "char_ngram_jaccard": 0.0}
    if sa == sb:
        return {"char_ngram_cosine": 1.0, "char_ngram_jaccard": 1.0}

    eff_n = max(1, min(int(n), len(sa), len(sb)))
    ca = Counter(sa[i : i + eff_n] for i in range(len(sa) - eff_n + 1))
    cb = Counter(sb[i : i + eff_n] for i in range(len(sb) - eff_n + 1))

    keys = set(ca.keys()) | set(cb.keys())
    if not keys:
        return {"char_ngram_cosine": 0.0, "char_ngram_jaccard": 0.0}

    dot = sum(ca[k] * cb[k] for k in ca if k in cb)
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    cos = float(dot / (na * nb)) if (na > 0.0 and nb > 0.0) else 0.0

    inter = sum(min(ca[k], cb[k]) for k in keys)
    union = sum(max(ca[k], cb[k]) for k in keys)
    jac = float(inter / union) if union > 0 else 0.0
    return {
        "char_ngram_cosine": round(max(0.0, min(1.0, cos)), 6),
        "char_ngram_jaccard": round(max(0.0, min(1.0, jac)), 6),
    }


def softmax_probs(logits: Mapping[str, float]) -> dict[str, float]:
    """Numerically stable softmax over a dict of class logits."""
    if not logits:
        return {}
    max_v = max(float(v) for v in logits.values())
    exps = {k: math.exp(max(-700.0, min(700.0, float(v) - max_v))) for k, v in logits.items()}
    total = sum(exps.values())
    if total <= 0.0:
        u = 1.0 / float(len(logits))
        return {k: u for k in logits}
    return {k: float(v / total) for k, v in exps.items()}


def _spearman_rank_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Pure-Python Spearman rank correlation (returns 0.0 if either sequence is constant)."""
    n = len(xs)
    if n < 2 or n != len(ys):
        return 0.0

    def _ranks(vals: Sequence[float]) -> list[float]:
        indexed = sorted(enumerate(float(v) for v in vals), key=lambda kv: kv[1])
        ranks = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
                j += 1
            avg_rank = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                ranks[indexed[k][0]] = avg_rank
            i = j + 1
        return ranks

    rx = _ranks(xs)
    ry = _ranks(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    dx = math.sqrt(sum((rx[i] - mx) ** 2 for i in range(n)))
    dy = math.sqrt(sum((ry[i] - my) ** 2 for i in range(n)))
    if dx <= 1e-12 or dy <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, float(num / (dx * dy))))


def _normalize_vec_py(vec: list[float], rng: random.Random) -> list[float]:
    norm_sq = _sumprod(vec, vec)
    if norm_sq <= 1e-24:
        vec = [rng.gauss(0.0, 1.0) for _ in range(len(vec))]
        norm_sq = _sumprod(vec, vec)
    inv_norm = 1.0 / math.sqrt(max(norm_sq, 1e-24))
    return [v * inv_norm for v in vec]


def _topk_indices_and_values_py(pre: list[float], k: int) -> tuple[list[int], list[float]]:
    """Select top-k indices by pre-activation and apply ReLU non-negativity."""
    m = len(pre)
    if k >= m:
        pairs = [(pre[j], j) for j in range(m)]
        pairs.sort(reverse=True)
    else:
        pairs = heapq.nlargest(k, ((pre[j], j) for j in range(m)))
    idxs: list[int] = []
    vals: list[float] = []
    for val, idx in pairs:
        if val > 0.0:
            idxs.append(idx)
            vals.append(val)
    return idxs, vals


class TopKSparseAutoencoder:
    """Overcomplete Top-K Sparse Autoencoder with exact unit-norm decoder columns and dead-latent tracking.

    Forward equations:
        x_c   = x - b_pre
        pre   = x_c @ W_enc + b_enc
        z     = TopK(ReLU(pre), k=top_k)
        x_hat = z @ W_dec.T + b_pre

    Constraint enforced after initialization and every optimizer step:
        ||W_dec[:, j]||_2 == 1.0  for all j in 0 .. n_latents - 1.
    """

    def __init__(
        self,
        d_in: int,
        expansion: int = 4,
        top_k: int = 16,
        *,
        n_latents: int | None = None,
        seed: int = 42,
        backend: str = "auto",
        device: str = "auto",
        dead_steps_threshold: int = 120,
        aux_k_coeff: float = 1.0 / 32.0,
    ) -> None:
        if int(d_in) < 1:
            raise ValueError(f"d_in must be >= 1, got {d_in}")
        if int(expansion) < 1:
            raise ValueError(f"expansion must be >= 1, got {expansion}")
        resolved_latents = int(n_latents) if n_latents is not None else int(d_in) * int(expansion)
        if resolved_latents < 1:
            raise ValueError(f"n_latents must be >= 1, got {resolved_latents}")
        if not (1 <= int(top_k) <= resolved_latents):
            raise ValueError(f"top_k must be in 1..{resolved_latents}, got {top_k}")
        if backend not in ("auto", "torch", "numpy", "python"):
            raise ValueError(f"Unsupported backend {backend!r}")

        self.d_in: int = int(d_in)
        self.n_latents: int = resolved_latents
        self.expansion: float = round(resolved_latents / float(d_in), 4)
        self.top_k: int = int(top_k)
        self.seed: int = int(seed)
        self.dead_steps_threshold: int = max(5, int(dead_steps_threshold))
        self.aux_k_coeff: float = max(0.0, float(aux_k_coeff))

        # Resolve execution backend and device
        self._torch = _try_import_torch() if backend in ("auto", "torch") else None
        self._np = _try_import_numpy() if backend in ("auto", "numpy", "torch") else None

        if backend == "torch":
            if self._torch is None:
                raise RuntimeError("backend='torch' requested but PyTorch is not installed")
            self.backend = "torch"
        elif backend == "numpy":
            if self._np is None:
                raise RuntimeError("backend='numpy' requested but NumPy is not installed")
            self.backend = "numpy"
        elif backend == "python":
            self.backend = "python"
        else:
            if self._torch is not None:
                self.backend = "torch"
            elif self._np is not None:
                self.backend = "numpy"
            else:
                self.backend = "python"

        if self.backend == "torch":
            torch = self._torch
            if device == "auto":
                if torch.cuda.is_available():
                    self.device = "cuda"
                elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                    self.device = "mps"
                else:
                    self.device = "cpu"
            else:
                self.device = str(device)
        else:
            self.device = "cpu"

        self._steps_trained: int = 0
        self._steps_since_fired: list[int] = [0] * self.n_latents
        self._train_fire_counts: list[int] = [0] * self.n_latents
        self._resample_events: int = 0
        self._rng = random.Random(self.seed)

        # Initialize parameters deterministically per backend
        self._init_parameters()

    def _init_parameters(self) -> None:
        enc_scale = 1.0 / math.sqrt(float(self.top_k))
        if self.backend == "python":
            rng = random.Random(self.seed)
            self._b_pre: Any = [0.0] * self.d_in
            self._b_enc: Any = [0.0] * self.n_latents
            # Store columns as list of n_latents vectors of length d_in for fast sumprod
            dec_cols: list[list[float]] = []
            enc_cols: list[list[float]] = []
            for _ in range(self.n_latents):
                col = _normalize_vec_py([rng.gauss(0.0, 1.0) for _ in range(self.d_in)], rng)
                dec_cols.append(col)
                enc_cols.append([v * enc_scale for v in col])
            self._dec_cols: list[list[float]] = dec_cols
            self._enc_cols: list[list[float]] = enc_cols
            self.normalize_decoder_columns()
            return

        if self.backend == "numpy":
            np = self._np
            gen = np.random.default_rng(self.seed)
            w_dec = gen.standard_normal((self.d_in, self.n_latents)).astype(np.float64)
            norms = np.maximum(np.linalg.norm(w_dec, axis=0, keepdims=True), 1e-12)
            w_dec = w_dec / norms
            self._w_dec: Any = w_dec
            self._w_enc: Any = (w_dec * enc_scale).copy()
            self._b_pre = np.zeros((self.d_in,), dtype=np.float64)
            self._b_enc = np.zeros((self.n_latents,), dtype=np.float64)
            self.normalize_decoder_columns()
            return

        # PyTorch backend
        torch = self._torch
        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.seed)
        w_dec = torch.randn((self.d_in, self.n_latents), generator=gen, dtype=torch.float32)
        w_dec = w_dec / torch.clamp(torch.linalg.norm(w_dec, dim=0, keepdim=True), min=1e-12)
        dev = torch.device(self.device)
        self._w_dec = w_dec.to(dev).requires_grad_(True)
        self._w_enc = (w_dec * enc_scale).clone().to(dev).requires_grad_(True)
        self._b_pre = torch.zeros((self.d_in,), dtype=torch.float32, device=dev, requires_grad=True)
        self._b_enc = torch.zeros((self.n_latents,), dtype=torch.float32, device=dev, requires_grad=True)
        self.normalize_decoder_columns()

    def normalize_decoder_columns(self) -> None:
        """Project every decoder column W_dec[:, j] onto the exact unit L2 sphere."""
        if self.backend == "python":
            for j in range(self.n_latents):
                self._dec_cols[j] = _normalize_vec_py(self._dec_cols[j], self._rng)
            return

        if self.backend == "numpy":
            np = self._np
            norms = np.linalg.norm(self._w_dec, axis=0, keepdims=True)
            zero_mask = (norms[0] <= 1e-12)
            if bool(np.any(zero_mask)):
                gen = np.random.default_rng(self.seed + self._steps_trained + 17)
                n_zero = int(np.sum(zero_mask))
                repl = gen.standard_normal((self.d_in, n_zero)).astype(np.float64)
                repl /= np.maximum(np.linalg.norm(repl, axis=0, keepdims=True), 1e-12)
                self._w_dec[:, zero_mask] = repl
                norms = np.linalg.norm(self._w_dec, axis=0, keepdims=True)
            self._w_dec /= np.maximum(norms, 1e-12)
            return

        torch = self._torch
        with torch.no_grad():
            norms = torch.linalg.norm(self._w_dec.data, dim=0, keepdim=True)
            zero_mask = (norms[0] <= 1e-12)
            if bool(torch.any(zero_mask).item()):
                n_zero = int(zero_mask.sum().item())
                repl = torch.randn((self.d_in, n_zero), device=self._w_dec.device, dtype=self._w_dec.dtype)
                repl = repl / torch.clamp(torch.linalg.norm(repl, dim=0, keepdim=True), min=1e-12)
                self._w_dec.data[:, zero_mask] = repl
                norms = torch.linalg.norm(self._w_dec.data, dim=0, keepdim=True)
            self._w_dec.data.div_(torch.clamp(norms, min=1e-12))

    def decoder_column_norms(self) -> list[float]:
        """Return exact L2 norms of all n_latents decoder columns."""
        if self.backend == "python":
            return [math.sqrt(max(_sumprod(col, col), 0.0)) for col in self._dec_cols]
        if self.backend == "numpy":
            np = self._np
            return [float(v) for v in np.linalg.norm(self._w_dec, axis=0).tolist()]
        torch = self._torch
        with torch.no_grad():
            return [float(v) for v in torch.linalg.norm(self._w_dec.data, dim=0).detach().cpu().tolist()]

    def get_decoder_column(self, latent_idx: int) -> list[float]:
        """Return decoder direction vector d_j (length d_in, unit L2 norm) as a Python float list."""
        j = int(latent_idx)
        if not (0 <= j < self.n_latents):
            raise IndexError(f"latent_idx {j} out of range 0..{self.n_latents - 1}")
        if self.backend == "python":
            return list(self._dec_cols[j])
        if self.backend == "numpy":
            return [float(v) for v in self._w_dec[:, j].tolist()]
        torch = self._torch
        with torch.no_grad():
            return [float(v) for v in self._w_dec.data[:, j].detach().cpu().tolist()]

    def _init_from_data_python(self, rows: list[list[float]]) -> None:
        n = len(rows)
        d = self.d_in
        mean = [0.0] * d
        for r in rows:
            for i in range(d):
                mean[i] += r[i]
        inv_n = 1.0 / float(n)
        self._b_pre = [v * inv_n for v in mean]

        centered = [[r[i] - self._b_pre[i] for i in range(d)] for r in rows]
        var_sum = 0.0
        for c in centered:
            var_sum += _sumprod(c, c)
        rms = math.sqrt(max(var_sum / float(n * d), 1e-12))

        rng = random.Random(self.seed + 101)
        perm = list(range(n))
        rng.shuffle(perm)
        enc_scale = 1.0 / math.sqrt(float(self.top_k))

        for j in range(self.n_latents):
            if j < n:
                base = centered[perm[j]]
                noise_std = 0.10 * rms
                vec = [base[i] + rng.gauss(0.0, noise_std) for i in range(d)]
            else:
                a = centered[perm[j % n]]
                b = centered[perm[(j * 7 + 3) % n]]
                noise_std = 0.25 * rms
                if j % 2 == 0:
                    vec = [a[i] - b[i] + rng.gauss(0.0, noise_std) for i in range(d)]
                else:
                    vec = [0.5 * (a[i] + b[i]) + rng.gauss(0.0, noise_std) for i in range(d)]
            col = _normalize_vec_py(vec, rng)
            self._dec_cols[j] = col
            self._enc_cols[j] = [v * enc_scale for v in col]
        self._b_enc = [0.0] * self.n_latents
        self.normalize_decoder_columns()

    def _init_from_data_numpy(self, arr: Any) -> None:
        np = self._np
        n = int(arr.shape[0])
        mean = np.mean(arr, axis=0)
        self._b_pre = mean.astype(np.float64, copy=True)
        centered = arr - self._b_pre[None, :]
        rms = float(math.sqrt(max(float(np.mean(centered * centered)), 1e-12)))

        gen = np.random.default_rng(self.seed + 101)
        perm = gen.permutation(n)
        w_dec = np.empty((self.d_in, self.n_latents), dtype=np.float64)

        n_direct = min(n, self.n_latents)
        direct_vecs = centered[perm[:n_direct]].T + gen.normal(0.0, 0.10 * rms, size=(self.d_in, n_direct))
        w_dec[:, :n_direct] = direct_vecs

        if self.n_latents > n_direct:
            rem = self.n_latents - n_direct
            idx_a = perm[np.arange(rem) % n]
            idx_b = perm[(np.arange(rem) * 7 + 3) % n]
            signs = np.where((np.arange(rem) % 2) == 0, -1.0, 0.5)
            scales = np.where((np.arange(rem) % 2) == 0, 1.0, 0.5)
            comb = (
                centered[idx_a] * scales[:, None]
                + centered[idx_b] * signs[:, None]
                + gen.normal(0.0, 0.25 * rms, size=(rem, self.d_in))
            )
            w_dec[:, n_direct:] = comb.T

        norms = np.maximum(np.linalg.norm(w_dec, axis=0, keepdims=True), 1e-12)
        self._w_dec = w_dec / norms
        enc_scale = 1.0 / math.sqrt(float(self.top_k))
        self._w_enc = (self._w_dec * enc_scale).copy()
        self._b_enc = np.zeros((self.n_latents,), dtype=np.float64)
        self.normalize_decoder_columns()

    def _init_from_data_torch(self, x_tensor: Any) -> None:
        torch = self._torch
        with torch.no_grad():
            n = int(x_tensor.shape[0])
            mean = x_tensor.mean(dim=0)
            self._b_pre.data.copy_(mean)
            centered = x_tensor - mean.unsqueeze(0)
            rms = float(math.sqrt(max(float((centered * centered).mean().item()), 1e-12)))

            gen = torch.Generator(device="cpu")
            gen.manual_seed(self.seed + 101)
            perm = torch.randperm(n, generator=gen).to(x_tensor.device)
            w_dec = torch.empty((self.d_in, self.n_latents), device=x_tensor.device, dtype=torch.float32)

            n_direct = min(n, self.n_latents)
            noise1 = torch.randn((self.d_in, n_direct), generator=gen, dtype=torch.float32).to(x_tensor.device)
            w_dec[:, :n_direct] = centered[perm[:n_direct]].T + (0.10 * rms) * noise1

            if self.n_latents > n_direct:
                rem = self.n_latents - n_direct
                arange_rem = torch.arange(rem, device=x_tensor.device)
                idx_a = perm[arange_rem % n]
                idx_b = perm[(arange_rem * 7 + 3) % n]
                even = (arange_rem % 2) == 0
                scales = torch.where(even, 1.0, 0.5).unsqueeze(1)
                signs = torch.where(even, -1.0, 0.5).unsqueeze(1)
                noise2 = torch.randn((rem, self.d_in), generator=gen, dtype=torch.float32).to(x_tensor.device)
                comb = centered[idx_a] * scales + centered[idx_b] * signs + (0.25 * rms) * noise2
                w_dec[:, n_direct:] = comb.T

            w_dec = w_dec / torch.clamp(torch.linalg.norm(w_dec, dim=0, keepdim=True), min=1e-12)
            enc_scale = 1.0 / math.sqrt(float(self.top_k))
            self._w_dec.data.copy_(w_dec)
            self._w_enc.data.copy_(w_dec * enc_scale)
            self._b_enc.data.zero_()
        self.normalize_decoder_columns()

    def _encode_single_sparse_py(self, row: list[float]) -> tuple[list[float], list[int], list[float], list[float]]:
        d = self.d_in
        b_pre = self._b_pre
        x_c = [row[i] - b_pre[i] for i in range(d)]
        b_enc = self._b_enc
        enc_cols = self._enc_cols
        pre = [_sumprod(x_c, enc_cols[j]) + b_enc[j] for j in range(self.n_latents)]
        idxs, vals = _topk_indices_and_values_py(pre, self.top_k)
        return x_c, idxs, vals, pre

    def _decode_single_sparse_py(self, idxs: list[int], vals: list[float]) -> list[float]:
        d = self.d_in
        out = list(self._b_pre)
        dec_cols = self._dec_cols
        for j, v in zip(idxs, vals):
            col = dec_cols[j]
            for i in range(d):
                out[i] += v * col[i]
        return out

    def encode(self, x: Any, *, as_list: bool = False) -> Any:
        """Encode input matrix (N, d_in) into Top-K non-negative sparse latent matrix (N, n_latents)."""
        if self.backend == "python":
            rows = _to_2d_list(x)
            z_rows: list[list[float]] = []
            for row in rows:
                _, idxs, vals, _ = self._encode_single_sparse_py(row)
                z = [0.0] * self.n_latents
                for j, v in zip(idxs, vals):
                    z[j] = v
                z_rows.append(z)
            return z_rows

        if self.backend == "numpy":
            np = self._np
            arr = np.asarray(x, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[None, :]
            x_c = arr - self._b_pre[None, :]
            pre = x_c @ self._w_enc + self._b_enc[None, :]
            z = self._topk_relu_numpy(pre, self.top_k)
            return z.tolist() if as_list else z

        torch = self._torch
        with torch.no_grad():
            xt = self._to_torch_2d(x)
            pre = (xt - self._b_pre.unsqueeze(0)) @ self._w_enc + self._b_enc.unsqueeze(0)
            z = self._topk_relu_torch(pre, self.top_k)
            out = z.detach().cpu().numpy().astype(self._np.float64) if self._np is not None else z.detach().cpu().tolist()
            if as_list and hasattr(out, "tolist"):
                return out.tolist()
            return out

    def decode(self, z: Any, *, as_list: bool = False) -> Any:
        """Decode sparse latent matrix (N, n_latents) back to residual space (N, d_in)."""
        if self.backend == "python":
            z_rows = _to_2d_list(z)
            out_rows: list[list[float]] = []
            for zr in z_rows:
                idxs = [j for j, v in enumerate(zr) if v != 0.0]
                vals = [zr[j] for j in idxs]
                out_rows.append(self._decode_single_sparse_py(idxs, vals))
            return out_rows

        if self.backend == "numpy":
            np = self._np
            z_arr = np.asarray(z, dtype=np.float64)
            if z_arr.ndim == 1:
                z_arr = z_arr[None, :]
            x_hat = z_arr @ self._w_dec.T + self._b_pre[None, :]
            return x_hat.tolist() if as_list else x_hat

        torch = self._torch
        with torch.no_grad():
            zt = self._to_torch_2d(z)
            x_hat = zt @ self._w_dec.T + self._b_pre.unsqueeze(0)
            out = (
                x_hat.detach().cpu().numpy().astype(self._np.float64)
                if self._np is not None
                else x_hat.detach().cpu().tolist()
            )
            if as_list and hasattr(out, "tolist"):
                return out.tolist()
            return out

    def forward(self, x: Any, *, as_list: bool = False) -> tuple[Any, Any]:
        """Run full encode -> decode pass, returning (x_hat, z)."""
        if self.backend == "python":
            rows = _to_2d_list(x)
            x_hats: list[list[float]] = []
            z_rows: list[list[float]] = []
            for row in rows:
                _, idxs, vals, _ = self._encode_single_sparse_py(row)
                z = [0.0] * self.n_latents
                for j, v in zip(idxs, vals):
                    z[j] = v
                z_rows.append(z)
                x_hats.append(self._decode_single_sparse_py(idxs, vals))
            return x_hats, z_rows

        z = self.encode(x, as_list=False)
        x_hat = self.decode(z, as_list=as_list)
        if as_list and hasattr(z, "tolist"):
            z = z.tolist()
        return x_hat, z

    def steer_activations(
        self,
        x: Any,
        feature_indices: Sequence[int],
        alpha: float,
        *,
        feature_scales: Mapping[int, float] | Sequence[float] | None = None,
        clamp_mode: str = "additive",
    ) -> Any:
        """Apply residual-preserving SAE feature steering on 1D (d_in), 2D (T, d_in), or 3D (1, T, d_in) tensors.

        Uses exact residual preservation:
            z         = encode(x)
            err       = x - decode(z)
            z_steered = intervene(z, feature_indices, alpha, feature_scales)
            x_steered = decode(z_steered) + err
        So alpha == 0.0 is guaranteed to be an exact identity transformation.
        """
        if clamp_mode not in ("additive", "clamp"):
            raise ValueError(f"Unsupported clamp_mode {clamp_mode!r}")

        feats = [int(j) for j in feature_indices]
        for j in feats:
            if not (0 <= j < self.n_latents):
                raise IndexError(f"Steering feature {j} out of range 0..{self.n_latents - 1}")

        scales: dict[int, float] = {}
        if feature_scales is None:
            for j in feats:
                scales[j] = 1.0
        elif isinstance(feature_scales, Mapping):
            for j in feats:
                scales[j] = float(feature_scales.get(j, 1.0))
        else:
            if len(feature_scales) != len(feats):
                raise ValueError("feature_scales sequence length must match feature_indices length")
            for j, s in zip(feats, feature_scales):
                scales[j] = float(s)

        a_val = float(alpha)

        # Preserve original container / rank (1D, 2D, or 3D)
        is_numpy = self._np is not None and isinstance(x, self._np.ndarray)
        if is_numpy:
            np = self._np
            orig_dtype = x.dtype
            orig_shape = x.shape
            if abs(a_val) <= 1e-12 or not feats:
                return x.copy()
            flat_2d = x.reshape(-1, self.d_in).astype(np.float64, copy=False)
            if clamp_mode == "additive":
                delta = np.zeros((self.d_in,), dtype=np.float64)
                for j in feats:
                    col = np.asarray(self.get_decoder_column(j), dtype=np.float64)
                    delta += (a_val * scales[j]) * col
                steered = flat_2d + delta[None, :]
            else:
                z = np.asarray(self.encode(flat_2d), dtype=np.float64)
                x_hat = np.asarray(self.decode(z), dtype=np.float64)
                err = flat_2d - x_hat
                z_mod = z.copy()
                for j in feats:
                    s_j = scales[j]
                    if a_val > 0.0:
                        z_mod[:, j] = np.maximum(z_mod[:, j], a_val * s_j)
                    else:
                        z_mod[:, j] = np.maximum(0.0, z_mod[:, j] + a_val * s_j)
                steered = np.asarray(self.decode(z_mod), dtype=np.float64) + err
            return steered.reshape(orig_shape).astype(orig_dtype, copy=False)

        # Python list / sequence path (supports 1D, 2D, 3D)
        was_1d = isinstance(x, (list, tuple)) and len(x) > 0 and isinstance(x[0], (int, float))
        was_3d = (
            isinstance(x, (list, tuple))
            and len(x) > 0
            and isinstance(x[0], (list, tuple))
            and len(x[0]) > 0
            and isinstance(x[0][0], (list, tuple))
        )
        if was_3d:
            batch_out = []
            for seq in x:
                batch_out.append(
                    self.steer_activations(seq, feats, a_val, feature_scales=scales, clamp_mode=clamp_mode)
                )
            return batch_out

        rows = _to_2d_list(x)
        if abs(a_val) <= 1e-12 or not feats:
            return list(rows[0]) if was_1d else [list(r) for r in rows]

        d = self.d_in
        if clamp_mode == "additive":
            delta = [0.0] * d
            for j in feats:
                col = self.get_decoder_column(j)
                coeff = a_val * scales[j]
                for i in range(d):
                    delta[i] += coeff * col[i]
            steered_rows = [[r[i] + delta[i] for i in range(d)] for r in rows]
        else:
            x_hat_rows, z_rows = self.forward(rows, as_list=True)
            z_mod_rows: list[list[float]] = []
            for zr in z_rows:
                zm = list(zr)
                for j in feats:
                    s_j = scales[j]
                    if a_val > 0.0:
                        zm[j] = max(zm[j], a_val * s_j)
                    else:
                        zm[j] = max(0.0, zm[j] + a_val * s_j)
                z_mod_rows.append(zm)
            steered_hat = self.decode(z_mod_rows, as_list=True)
            steered_rows = [
                [steered_hat[b][i] + (rows[b][i] - x_hat_rows[b][i]) for i in range(d)]
                for b in range(len(rows))
            ]

        return steered_rows[0] if was_1d else steered_rows

    def _topk_relu_numpy(self, pre: Any, k: int) -> Any:
        np = self._np
        n_rows, m = pre.shape
        z = np.zeros_like(pre)
        if k >= m:
            return np.maximum(pre, 0.0)
        part = np.argpartition(pre, -k, axis=1)[:, -k:]
        row_idx = np.arange(n_rows)[:, None]
        top_vals = np.maximum(pre[row_idx, part], 0.0)
        z[row_idx, part] = top_vals
        return z

    def _topk_relu_torch(self, pre: Any, k: int) -> Any:
        torch = self._torch
        m = int(pre.shape[1])
        if k >= m:
            return torch.relu(pre)
        top_vals, top_idx = torch.topk(pre, k=k, dim=1)
        z = torch.zeros_like(pre)
        z.scatter_(1, top_idx, torch.relu(top_vals))
        return z

    def _to_torch_2d(self, x: Any) -> Any:
        torch = self._torch
        if isinstance(x, torch.Tensor):
            t = x.to(device=self.device, dtype=torch.float32)
        elif self._np is not None and isinstance(x, self._np.ndarray):
            t = torch.from_numpy(x.astype(self._np.float32, copy=False)).to(self.device)
        else:
            t = torch.tensor(_to_2d_list(x), dtype=torch.float32, device=self.device)
        if t.ndim == 1:
            t = t.unsqueeze(0)
        return t

    def fit(
        self,
        x: Any,
        *,
        steps: int = 500,
        batch_size: int = 64,
        lr: float = 3e-3,
        init_from_data: bool = True,
        resample_dead: bool = True,
    ) -> dict[str, Any]:
        """Train Top-K SAE with orthogonal decoder gradient projection, unit-norm columns, and AuxK revival."""
        n_steps = int(steps)
        if n_steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}")
        bs = max(1, int(batch_size))
        lr_val = float(lr)
        if lr_val <= 0.0:
            raise ValueError(f"lr must be > 0, got {lr}")

        if self.backend == "python":
            loss_history = self._fit_python(
                x, steps=n_steps, batch_size=bs, lr=lr_val, init_from_data=init_from_data, resample_dead=resample_dead
            )
        elif self.backend == "numpy":
            loss_history = self._fit_numpy(
                x, steps=n_steps, batch_size=bs, lr=lr_val, init_from_data=init_from_data, resample_dead=resample_dead
            )
        else:
            loss_history = self._fit_torch(
                x, steps=n_steps, batch_size=bs, lr=lr_val, init_from_data=init_from_data, resample_dead=resample_dead
            )

        metrics = self.evaluate(x)
        metrics["steps_trained"] = self._steps_trained
        metrics["resample_events"] = self._resample_events
        metrics["initial_loss"] = round(float(loss_history[0]), 6) if loss_history else 0.0
        metrics["final_loss"] = round(float(loss_history[-1]), 6) if loss_history else 0.0
        metrics["loss_curve_samples"] = [round(float(v), 6) for v in loss_history]
        return metrics

    def _fit_python(
        self,
        x: Any,
        *,
        steps: int,
        batch_size: int,
        lr: float,
        init_from_data: bool,
        resample_dead: bool,
    ) -> list[float]:
        rows = _to_2d_list(x)
        n = len(rows)
        if n == 0:
            raise ValueError("Cannot fit TopKSparseAutoencoder on empty dataset")
        if len(rows[0]) != self.d_in:
            raise ValueError(f"Expected feature dim {self.d_in}, got {len(rows[0])}")

        if init_from_data and self._steps_trained == 0:
            self._init_from_data_python(rows)

        d = self.d_in
        m = self.n_latents
        eff_bs = min(batch_size, n)
        rng = random.Random(self.seed + self._steps_trained + 7)
        dead_thresh = min(self.dead_steps_threshold, max(4, steps // 5))
        resample_steps = {steps // 3, (2 * steps) // 3} if (resample_dead and steps >= 6) else set()

        # Sparse Adam moment tables keyed by latent index (only active latents are touched per step)
        b1, b2, eps = 0.9, 0.999, 1e-8
        m_enc = [[0.0] * d for _ in range(m)]
        v_enc = [[0.0] * d for _ in range(m)]
        m_dec = [[0.0] * d for _ in range(m)]
        v_dec = [[0.0] * d for _ in range(m)]
        m_benc = [0.0] * m
        v_benc = [0.0] * m
        t_lat = [0] * m
        m_bpre = [0.0] * d
        v_bpre = [0.0] * d

        loss_samples: list[float] = []
        sample_stride = max(1, steps // 10)
        order = list(range(n))
        cursor = n

        for step in range(1, steps + 1):
            if cursor + eff_bs > n:
                rng.shuffle(order)
                cursor = 0
            batch_ids = order[cursor : cursor + eff_bs]
            cursor += eff_bs

            # Cosine LR schedule down to 15% of base lr
            progress = (step - 1) / float(max(steps - 1, 1))
            step_lr = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * progress)))

            scale = 2.0 / float(eff_bs * d)
            g_dec_map: dict[int, list[float]] = {}
            g_enc_map: dict[int, list[float]] = {}
            g_benc_map: dict[int, float] = {}
            g_bpre = [0.0] * d
            batch_mse_sum = 0.0
            fired_in_batch: set[int] = set()
            worst_err_sq = -1.0
            worst_res: list[float] | None = None

            dec_cols = self._dec_cols
            enc_cols = self._enc_cols

            for idx in batch_ids:
                row = rows[idx]
                x_c, act_idx, act_val, _ = self._encode_single_sparse_py(row)
                x_hat = self._decode_single_sparse_py(act_idx, act_val)
                err = [x_hat[i] - row[i] for i in range(d)]
                err_sq = _sumprod(err, err)
                batch_mse_sum += err_sq / float(d)
                if err_sq > worst_err_sq:
                    worst_err_sq = err_sq
                    worst_res = [-e for e in err]

                g_x = [scale * e for e in err]
                for i in range(d):
                    g_bpre[i] += g_x[i]

                for j, z_val in zip(act_idx, act_val):
                    fired_in_batch.add(j)
                    d_col = dec_cols[j]
                    gd = g_dec_map.get(j)
                    if gd is None:
                        gd = [0.0] * d
                        g_dec_map[j] = gd
                    for i in range(d):
                        gd[i] += g_x[i] * z_val

                    g_z = _sumprod(g_x, d_col)
                    ge = g_enc_map.get(j)
                    if ge is None:
                        ge = [0.0] * d
                        g_enc_map[j] = ge
                    for i in range(d):
                        ge[i] += g_z * x_c[i]
                    g_benc_map[j] = g_benc_map.get(j, 0.0) + g_z

            # Correct b_pre gradient for centering term -sum_j g_benc[j] * W_enc[:, j]
            for j, gb in g_benc_map.items():
                ec = enc_cols[j]
                for i in range(d):
                    g_bpre[i] -= gb * ec[i]

            # Update dead-latent counters
            for j in range(m):
                if j in fired_in_batch:
                    self._steps_since_fired[j] = 0
                    self._train_fire_counts[j] += 1
                else:
                    self._steps_since_fired[j] += 1

            # Sparse Adam step on active latents only
            for j in fired_in_batch:
                t_lat[j] += 1
                tj = t_lat[j]
                bc1 = 1.0 - (b1 ** tj)
                bc2 = 1.0 - (b2 ** tj)

                # Orthogonal projection of decoder gradient along current unit decoder column
                d_col = dec_cols[j]
                gd = g_dec_map[j]
                proj = _sumprod(gd, d_col)
                md = m_dec[j]
                vd = v_dec[j]
                for i in range(d):
                    g_orth = gd[i] - proj * d_col[i]
                    md[i] = b1 * md[i] + (1.0 - b1) * g_orth
                    vd[i] = b2 * vd[i] + (1.0 - b2) * (g_orth * g_orth)
                    d_col[i] -= step_lr * (md[i] / bc1) / (math.sqrt(vd[i] / bc2) + eps)
                dec_cols[j] = _normalize_vec_py(d_col, self._rng)

                # Encoder weights
                e_col = enc_cols[j]
                ge = g_enc_map[j]
                me = m_enc[j]
                ve = v_enc[j]
                for i in range(d):
                    me[i] = b1 * me[i] + (1.0 - b1) * ge[i]
                    ve[i] = b2 * ve[i] + (1.0 - b2) * (ge[i] * ge[i])
                    e_col[i] -= step_lr * (me[i] / bc1) / (math.sqrt(ve[i] / bc2) + eps)

                # Encoder bias
                gb = g_benc_map[j]
                m_benc[j] = b1 * m_benc[j] + (1.0 - b1) * gb
                v_benc[j] = b2 * v_benc[j] + (1.0 - b2) * (gb * gb)
                self._b_enc[j] -= step_lr * (m_benc[j] / bc1) / (math.sqrt(v_benc[j] / bc2) + eps)

            # Adam update on b_pre
            bc1_p = 1.0 - (b1 ** step)
            bc2_p = 1.0 - (b2 ** step)
            for i in range(d):
                m_bpre[i] = b1 * m_bpre[i] + (1.0 - b1) * g_bpre[i]
                v_bpre[i] = b2 * v_bpre[i] + (1.0 - b2) * (g_bpre[i] * g_bpre[i])
                self._b_pre[i] -= (0.25 * step_lr) * (m_bpre[i] / bc1_p) / (math.sqrt(v_bpre[i] / bc2_p) + eps)

            # Periodic dead-latent resampling toward highest reconstruction residuals
            if step in resample_steps and worst_res is not None:
                dead_ids = [j for j in range(m) if self._steps_since_fired[j] >= dead_thresh]
                if dead_ids:
                    enc_scale = 1.0 / math.sqrt(float(self.top_k))
                    for j in dead_ids:
                        src_row = rows[rng.randrange(n)]
                        cand = [
                            0.6 * worst_res[i] + 0.4 * (src_row[i] - self._b_pre[i]) + rng.gauss(0.0, 0.05)
                            for i in range(d)
                        ]
                        col = _normalize_vec_py(cand, rng)
                        dec_cols[j] = col
                        enc_cols[j] = [v * enc_scale for v in col]
                        self._b_enc[j] = 0.0
                        m_enc[j] = [0.0] * d
                        v_enc[j] = [0.0] * d
                        m_dec[j] = [0.0] * d
                        v_dec[j] = [0.0] * d
                        m_benc[j] = 0.0
                        v_benc[j] = 0.0
                        t_lat[j] = 0
                        self._steps_since_fired[j] = 0
                    self._resample_events += 1

            self._steps_trained += 1
            mean_mse = batch_mse_sum / float(eff_bs)
            if step == 1 or step == steps or (step % sample_stride == 0):
                loss_samples.append(mean_mse)

        self.normalize_decoder_columns()
        return loss_samples

    def _fit_numpy(
        self,
        x: Any,
        *,
        steps: int,
        batch_size: int,
        lr: float,
        init_from_data: bool,
        resample_dead: bool,
    ) -> list[float]:
        np = self._np
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        n, d = arr.shape
        if n == 0:
            raise ValueError("Cannot fit TopKSparseAutoencoder on empty dataset")
        if d != self.d_in:
            raise ValueError(f"Expected feature dim {self.d_in}, got {d}")

        if init_from_data and self._steps_trained == 0:
            self._init_from_data_numpy(arr)

        m = self.n_latents
        eff_bs = min(batch_size, n)
        gen = np.random.default_rng(self.seed + self._steps_trained + 7)
        dead_thresh = min(self.dead_steps_threshold, max(5, steps // 5))
        resample_steps = {steps // 3, (2 * steps) // 3} if (resample_dead and steps >= 10) else set()

        b1, b2, eps = 0.9, 0.999, 1e-8
        m_wenc = np.zeros_like(self._w_enc)
        v_wenc = np.zeros_like(self._w_enc)
        m_wdec = np.zeros_like(self._w_dec)
        v_wdec = np.zeros_like(self._w_dec)
        m_benc = np.zeros_like(self._b_enc)
        v_benc = np.zeros_like(self._b_enc)
        m_bpre = np.zeros_like(self._b_pre)
        v_bpre = np.zeros_like(self._b_pre)

        steps_since = np.asarray(self._steps_since_fired, dtype=np.int64)
        fire_counts = np.asarray(self._train_fire_counts, dtype=np.int64)

        loss_samples: list[float] = []
        sample_stride = max(1, steps // 10)
        order = gen.permutation(n)
        cursor = 0

        for step in range(1, steps + 1):
            if cursor + eff_bs > n:
                order = gen.permutation(n)
                cursor = 0
            xb = arr[order[cursor : cursor + eff_bs]]
            cursor += eff_bs

            progress = (step - 1) / float(max(steps - 1, 1))
            step_lr = lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * progress)))

            xc = xb - self._b_pre[None, :]
            pre = xc @ self._w_enc + self._b_enc[None, :]
            z = self._topk_relu_numpy(pre, self.top_k)
            x_hat = z @ self._w_dec.T + self._b_pre[None, :]

            err = x_hat - xb
            mse = float(np.mean(err * err))

            g_x = (2.0 / float(eff_bs * d)) * err
            g_wdec = g_x.T @ z
            g_z = g_x @ self._w_dec
            g_pre = g_z * (z > 0.0)
            g_wenc = xc.T @ g_pre
            g_benc = np.sum(g_pre, axis=0)
            g_bpre = np.sum(g_x, axis=0) - (self._w_enc @ g_benc)

            # AuxK auxiliary dead-latent reconstruction of residual error
            dead_mask = steps_since >= dead_thresh
            n_dead = int(np.sum(dead_mask))
            if self.aux_k_coeff > 0.0 and n_dead > 0:
                k_aux = min(2 * self.top_k, n_dead)
                pre_dead = np.where(dead_mask[None, :], pre, -1e9)
                z_aux = self._topk_relu_numpy(pre_dead, k_aux)
                if float(np.max(z_aux)) > 0.0:
                    target_res = -err
                    e_hat_aux = z_aux @ self._w_dec.T
                    err_aux = e_hat_aux - target_res
                    g_x_aux = (self.aux_k_coeff * 2.0 / float(eff_bs * d)) * err_aux
                    g_wdec += g_x_aux.T @ z_aux
                    g_pre_aux = (g_x_aux @ self._w_dec) * (z_aux > 0.0)
                    g_wenc += xc.T @ g_pre_aux
                    g_benc += np.sum(g_pre_aux, axis=0)

            # Orthogonal decoder gradient projection
            proj = np.sum(g_wdec * self._w_dec, axis=0, keepdims=True)
            g_wdec = g_wdec - proj * self._w_dec

            bc1 = 1.0 - (b1 ** step)
            bc2 = 1.0 - (b2 ** step)

            # Adam updates
            m_wdec = b1 * m_wdec + (1.0 - b1) * g_wdec
            v_wdec = b2 * v_wdec + (1.0 - b2) * (g_wdec * g_wdec)
            self._w_dec -= step_lr * (m_wdec / bc1) / (np.sqrt(v_wdec / bc2) + eps)
            self.normalize_decoder_columns()

            m_wenc = b1 * m_wenc + (1.0 - b1) * g_wenc
            v_wenc = b2 * v_wenc + (1.0 - b2) * (g_wenc * g_wenc)
            self._w_enc -= step_lr * (m_wenc / bc1) / (np.sqrt(v_wenc / bc2) + eps)

            m_benc = b1 * m_benc + (1.0 - b1) * g_benc
            v_benc = b2 * v_benc + (1.0 - b2) * (g_benc * g_benc)
            self._b_enc -= step_lr * (m_benc / bc1) / (np.sqrt(v_benc / bc2) + eps)

            m_bpre = b1 * m_bpre + (1.0 - b1) * g_bpre
            v_bpre = b2 * v_bpre + (1.0 - b2) * (g_bpre * g_bpre)
            self._b_pre -= (0.25 * step_lr) * (m_bpre / bc1) / (np.sqrt(v_bpre / bc2) + eps)

            fired = np.any(z > 0.0, axis=0)
            steps_since = np.where(fired, 0, steps_since + 1)
            fire_counts += fired.astype(np.int64)

            if step in resample_steps:
                dead_ids = np.flatnonzero(steps_since >= dead_thresh)
                if dead_ids.size > 0:
                    row_err_sq = np.sum(err * err, axis=1)
                    probs = row_err_sq / max(float(np.sum(row_err_sq)), 1e-12)
                    chosen = gen.choice(eff_bs, size=dead_ids.size, replace=True, p=probs)
                    res_dirs = -err[chosen].T + gen.normal(0.0, 0.05, size=(d, dead_ids.size))
                    res_dirs /= np.maximum(np.linalg.norm(res_dirs, axis=0, keepdims=True), 1e-12)
                    alive_mask = ~dead_mask
                    mean_enc_norm = (
                        float(np.mean(np.linalg.norm(self._w_enc[:, alive_mask], axis=0)))
                        if bool(np.any(alive_mask))
                        else (1.0 / math.sqrt(float(self.top_k)))
                    )
                    self._w_dec[:, dead_ids] = res_dirs
                    self._w_enc[:, dead_ids] = res_dirs * (0.5 * mean_enc_norm)
                    self._b_enc[dead_ids] = 0.0
                    m_wdec[:, dead_ids] = 0.0
                    v_wdec[:, dead_ids] = 0.0
                    m_wenc[:, dead_ids] = 0.0
                    v_wenc[:, dead_ids] = 0.0
                    m_benc[dead_ids] = 0.0
                    v_benc[dead_ids] = 0.0
                    steps_since[dead_ids] = 0
                    self._resample_events += 1

            self._steps_trained += 1
            if step == 1 or step == steps or (step % sample_stride == 0):
                loss_samples.append(mse)

        self._steps_since_fired = [int(v) for v in steps_since.tolist()]
        self._train_fire_counts = [int(v) for v in fire_counts.tolist()]
        self.normalize_decoder_columns()
        return loss_samples

    def _fit_torch(
        self,
        x: Any,
        *,
        steps: int,
        batch_size: int,
        lr: float,
        init_from_data: bool,
        resample_dead: bool,
    ) -> list[float]:
        torch = self._torch
        xt = self._to_torch_2d(x)
        n, d = int(xt.shape[0]), int(xt.shape[1])
        if n == 0:
            raise ValueError("Cannot fit TopKSparseAutoencoder on empty dataset")
        if d != self.d_in:
            raise ValueError(f"Expected feature dim {self.d_in}, got {d}")

        if init_from_data and self._steps_trained == 0:
            self._init_from_data_torch(xt)

        eff_bs = min(batch_size, n)
        dead_thresh = min(self.dead_steps_threshold, max(5, steps // 5))
        resample_steps = {steps // 3, (2 * steps) // 3} if (resample_dead and steps >= 10) else set()

        opt = torch.optim.Adam(
            [
                {"params": [self._w_enc, self._w_dec, self._b_enc], "lr": lr},
                {"params": [self._b_pre], "lr": 0.25 * lr},
            ]
        )

        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.seed + self._steps_trained + 7)
        steps_since = torch.tensor(self._steps_since_fired, dtype=torch.long, device=self.device)
        fire_counts = torch.tensor(self._train_fire_counts, dtype=torch.long, device=self.device)

        loss_samples: list[float] = []
        sample_stride = max(1, steps // 10)
        order = torch.randperm(n, generator=gen).to(self.device)
        cursor = 0

        for step in range(1, steps + 1):
            if cursor + eff_bs > n:
                order = torch.randperm(n, generator=gen).to(self.device)
                cursor = 0
            xb = xt[order[cursor : cursor + eff_bs]]
            cursor += eff_bs

            progress = (step - 1) / float(max(steps - 1, 1))
            lr_mult = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * progress))
            opt.param_groups[0]["lr"] = lr * lr_mult
            opt.param_groups[1]["lr"] = 0.25 * lr * lr_mult

            opt.zero_grad(set_to_none=True)
            xc = xb - self._b_pre.unsqueeze(0)
            pre = xc @ self._w_enc + self._b_enc.unsqueeze(0)
            z = self._topk_relu_torch(pre, self.top_k)
            x_hat = z @ self._w_dec.T + self._b_pre.unsqueeze(0)
            mse_loss = torch.mean((x_hat - xb) ** 2)
            loss = mse_loss

            dead_mask = steps_since >= dead_thresh
            n_dead = int(dead_mask.sum().item())
            if self.aux_k_coeff > 0.0 and n_dead > 0:
                k_aux = min(2 * self.top_k, n_dead)
                pre_dead = torch.where(dead_mask.unsqueeze(0), pre, torch.full_like(pre, -1e9))
                z_aux = self._topk_relu_torch(pre_dead, k_aux)
                if float(z_aux.max().item()) > 0.0:
                    residual = (xb - x_hat).detach()
                    e_hat_aux = z_aux @ self._w_dec.T
                    aux_loss = torch.mean((e_hat_aux - residual) ** 2)
                    loss = loss + self.aux_k_coeff * aux_loss

            loss.backward()

            # Remove parallel gradient component on decoder columns
            with torch.no_grad():
                if self._w_dec.grad is not None:
                    proj = (self._w_dec.grad * self._w_dec.data).sum(dim=0, keepdim=True)
                    self._w_dec.grad.sub_(proj * self._w_dec.data)

            opt.step()
            self.normalize_decoder_columns()

            with torch.no_grad():
                fired = (z > 0.0).any(dim=0)
                steps_since = torch.where(fired, torch.zeros_like(steps_since), steps_since + 1)
                fire_counts.add_(fired.long())

                if step in resample_steps:
                    dead_ids = torch.nonzero(steps_since >= dead_thresh, as_tuple=False).flatten()
                    if dead_ids.numel() > 0:
                        err = xb - x_hat
                        row_err_sq = (err * err).sum(dim=1).clamp_min(1e-12)
                        probs = (row_err_sq / row_err_sq.sum()).detach().cpu()
                        chosen = torch.multinomial(probs, int(dead_ids.numel()), replacement=True, generator=gen).to(
                            self.device
                        )
                        noise = torch.randn((d, int(dead_ids.numel())), generator=gen, dtype=torch.float32).to(
                            self.device
                        )
                        res_dirs = err[chosen].T + 0.05 * noise
                        res_dirs = res_dirs / torch.clamp(torch.linalg.norm(res_dirs, dim=0, keepdim=True), min=1e-12)
                        alive_mask = ~dead_mask
                        mean_enc_norm = (
                            float(torch.linalg.norm(self._w_enc.data[:, alive_mask], dim=0).mean().item())
                            if bool(alive_mask.any().item())
                            else (1.0 / math.sqrt(float(self.top_k)))
                        )
                        self._w_dec.data[:, dead_ids] = res_dirs
                        self._w_enc.data[:, dead_ids] = res_dirs * (0.5 * mean_enc_norm)
                        self._b_enc.data[dead_ids] = 0.0
                        steps_since[dead_ids] = 0
                        self._resample_events += 1

            self._steps_trained += 1
            if step == 1 or step == steps or (step % sample_stride == 0):
                loss_samples.append(float(mse_loss.item()))

        self._steps_since_fired = [int(v) for v in steps_since.detach().cpu().tolist()]
        self._train_fire_counts = [int(v) for v in fire_counts.detach().cpu().tolist()]
        self.normalize_decoder_columns()
        return loss_samples

    def evaluate(self, x: Any) -> dict[str, Any]:
        """Compute L0, MSE, R^2, explained variance, cosine reconstruction, dead latents, and decoder norm audit."""
        norms = self.decoder_column_norms()
        norm_min = min(norms) if norms else 0.0
        norm_max = max(norms) if norms else 0.0
        norm_max_err = max(abs(v - 1.0) for v in norms) if norms else 0.0

        if self.backend == "python":
            rows = _to_2d_list(x)
            n = len(rows)
            if n == 0:
                raise ValueError("Cannot evaluate on empty dataset")
            d = self.d_in
            mean_x = [sum(rows[i][c] for i in range(n)) / float(n) for c in range(d)]

            sse = 0.0
            sst = 0.0
            l0_vals: list[int] = []
            cos_vals: list[float] = []
            eval_fire_counts = [0] * self.n_latents
            err_sum_vec = [0.0] * d

            for row in rows:
                _, act_idx, act_val, _ = self._encode_single_sparse_py(row)
                x_hat = self._decode_single_sparse_py(act_idx, act_val)
                l0_vals.append(len(act_idx))
                for j in act_idx:
                    eval_fire_counts[j] += 1
                err_row = [row[c] - x_hat[c] for c in range(d)]
                diff_mu = [row[c] - mean_x[c] for c in range(d)]
                sse += _sumprod(err_row, err_row)
                sst += _sumprod(diff_mu, diff_mu)
                for c in range(d):
                    err_sum_vec[c] += err_row[c]
                cos_vals.append(vector_cosine_similarity(row, x_hat))

            mse = sse / float(n * d)
            baseline_var = sst / float(n * d)
            err_mean_sq = _sumprod(err_sum_vec, err_sum_vec) / float(n * n * d)
            err_var = max(0.0, mse - err_mean_sq)
            r2 = 1.0 - (sse / max(sst, 1e-12))
            explained_var = 1.0 - (err_var / max(baseline_var, 1e-12))
            dead_count = sum(1 for c in eval_fire_counts if c == 0)
            train_dead = sum(1 for c in self._train_fire_counts if c == 0)
            return {
                "backend": self.backend,
                "device": self.device,
                "n_samples": n,
                "d_in": self.d_in,
                "n_latents": self.n_latents,
                "expansion": self.expansion,
                "target_top_k": self.top_k,
                "mse": round(mse, 6),
                "baseline_variance": round(baseline_var, 6),
                "r2": round(r2, 6),
                "explained_variance": round(explained_var, 6),
                "cosine_similarity_mean": round(sum(cos_vals) / float(n), 6),
                "mean_l0": round(sum(l0_vals) / float(n), 4),
                "min_l0": min(l0_vals),
                "max_l0": max(l0_vals),
                "dead_latent_count": dead_count,
                "active_latent_count": self.n_latents - dead_count,
                "dead_latent_pct": round(100.0 * dead_count / float(self.n_latents), 2),
                "training_dead_latent_count": train_dead,
                "training_dead_latent_pct": round(100.0 * train_dead / float(self.n_latents), 2),
                "decoder_norm_min": round(norm_min, 6),
                "decoder_norm_max": round(norm_max, 6),
                "decoder_norm_max_err": round(norm_max_err, 8),
            }

        # Vectorized NumPy evaluation (used for both numpy and torch backends)
        np = self._np
        arr = np.asarray(x.detach().cpu().numpy() if hasattr(x, "detach") else x, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        n = int(arr.shape[0])
        if n == 0:
            raise ValueError("Cannot evaluate on empty dataset")

        x_hat, z = self.forward(arr, as_list=False)
        x_hat_np = np.asarray(x_hat, dtype=np.float64)
        z_np = np.asarray(z, dtype=np.float64)

        err = arr - x_hat_np
        mse = float(np.mean(err * err))
        centered = arr - np.mean(arr, axis=0, keepdims=True)
        baseline_var = float(np.mean(centered * centered))
        err_centered = err - np.mean(err, axis=0, keepdims=True)
        err_var = float(np.mean(err_centered * err_centered))
        r2 = 1.0 - (mse / max(baseline_var, 1e-12))
        explained_var = 1.0 - (err_var / max(baseline_var, 1e-12))

        x_norms = np.maximum(np.linalg.norm(arr, axis=1), 1e-12)
        xh_norms = np.maximum(np.linalg.norm(x_hat_np, axis=1), 1e-12)
        cos_mean = float(np.mean(np.sum(arr * x_hat_np, axis=1) / (x_norms * xh_norms)))

        active_mask = z_np > 0.0
        l0_per_row = np.sum(active_mask, axis=1)
        fired_per_latent = np.sum(active_mask, axis=0)
        dead_count = int(np.sum(fired_per_latent == 0))
        train_dead = sum(1 for c in self._train_fire_counts if c == 0)

        return {
            "backend": self.backend,
            "device": self.device,
            "n_samples": n,
            "d_in": self.d_in,
            "n_latents": self.n_latents,
            "expansion": self.expansion,
            "target_top_k": self.top_k,
            "mse": round(mse, 6),
            "baseline_variance": round(baseline_var, 6),
            "r2": round(r2, 6),
            "explained_variance": round(explained_var, 6),
            "cosine_similarity_mean": round(max(-1.0, min(1.0, cos_mean)), 6),
            "mean_l0": round(float(np.mean(l0_per_row)), 4),
            "min_l0": int(np.min(l0_per_row)),
            "max_l0": int(np.max(l0_per_row)),
            "dead_latent_count": dead_count,
            "active_latent_count": self.n_latents - dead_count,
            "dead_latent_pct": round(100.0 * dead_count / float(self.n_latents), 2),
            "training_dead_latent_count": train_dead,
            "training_dead_latent_pct": round(100.0 * train_dead / float(self.n_latents), 2),
            "decoder_norm_min": round(norm_min, 6),
            "decoder_norm_max": round(norm_max, 6),
            "decoder_norm_max_err": round(norm_max_err, 8),
        }


def score_monosemantic_features(
    latents: Any,
    labels: Sequence[str],
    *,
    examples: Sequence[str | Mapping[str, Any]] | None = None,
    target_classes: Sequence[str] | None = None,
    activation_threshold: float | None = None,
    top_k_features_per_class: int = 5,
    top_k_examples_per_feature: int = 3,
    min_fires: int = 1,
) -> dict[str, Any]:
    """Score per-latent monosemanticity (precision, recall, F1, selectivity ratio, top examples) per class.

    Works on Bangla dialects (Barishal, Chittagong, Mymensingh, Noakhali, Sylhet), Sense mode/script tags
    (<bn>, <dialect>, <mix>, <fix>, <roman>), or any discrete concept taxonomy.
    """
    z_rows = _to_2d_list(latents)
    n = len(z_rows)
    if n == 0:
        raise ValueError("latents must be nonempty")
    if len(labels) != n:
        raise ValueError(f"labels length ({len(labels)}) must match latents rows ({n})")
    if examples is not None and len(examples) != n:
        raise ValueError(f"examples length ({len(examples)}) must match latents rows ({n})")
    m = len(z_rows[0])

    str_labels = [str(lbl) for lbl in labels]
    if target_classes is not None:
        classes = [str(c) for c in target_classes]
    else:
        seen: list[str] = []
        for lbl in str_labels:
            if lbl and lbl not in seen:
                seen.append(lbl)
        classes = sorted(seen)

    class_indices: dict[str, list[int]] = {c: [] for c in classes}
    for i, lbl in enumerate(str_labels):
        if lbl in class_indices:
            class_indices[lbl].append(i)

    # Pre-transpose columns for fast O(M * N) scoring in pure Python
    per_class_candidates: dict[str, list[dict[str, Any]]] = {c: [] for c in classes}
    monosemantic_latents_ge_05: set[int] = set()
    monosemantic_counts_by_class: dict[str, int] = {c: 0 for c in classes}

    for j in range(m):
        col = [z_rows[i][j] for i in range(n)]
        max_val = max(col)
        if max_val <= 1e-12:
            continue

        thresh = float(activation_threshold) if activation_threshold is not None else max(1e-8, 0.10 * max_val)
        fired_indices = [i for i, v in enumerate(col) if v > thresh]
        total_fires = len(fired_indices)
        if total_fires < min_fires:
            continue

        total_act_sum = sum(col)
        fired_by_label: dict[str, int] = Counter(str_labels[i] for i in fired_indices)
        act_sum_by_label: dict[str, float] = {}
        active_act_sum_by_label: dict[str, float] = {}
        for i, v in enumerate(col):
            if v > 0.0:
                lbl = str_labels[i]
                act_sum_by_label[lbl] = act_sum_by_label.get(lbl, 0.0) + v
                if v > thresh:
                    active_act_sum_by_label[lbl] = active_act_sum_by_label.get(lbl, 0.0) + v

        # Top firing examples for latent j
        top_idx = heapq.nlargest(top_k_examples_per_feature, fired_indices, key=lambda i: col[i])
        top_ex_list: list[dict[str, Any]] = []
        for i in top_idx:
            entry: dict[str, Any] = {
                "index": i,
                "label": str_labels[i],
                "activation": round(col[i], 5),
            }
            if examples is not None:
                ex = examples[i]
                if isinstance(ex, Mapping):
                    entry["text"] = str(ex.get("text", ex.get("src", "")))
                    if "mode" in ex:
                        entry["mode"] = str(ex["mode"])
                    if "region" in ex:
                        entry["region"] = str(ex["region"])
                else:
                    entry["text"] = str(ex)
            top_ex_list.append(entry)

        for c in classes:
            n_c = len(class_indices[c])
            if n_c == 0:
                continue
            tp = fired_by_label.get(c, 0)
            if tp == 0:
                continue
            fp = total_fires - tp
            fn = n_c - tp
            prec = tp / float(tp + fp)
            rec = tp / float(tp + fn)
            f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0

            in_sum = act_sum_by_label.get(c, 0.0)
            out_sum = max(0.0, total_act_sum - in_sum)
            n_out = max(1, n - n_c)
            mean_in = in_sum / float(n_c)
            mean_out = out_sum / float(n_out)
            mean_active_in = active_act_sum_by_label.get(c, 0.0) / float(tp)
            sel_ratio = mean_in / (mean_out + 1e-3) if mean_in > 0.0 else 0.0
            purity = mean_in / max(mean_in + mean_out, 1e-12)

            if f1 >= 0.50:
                monosemantic_counts_by_class[c] += 1
                monosemantic_latents_ge_05.add(j)

            per_class_candidates[c].append(
                {
                    "latent_id": j,
                    "class": c,
                    "precision": round(prec, 5),
                    "recall": round(rec, 5),
                    "f1": round(f1, 5),
                    "selectivity_ratio": round(min(sel_ratio, 10000.0), 4),
                    "activation_purity": round(purity, 5),
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "fire_count": total_fires,
                    "mean_act_in_class": round(mean_in, 5),
                    "mean_act_out_of_class": round(mean_out, 5),
                    "mean_active_in_class": round(mean_active_in, 5),
                    "threshold": round(thresh, 6),
                    "top_examples": top_ex_list,
                }
            )

    per_class_out: dict[str, dict[str, Any]] = {}
    best_f1s: list[float] = []
    best_precs: list[float] = []
    best_recs: list[float] = []
    best_sels: list[float] = []

    for c in classes:
        cands = per_class_candidates[c]
        cands.sort(key=lambda r: (r["f1"], r["selectivity_ratio"], r["precision"], -r["latent_id"]), reverse=True)
        top_feats = cands[:top_k_features_per_class]
        if top_feats:
            best = top_feats[0]
            best_f1s.append(best["f1"])
            best_precs.append(best["precision"])
            best_recs.append(best["recall"])
            best_sels.append(best["selectivity_ratio"])
            per_class_out[c] = {
                "n_examples": len(class_indices[c]),
                "best_latent": best["latent_id"],
                "best_f1": best["f1"],
                "best_precision": best["precision"],
                "best_recall": best["recall"],
                "best_selectivity_ratio": best["selectivity_ratio"],
                "monosemantic_count_f1_ge_05": monosemantic_counts_by_class[c],
                "top_features": top_feats,
            }
        else:
            best_f1s.append(0.0)
            best_precs.append(0.0)
            best_recs.append(0.0)
            best_sels.append(0.0)
            per_class_out[c] = {
                "n_examples": len(class_indices[c]),
                "best_latent": None,
                "best_f1": 0.0,
                "best_precision": 0.0,
                "best_recall": 0.0,
                "best_selectivity_ratio": 0.0,
                "monosemantic_count_f1_ge_05": 0,
                "top_features": [],
            }

    n_cls = max(len(classes), 1)
    return {
        "n_examples": n,
        "n_latents": m,
        "classes": classes,
        "class_counts": {c: len(class_indices[c]) for c in classes},
        "per_class": per_class_out,
        "summary": {
            "macro_best_f1": round(sum(best_f1s) / float(n_cls), 5),
            "min_class_best_f1": round(min(best_f1s), 5) if best_f1s else 0.0,
            "max_class_best_f1": round(max(best_f1s), 5) if best_f1s else 0.0,
            "mean_best_precision": round(sum(best_precs) / float(n_cls), 5),
            "mean_best_recall": round(sum(best_recs) / float(n_cls), 5),
            "mean_best_selectivity_ratio": round(sum(best_sels) / float(n_cls), 4),
            "total_monosemantic_features_f1_ge_05": sum(monosemantic_counts_by_class.values()),
            "unique_monosemantic_latents_f1_ge_05": len(monosemantic_latents_ge_05),
        },
    }


def evaluate_causal_steering(
    sae: TopKSparseAutoencoder,
    examples: Sequence[Mapping[str, Any]],
    target_features: Mapping[str, Sequence[int]],
    forward_fn: Callable[[Any, Mapping[str, Any]], Mapping[str, Any]],
    *,
    alphas: Sequence[float] = DEFAULT_STEERING_ALPHAS,
    feature_scales: Mapping[int, float] | None = None,
    clamp_mode: str = "additive",
    regions: Sequence[str] = BANGLA_DIALECTS,
    max_qualitative: int = 5,
) -> dict[str, Any]:
    """Quantify causal dialect steering at Loop 2 across alpha sweep before Loops 3->4.

    Each item in `examples` must provide:
      - "hidden": Loop-2 activation tensor/list (1D, 2D, or 3D)
      - "source_region": ground-truth source dialect string
      - optional "target_region": specific target dialect (if omitted, sweeps all regions != source_region)
      - optional "source_text" / "standard_bangla": metadata for qualitative examples

    `forward_fn(h_steered, example)` runs Loops 3->4 (and decoder when available) and returns a dict with:
      - "region_logits": dict[region, float]
      - optional "decoded_text": str (for character n-gram cosine semantic preservation)
      - optional "semantic_embedding": 1D float vector (for Loop-4 representation cosine preservation)
    """
    sorted_alphas = sorted({float(a) for a in alphas})
    if 0.0 not in sorted_alphas:
        sorted_alphas = sorted([0.0, *sorted_alphas])

    region_list = [str(r) for r in regions]
    trials: list[tuple[Mapping[str, Any], str, list[int]]] = []
    for ex in examples:
        src_reg = str(ex["source_region"])
        if "target_region" in ex and ex["target_region"]:
            t_regs = [str(ex["target_region"])]
        else:
            t_regs = [r for r in region_list if r != src_reg and r in target_features]
        for t_reg in t_regs:
            feats = [int(j) for j in target_features.get(t_reg, [])]
            if feats:
                trials.append((ex, t_reg, feats))

    if not trials:
        raise ValueError("No valid steering trials constructed from examples and target_features")

    # Precompute baseline (alpha == 0.0) per unique example object id to avoid duplicate passes
    baseline_cache: dict[int, Mapping[str, Any]] = {}
    for ex, _, _ in trials:
        ex_id = id(ex)
        if ex_id not in baseline_cache:
            h0 = sae.steer_activations(ex["hidden"], [], 0.0, clamp_mode=clamp_mode)
            baseline_cache[ex_id] = forward_fn(h0, ex)

    per_alpha_acc: dict[float, dict[str, list[float]]] = {
        a: {
            "target_logit": [],
            "target_logit_shift": [],
            "target_prob": [],
            "target_prob_shift": [],
            "logit_margin_shift": [],
            "target_flipped": [],
            "char_ngram_cosine": [],
            "char_ngram_jaccard": [],
            "semantic_embedding_cosine": [],
            "semantic_preservation": [],
        }
        for a in sorted_alphas
    }
    per_target_acc: dict[str, dict[float, dict[str, list[float]]]] = {
        r: {a: {"logit_shift": [], "prob_shift": [], "flipped": [], "sem_pres": []} for a in sorted_alphas}
        for r in region_list
    }
    qualitative: list[dict[str, Any]] = []

    for trial_idx, (ex, t_reg, feats) in enumerate(trials):
        src_reg = str(ex["source_region"])
        base_out = baseline_cache[id(ex)]
        base_logits = {r: float(base_out["region_logits"][r]) for r in region_list}
        base_probs = softmax_probs(base_logits)
        base_t_logit = base_logits[t_reg]
        base_t_prob = base_probs[t_reg]
        base_margin = base_logits[t_reg] - base_logits.get(src_reg, base_t_logit)
        base_text = base_out.get("decoded_text")
        base_emb = base_out.get("semantic_embedding")

        q_record: dict[str, Any] | None = None
        if trial_idx < max_qualitative:
            q_record = {
                "source_region": src_reg,
                "target_region": t_reg,
                "steered_latents": feats,
                "source_text": str(ex.get("source_text", ex.get("text", ""))),
                "standard_bangla": str(ex.get("standard_bangla", "")),
                "by_alpha": {},
            }

        for a in sorted_alphas:
            if a == 0.0:
                out = base_out
            else:
                h_steered = sae.steer_activations(
                    ex["hidden"],
                    feats,
                    a,
                    feature_scales=feature_scales,
                    clamp_mode=clamp_mode,
                )
                out = forward_fn(h_steered, ex)

            logits = {r: float(out["region_logits"][r]) for r in region_list}
            probs = softmax_probs(logits)
            pred_reg = max(region_list, key=lambda r: logits[r])

            t_logit = logits[t_reg]
            t_prob = probs[t_reg]
            logit_shift = t_logit - base_t_logit
            prob_shift = t_prob - base_t_prob
            margin = logits[t_reg] - logits.get(src_reg, t_logit)
            margin_shift = margin - base_margin
            flipped = 1.0 if pred_reg == t_reg else 0.0

            bucket = per_alpha_acc[a]
            bucket["target_logit"].append(t_logit)
            bucket["target_logit_shift"].append(logit_shift)
            bucket["target_prob"].append(t_prob)
            bucket["target_prob_shift"].append(prob_shift)
            bucket["logit_margin_shift"].append(margin_shift)
            bucket["target_flipped"].append(flipped)

            char_cos: float | None = None
            emb_cos: float | None = None
            out_text = out.get("decoded_text")
            if isinstance(base_text, str) and isinstance(out_text, str):
                sim = char_ngram_jaccard_and_cosine(base_text, out_text, n=3)
                char_cos = sim["char_ngram_cosine"]
                bucket["char_ngram_cosine"].append(char_cos)
                bucket["char_ngram_jaccard"].append(sim["char_ngram_jaccard"])

            out_emb = out.get("semantic_embedding")
            if base_emb is not None and out_emb is not None:
                emb_cos = vector_cosine_similarity(base_emb, out_emb)
                bucket["semantic_embedding_cosine"].append(emb_cos)

            if char_cos is not None and emb_cos is not None:
                sem_pres = 0.5 * (char_cos + emb_cos)
            elif char_cos is not None:
                sem_pres = char_cos
            elif emb_cos is not None:
                sem_pres = emb_cos
            else:
                sem_pres = 1.0 if a == 0.0 else 0.0
            bucket["semantic_preservation"].append(sem_pres)

            if t_reg in per_target_acc:
                per_target_acc[t_reg][a]["logit_shift"].append(logit_shift)
                per_target_acc[t_reg][a]["prob_shift"].append(prob_shift)
                per_target_acc[t_reg][a]["flipped"].append(flipped)
                per_target_acc[t_reg][a]["sem_pres"].append(sem_pres)

            if q_record is not None:
                q_entry: dict[str, Any] = {
                    "pred_region": pred_reg,
                    "target_logit": round(t_logit, 4),
                    "target_logit_shift": round(logit_shift, 4),
                    "target_prob": round(t_prob, 5),
                    "semantic_preservation": round(sem_pres, 4),
                }
                if isinstance(out_text, str):
                    q_entry["decoded_text"] = out_text
                q_record["by_alpha"][f"{a:g}"] = q_entry

        if q_record is not None:
            qualitative.append(q_record)

    def _mean(vals: list[float]) -> float | None:
        return round(sum(vals) / float(len(vals)), 6) if vals else None

    per_alpha_out: dict[str, dict[str, Any]] = {}
    logit_shifts_curve: list[float] = []
    prob_shifts_curve: list[float] = []

    for a in sorted_alphas:
        b = per_alpha_acc[a]
        m_lshift = sum(b["target_logit_shift"]) / float(len(b["target_logit_shift"]))
        m_pshift = sum(b["target_prob_shift"]) / float(len(b["target_prob_shift"]))
        logit_shifts_curve.append(m_lshift)
        prob_shifts_curve.append(m_pshift)
        per_alpha_out[f"{a:g}"] = {
            "alpha": a,
            "n_trials": len(b["target_logit"]),
            "mean_target_logit": _mean(b["target_logit"]),
            "mean_target_logit_shift": round(m_lshift, 6),
            "mean_target_prob": _mean(b["target_prob"]),
            "mean_target_prob_shift": round(m_pshift, 6),
            "mean_logit_margin_shift": _mean(b["logit_margin_shift"]),
            "target_flip_rate_pct": round(100.0 * sum(b["target_flipped"]) / float(len(b["target_flipped"])), 2),
            "mean_char_ngram_cosine": _mean(b["char_ngram_cosine"]),
            "mean_char_ngram_jaccard": _mean(b["char_ngram_jaccard"]),
            "mean_semantic_embedding_cosine": _mean(b["semantic_embedding_cosine"]),
            "mean_semantic_preservation": _mean(b["semantic_preservation"]),
        }

    per_target_out: dict[str, dict[str, Any]] = {}
    for r in region_list:
        if not per_target_acc[r][0.0]["logit_shift"]:
            continue
        r_by_alpha: dict[str, dict[str, Any]] = {}
        for a in sorted_alphas:
            tb = per_target_acc[r][a]
            r_by_alpha[f"{a:g}"] = {
                "mean_target_logit_shift": _mean(tb["logit_shift"]),
                "mean_target_prob_shift": _mean(tb["prob_shift"]),
                "target_flip_rate_pct": round(100.0 * sum(tb["flipped"]) / float(max(len(tb["flipped"]), 1)), 2),
                "mean_semantic_preservation": _mean(tb["sem_pres"]),
            }
        per_target_out[r] = {
            "steered_latents": [int(j) for j in target_features.get(r, [])],
            "per_alpha": r_by_alpha,
        }

    spearman_logit = _spearman_rank_corr(sorted_alphas, logit_shifts_curve)
    spearman_prob = _spearman_rank_corr(sorted_alphas, prob_shifts_curve)
    strictly_monotonic = all(
        logit_shifts_curve[i] < logit_shifts_curve[i + 1] for i in range(len(logit_shifts_curve) - 1)
    )
    non_decreasing = all(
        logit_shifts_curve[i] <= logit_shifts_curve[i + 1] + 1e-9 for i in range(len(logit_shifts_curve) - 1)
    )

    pos_alpha = max(sorted_alphas)
    neg_alpha = min(sorted_alphas)
    pos_lshift = per_alpha_out[f"{pos_alpha:g}"]["mean_target_logit_shift"]
    neg_lshift = per_alpha_out[f"{neg_alpha:g}"]["mean_target_logit_shift"]
    pos_pshift = per_alpha_out[f"{pos_alpha:g}"]["mean_target_prob_shift"]
    neg_pshift = per_alpha_out[f"{neg_alpha:g}"]["mean_target_prob_shift"]
    sign_correct = bool((pos_alpha > 0.0 and pos_lshift > 0.0) and (neg_alpha < 0.0 and neg_lshift < 0.0))

    return {
        "alphas": sorted_alphas,
        "clamp_mode": clamp_mode,
        "n_trials": len(trials),
        "per_alpha": per_alpha_out,
        "per_target_dialect": per_target_out,
        "summary": {
            "spearman_alpha_vs_logit_shift": round(spearman_logit, 6),
            "spearman_alpha_vs_prob_shift": round(spearman_prob, 6),
            "monotonic_logit_shift_strict": strictly_monotonic,
            "monotonic_logit_shift_non_decreasing": non_decreasing,
            "steering_sign_correct": sign_correct,
            "positive_boost_alpha": pos_alpha,
            "positive_boost_logit_shift": pos_lshift,
            "positive_boost_prob_shift": pos_pshift,
            "positive_boost_flip_rate_pct": per_alpha_out[f"{pos_alpha:g}"]["target_flip_rate_pct"],
            "positive_boost_semantic_preservation": per_alpha_out[f"{pos_alpha:g}"]["mean_semantic_preservation"],
            "negative_suppress_alpha": neg_alpha,
            "negative_suppress_logit_shift": neg_lshift,
            "negative_suppress_prob_shift": neg_pshift,
        },
        "qualitative_examples": qualitative,
    }
