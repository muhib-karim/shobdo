"""Configuration, 40-bin log-mel helper, EER/DER math, and param budgets for Shobdo Echo v1.0."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import math
from typing import Any

MAX_ECHO_ONNX_BYTES = 6_500_000  # Strictly < 6.5 MB
MAX_ECHO_PARITY_ERR = 1e-4
ECHO_ONNX_OPSET = 17
ECHO_MRL_DIMS: tuple[int, ...] = (64, 128, 192)
DEFAULT_ECHO_MRL_DIM = 192


@dataclass(frozen=True)
class EchoConfig:
    """Immutable ECAPA-TDNN-Lite configuration for Shobdo Echo v1.0."""

    sample_rate: int = 16000
    n_mels: int = 40
    win_length: int = 400
    hop_length: int = 160
    n_fft: int = 512
    channels: int = 256
    se_bottleneck: int = 64
    d_model: int = 192
    dilations: tuple[int, ...] = (1, 2, 3)
    mrl_dims: tuple[int, ...] = ECHO_MRL_DIMS
    window_sec: float = 1.5
    hop_sec: float = 0.75
    dropout: float = 0.05

    def __post_init__(self) -> None:
        if self.sample_rate <= 0 or self.n_mels < 16:
            raise ValueError("Invalid audio frontend parameters in EchoConfig")
        if self.channels < 32 or self.se_bottleneck < 8 or self.d_model < 64:
            raise ValueError("Invalid TDNN channel dimensions in EchoConfig")
        if not self.dilations:
            raise ValueError("dilations must be non-empty")
        if tuple(sorted(self.mrl_dims)) != tuple(self.mrl_dims) or self.mrl_dims[-1] != self.d_model:
            raise ValueError(f"mrl_dims must be ascending and end at d_model={self.d_model}, got {self.mrl_dims!r}")

    @property
    def n_blocks(self) -> int:
        return len(self.dilations)

    @property
    def agg_channels(self) -> int:
        return self.n_blocks * self.channels

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["dilations"] = list(self.dilations)
        out["mrl_dims"] = list(self.mrl_dims)
        return out


def cosine_similarity_py(a: Sequence[float], b: Sequence[float]) -> float:
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    na = math.sqrt(sum(float(a[i]) * float(a[i]) for i in range(n)))
    nb = math.sqrt(sum(float(b[i]) * float(b[i]) for i in range(n)))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    dot = sum(float(a[i]) * float(b[i]) for i in range(n))
    return max(-1.0, min(1.0, dot / (na * nb)))


def l2_normalize_py(vec: Sequence[float], dim: int | None = None) -> list[float]:
    sub = [float(x) for x in (vec[:dim] if dim is not None else vec)]
    norm = math.sqrt(sum(x * x for x in sub))
    if norm <= 1e-12 or not math.isfinite(norm):
        return [0.0] * len(sub)
    return [x / norm for x in sub]


def compute_eer_and_auroc(scores: Sequence[float], labels: Sequence[int]) -> dict[str, float]:
    """Compute Equal Error Rate (EER, %), ROC-AUC, minDCF (P_tar=0.01), and optimal threshold."""
    pairs = sorted(((float(s), int(y)) for s, y in zip(scores, labels)), key=lambda x: x[0])
    n_pos = sum(1 for _, y in pairs if y == 1)
    n_neg = sum(1 for _, y in pairs if y == 0)
    if n_pos == 0 or n_neg == 0:
        return {"eer_pct": 0.0, "auroc": 1.0, "min_dcf": 0.0, "best_threshold": 0.0}

    # Exact ROC scan over sorted unique thresholds
    best_diff = 1e9
    eer = 0.5
    best_th = 0.0
    min_dcf = 1.0
    fp = n_neg
    fn = 0
    roc_pts = [(1.0, 1.0)]
    for s, y in pairs:
        if y == 1:
            fn += 1
        else:
            fp -= 1
        fpr = fp / float(n_neg)
        fnr = fn / float(n_pos)
        tpr = 1.0 - fnr
        roc_pts.append((fpr, tpr))
        diff = abs(fpr - fnr)
        if diff < best_diff:
            best_diff = diff
            eer = 0.5 * (fpr + fnr)
            best_th = s
        dcf = min(0.01 * fnr + 0.99 * fpr, 0.01) / 0.01
        if dcf < min_dcf:
            min_dcf = dcf

    roc_pts.append((0.0, 0.0))
    roc_pts.sort()
    auc = 0.0
    for i in range(1, len(roc_pts)):
        x0, y0 = roc_pts[i - 1]
        x1, y1 = roc_pts[i]
        auc += 0.5 * abs(x1 - x0) * (y0 + y1)

    return {
        "eer_pct": round(100.0 * eer, 2),
        "auroc": round(min(1.0, max(0.0, auc)), 4),
        "min_dcf": round(min_dcf, 4),
        "best_threshold": round(best_th, 4),
    }


def estimate_echo_param_count(config: EchoConfig | None = None) -> int:
    """Exact trainable parameter count matching ShobdoEchoNet."""
    c = config or EchoConfig()
    ch, se, d = c.channels, c.se_bottleneck, c.d_model
    stem = (c.n_mels * 5 * ch + ch) + ch
    per_blk = (
        (ch * ch + ch)  # pw1
        + (ch * 3 + ch)  # dw_conv k=3
        + ch  # norm_dw
        + (ch * ch + ch)  # pw2
        + (ch * se + se)  # se1
        + (se * ch + ch)  # se2
        + ch  # norm_out
    )
    mfa = (c.agg_channels * (2 * d) + 2 * d) + 2 * d
    asp = ((2 * d) * (2 * se) + 2 * se) + ((2 * se) * (2 * d) + 2 * d)
    proj = (4 * d) + ((4 * d) * d) + d
    return int(stem + c.n_blocks * per_blk + mfa + asp + proj)


def estimate_echo_int8_bytes(config: EchoConfig | None = None, *, overhead_bytes: int = 55_000) -> int:
    """Conservative Selective-INT8 ONNX size estimate (MatMul INT8, stem Conv1d + emb_proj FP32)."""
    c = config or EchoConfig()
    ch, se, d = c.channels, c.se_bottleneck, c.d_model
    int8_p = (
        c.n_blocks * (2 * ch * ch + 2 * ch * se)
        + c.agg_channels * (2 * d)
        + 2 * (2 * d) * (2 * se)
    )
    fp32_p = estimate_echo_param_count(c) - int8_p
    return int(int8_p + 4 * max(0, fp32_p) + overhead_bytes)
