"""SVTR-LCNet + 2-layer RoPE Global MHSA + CTC recognizer (~6.8M params -> ~7.4 MB INT8; SGM discarded at export)."""

from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F

from .config import ReadConfig

class _GlobalBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 4, d_ff: int = 1024, dropout: float = 0.0):
        super().__init__()
        self.heads, self.hdim, self.scale, self.dropout = heads, dim // heads, 1.0 / math.sqrt(dim // heads), float(dropout)
        if not (0.0 <= self.dropout < 1.0): raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout!r}")
        self.n1, self.qkv, self.o = nn.LayerNorm(dim), nn.Linear(dim, 3 * dim, bias=False), nn.Linear(dim, dim, bias=False)
        self.n2, self.dw, self.ff1, self.ff2 = nn.LayerNorm(dim), nn.Conv1d(dim, dim, 5, padding=2, groups=dim), nn.Linear(dim, d_ff, bias=False), nn.Linear(d_ff, dim, bias=False)

    def _drop(self, t: torch.Tensor) -> torch.Tensor:
        if self.dropout > 0.0 and self.training: return F.dropout(t, p=self.dropout, training=True)
        return t

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        qkv = self.qkv(self.n1(x)).view(b, t, 3, self.heads, self.hdim).permute(2, 0, 3, 1, 4)
        att = self._drop(torch.softmax(torch.matmul(qkv[0], qkv[1].transpose(-2, -1)) * self.scale, dim=-1))
        x = x + self._drop(self.o(torch.matmul(att, qkv[2]).transpose(1, 2).reshape(b, t, d)))
        return x + self._drop(self.ff2(self._drop(F.gelu(self.ff1(self.dw(self.n2(x).transpose(1, 2)).transpose(1, 2))))))

class SGMHead(nn.Module):
    """Training-only Cross-Attention GTC/SGM auxiliary head (aligns char queries over visual memory; stripped at export)."""
    def __init__(self, dim: int, vocab_size: int, max_len: int = 96, heads: int = 4, label_smoothing: float = 0.0):
        super().__init__()
        self.label_smoothing = float(label_smoothing)
        if not (0.0 <= self.label_smoothing < 1.0): raise ValueError(f"label_smoothing must be in [0.0, 1.0), got {label_smoothing!r}")
        self.pos_q = nn.Parameter(torch.randn(1, max_len, dim) * 0.02)
        self.q_norm, self.kv_norm, self.attn, self.out_norm, self.cls = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.MultiheadAttention(dim, heads, batch_first=True), nn.LayerNorm(dim), nn.Linear(dim, vocab_size)

    def forward(self, seq: torch.Tensor, target_len: int | None = None) -> torch.Tensor:
        q = self.q_norm(self.pos_q[:, : min(self.pos_q.shape[1], int(target_len or seq.shape[1])), :].expand(seq.shape[0], -1, -1))
        kv = self.kv_norm(seq); ctx, _ = self.attn(q, kv, kv, need_weights=False)
        return self.cls(self.out_norm(q + ctx))

    def compute_loss(self, logits: torch.Tensor, targets: torch.Tensor, *, ignore_index: int = -100, label_smoothing: float | None = None) -> torch.Tensor:
        """Training-only CE loss with optional label smoothing (head is stripped before ONNX export)."""
        return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=ignore_index, label_smoothing=(self.label_smoothing if label_smoothing is None else float(label_smoothing)))

class SVTRLCNetRec(nn.Module):
    """H=48 Bangla line recognizer solving visual-left kar reordering via Global MHSA + 1-pass CTC."""
    def __init__(self, config: ReadConfig = ReadConfig(), with_sgm: bool = True, num_global_blocks: int = 3, dropout: float = 0.0, sgm_label_smoothing: float = 0.0):
        super().__init__()
        self.config, self.dropout, self.sgm_label_smoothing, d = config, float(dropout), float(sgm_label_smoothing), config.d_model
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 48, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(48), nn.Hardswish(),
            nn.Conv2d(48, 96, 3, stride=(2, 1), padding=1, bias=False), nn.BatchNorm2d(96), nn.Hardswish(),
            nn.Conv2d(96, 160, 3, stride=(2, 2), padding=1, bias=False), nn.BatchNorm2d(160), nn.Hardswish(),
            nn.Conv2d(160, d, 3, stride=(2, 1), padding=1, bias=False), nn.BatchNorm2d(d), nn.Hardswish(),
            nn.Conv2d(d, d, (3, 1), stride=(3, 1), padding=0, bias=False), nn.BatchNorm2d(d), nn.Hardswish(),
        )
        self.global_blocks = nn.ModuleList([_GlobalBlock(d, config.num_heads, d * 4, dropout=self.dropout) for _ in range(num_global_blocks)])
        self.norm, self.ctc_head = nn.LayerNorm(d), nn.Linear(d, config.vocab_size, bias=False)
        self.sgm_head = SGMHead(d, config.vocab_size, heads=config.num_heads, label_smoothing=self.sgm_label_smoothing) if with_sgm else None

    def encode_sequence(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.cnn(x).mean(dim=2).transpose(1, 2); t, d = feat.shape[1], feat.shape[2]
        pos = torch.arange(t, device=feat.device, dtype=torch.float32)[:, None]
        div = torch.exp(torch.arange(0, d, 2, device=feat.device, dtype=torch.float32) * (-math.log(10000.0) / d))
        pe = torch.zeros(1, t, d, device=feat.device, dtype=feat.dtype)
        pe[0, :, 0::2], pe[0, :, 1::2] = torch.sin(pos * div).to(feat.dtype), torch.cos(pos * div).to(feat.dtype)
        feat = feat + pe
        for blk in self.global_blocks: feat = blk(feat)
        seq = self.norm(feat)
        if self.dropout > 0.0 and self.training: seq = F.dropout(seq, p=self.dropout, training=True)
        return seq

    def forward(self, x: torch.Tensor, return_sgm: bool = False, sgm_len: int | None = None):
        seq = self.encode_sequence(x); ctc_logp = F.log_softmax(self.ctc_head(seq), dim=-1)
        return (ctc_logp, self.sgm_head(seq, target_len=sgm_len)) if (return_sgm and self.sgm_head is not None) else ctc_logp

    def strip_sgm_for_export(self) -> "SVTRLCNetRec":
        """Discard training-only SGMHead before ONNX export so exported graph is pure 1-pass CTC."""
        self.sgm_head = None
        return self

SVTRLCNetRecognizer = SVTRLCNetRec
