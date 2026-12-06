"""DBNet-Lite (PP-LCNet-inspired DW-separable backbone + 96ch Light-FPN, ~2.0M params -> ~2.2 MB INT8)."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class _DWBlock(nn.Module):
    def __init__(self, inc: int, outc: int, k: int = 3, stride: int = 1):
        super().__init__()
        self.dw = nn.Conv2d(inc, inc, k, stride=stride, padding=k // 2, groups=inc, bias=False)
        self.bn1 = nn.BatchNorm2d(inc)
        self.pw = nn.Conv2d(inc, outc, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(outc)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.hardswish(self.bn2(self.pw(F.hardswish(self.bn1(self.dw(x))))))


class DBNetLite(nn.Module):
    """Differentiable Binarization text-line detector with dynamic [B, 3, H, W] input."""

    def __init__(self, fpn_ch: int = 96):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 24, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(24), nn.Hardswish())
        self.s2 = nn.Sequential(_DWBlock(24, 48, 3, 2), _DWBlock(48, 48, 3, 1))
        self.s3 = nn.Sequential(_DWBlock(48, 96, 5, 2), _DWBlock(96, 96, 5, 1))
        self.s4 = nn.Sequential(_DWBlock(96, 192, 5, 2), _DWBlock(192, 192, 5, 1))
        self.s5 = nn.Sequential(_DWBlock(192, 320, 5, 2), _DWBlock(320, 320, 5, 1))
        self.l2, self.l3, self.l4, self.l5 = (nn.Conv2d(c, fpn_ch, 1, bias=False) for c in (48, 96, 192, 320))
        self.prob_head = nn.Sequential(
            nn.Conv2d(fpn_ch, fpn_ch // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_ch // 2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(fpn_ch // 2, fpn_ch // 4, 2, stride=2, bias=False),
            nn.BatchNorm2d(fpn_ch // 4),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(fpn_ch // 4, 1, 2, stride=2),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c2 = self.s2(self.stem(x))
        c3 = self.s3(c2)
        c4 = self.s4(c3)
        c5 = self.s5(c4)
        p5 = self.l5(c5)
        p4 = self.l4(c4) + F.interpolate(p5, size=c4.shape[-2:], mode="nearest")
        p3 = self.l3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="nearest")
        p2 = self.l2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="nearest")
        return self.prob_head(p2)
