"""Small U-Net used by the image bridge and by its residual controller."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class ResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, c_emb: int) -> None:
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(8, c_in), nn.Conv2d(c_in, c_out, 3, padding=1)
        self.norm2, self.conv2 = nn.GroupNorm(8, c_out), nn.Conv2d(c_out, c_out, 3, padding=1)
        self.emb = nn.Linear(c_emb, c_out)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x))) + self.emb(emb)[:, :, None, None]
        return self.skip(x) + self.conv2(F.silu(self.norm2(h)))


class UNet(nn.Module):
    """Maps (n, c_in, H, W) and times (n,) in [0, 1] to (n, c_out, H, W)."""

    def __init__(self, c_in: int, c_out: int, channels: int, multipliers: list[int], zero_output: bool = False) -> None:
        super().__init__()
        widths = [channels * m for m in multipliers]
        c_emb = 4 * channels
        self.channels = channels
        self.emb = nn.Sequential(nn.Linear(channels, c_emb), nn.SiLU(), nn.Linear(c_emb, c_emb), nn.SiLU())
        self.stem = nn.Conv2d(c_in, widths[0], 3, padding=1)
        self.down = nn.ModuleList(ResBlock(a, b, c_emb) for a, b in zip([widths[0], *widths], widths))
        self.mid = ResBlock(widths[-1], widths[-1], c_emb)
        self.up = nn.ModuleList(
            ResBlock(a + b, b, c_emb) for a, b in zip([widths[-1], *widths[::-1]], widths[::-1])
        )
        self.head = nn.Sequential(nn.GroupNorm(8, widths[0]), nn.SiLU(), nn.Conv2d(widths[0], c_out, 3, padding=1))
        if zero_output:
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, t):
        half = self.channels // 2
        freqs = torch.exp(-math.log(1000.0) * torch.arange(half, device=x.device) / half) * 1000.0
        angles = t[:, None] * freqs[None]
        emb = self.emb(torch.cat([angles.sin(), angles.cos()], 1))
        h, skips = self.stem(x), []
        for k, block in enumerate(self.down):
            h = block(F.avg_pool2d(h, 2) if k else h, emb)
            skips.append(h)
        h = self.mid(h, emb)
        for k, block in enumerate(self.up):
            if k:
                h = F.interpolate(h, scale_factor=2, mode="nearest")
            h = block(torch.cat([h, skips.pop()], 1), emb)
        return self.head(h)
