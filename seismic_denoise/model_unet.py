from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import RunConfig
from .diffusion import timestep_embedding


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_emb_dim: int | None = None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        ng = min(16, out_ch)
        while ng > 1 and (out_ch % ng != 0):
            ng -= 1
        self.gn1 = nn.GroupNorm(max(1, ng), out_ch)
        self.gn2 = nn.GroupNorm(max(1, ng), out_ch)
        self.act = nn.SiLU()
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.temb = nn.Linear(time_emb_dim, out_ch) if time_emb_dim is not None else None

    def forward(self, x, emb=None):
        h = self.act(self.gn1(self.conv1(x)))
        if emb is not None and self.temb is not None:
            h = h + self.temb(emb).view(emb.shape[0], -1, 1, 1)
        h = self.gn2(self.conv2(h))
        return self.act(h + self.skip(x))


class AxialMHSA(nn.Module):
    """Multi-head self-attention along the TRACE axis (width) only: every time row attends over all traces of the patch."""

    def __init__(self, ch: int, heads: int):
        super().__init__()
        self.mha = nn.MultiheadAttention(ch, heads, batch_first=True)

    def forward(self, x):
        B, C, H, W = x.shape
        z = x.permute(0, 2, 3, 1).contiguous().view(B * H, W, C)
        y, _ = self.mha(z, z, z, need_weights=False)
        y = y.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()
        return x + y


class ResUNet(nn.Module):
    """3 down-sampling stages (max-pool x2), channels [c, 2c, 4c, 8c(bottleneck)->4c], 2 ResBlocks per stage,
    time embedding (sinusoidal 64 -> MLP 256) injected in every ResBlock, optional trace-axis attention after
    encoder stages 2 and 3."""

    def __init__(self, in_ch: int, cfg: RunConfig, time_dim: int = 64, time_emb_dim: int = 256):
        super().__init__()
        c = cfg.base_ch
        self.time_dim = time_dim
        self.time_mlp = nn.Sequential(nn.Linear(time_dim, time_emb_dim), nn.SiLU(), nn.Linear(time_emb_dim, time_emb_dim))
        self.enc1 = nn.ModuleList([ResBlock(in_ch, c, time_emb_dim), ResBlock(c, c, time_emb_dim)])
        self.enc2 = nn.ModuleList([ResBlock(c, 2 * c, time_emb_dim), ResBlock(2 * c, 2 * c, time_emb_dim)])
        self.enc3 = nn.ModuleList([ResBlock(2 * c, 4 * c, time_emb_dim), ResBlock(4 * c, 4 * c, time_emb_dim)])
        self.ax2 = AxialMHSA(2 * c, cfg.ax_heads) if cfg.use_axial else nn.Identity()
        self.ax3 = AxialMHSA(4 * c, cfg.ax_heads) if cfg.use_axial else nn.Identity()
        self.down = nn.MaxPool2d(2)
        self.bot1 = ResBlock(4 * c, 8 * c, time_emb_dim)
        self.bot2 = ResBlock(8 * c, 4 * c, time_emb_dim)
        self.dec3 = nn.ModuleList([ResBlock(8 * c, 4 * c, time_emb_dim), ResBlock(4 * c, 4 * c, time_emb_dim)])
        self.dec2 = nn.ModuleList([ResBlock(6 * c, 2 * c, time_emb_dim), ResBlock(2 * c, 2 * c, time_emb_dim)])
        self.dec1 = nn.ModuleList([ResBlock(3 * c, c, time_emb_dim), ResBlock(c, c, time_emb_dim)])
        self.final_conv = nn.Conv2d(c, 1, 1)

    @staticmethod
    def _run(blocks, x, emb):
        for b in blocks:
            x = b(x, emb)
        return x

    @staticmethod
    def _up(x, size):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return F.interpolate(x, size=size, mode="bilinear", align_corners=False)

    def forward(self, x, t):
        emb = self.time_mlp(timestep_embedding(t, self.time_dim))
        h1 = self._run(self.enc1, x, emb)
        h2 = self.ax2(self._run(self.enc2, self.down(h1), emb))
        h3 = self.ax3(self._run(self.enc3, self.down(h2), emb))
        b = self.bot2(self.bot1(self.down(h3), emb), emb)
        d3 = self._run(self.dec3, torch.cat([self._up(b, h3.shape[2:]), h3], 1), emb)
        d2 = self._run(self.dec2, torch.cat([self._up(d3, h2.shape[2:]), h2], 1), emb)
        d1 = self._run(self.dec1, torch.cat([self._up(d2, h1.shape[2:]), h1], 1), emb)
        return self.final_conv(d1)


def in_channels(cfg: RunConfig) -> int:
    """diffusion: [x_t, noisy, cond?]    regression: [noisy, cond?]"""
    base = 2 if cfg.model_kind == "diffusion" else 1
    return base + cfg.n_in_cond
