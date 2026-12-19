from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
import torch

from .config import RunConfig
from .diffusion import Diffusion, ddim_sample
from .model_unet import ResUNet, in_channels
from .utils import get_device, robust_v


class Denoiser:
    """Loads a checkpoint and denoises raw-domain patches (section-normalised amplitudes).

    Per-patch scale v = percentile(|noisy|, norm_percentile) is computed from the NOISY patch only; the output is
    multiplied by v again, so the result lives in the same amplitude domain as the input."""

    def __init__(self, ckpt_path, device: Optional[torch.device] = None, use_ema: bool = True,
                 steps: Optional[int] = None, guidance: Optional[float] = None, ddim: Optional[str] = None, n_avg: int = 1):
        self.device = device or get_device()
        sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        self.cfg = RunConfig.from_dict(sd["cfg"])
        self.model = ResUNet(in_channels(self.cfg), self.cfg).to(self.device)
        use_ema = use_ema and sd.get("ema") is not None
        self.model.load_state_dict(sd["ema"] if use_ema else sd["model"])
        self.model.eval().to(memory_format=torch.channels_last)
        self.diff = Diffusion(self.cfg.t_steps, self.device, self.cfg.zero_terminal_snr) if self.cfg.model_kind == "diffusion" else None
        self.ddim = ddim or self.cfg.ddim_variant
        self.n_avg = max(1, int(n_avg))
        self.steps = steps or self.cfg.steps_sampling
        self.guidance = self.cfg.guide_eval if guidance is None else guidance
        self.epoch = sd.get("epoch")

    @torch.no_grad()
    def denoise(self, noisy: np.ndarray, cond: Optional[np.ndarray], seed: int = 0, batch: int = 16) -> np.ndarray:
        """noisy: (B,H,W); cond: (B,C,H,W) or None (ignored if the model was trained without conditioning)."""
        out = np.empty_like(noisy, dtype=np.float32)
        gen = torch.Generator(device=self.device)
        for b0 in range(0, len(noisy), batch):
            sl = slice(b0, b0 + batch)
            nz = noisy[sl]
            v = np.array([robust_v(p, self.cfg.norm_percentile) for p in nz], dtype=np.float32)
            nn_ = torch.from_numpy(np.clip(nz / v[:, None, None], -1, 1)[:, None]).float().to(self.device)
            parts = [nn_]
            if self.cfg.use_noise_cond:
                if cond is None:
                    raise ValueError("this model needs conditioning maps")
                parts.append(torch.from_numpy(cond[sl]).float().to(self.device))
            xc = torch.cat(parts, 1).contiguous(memory_format=torch.channels_last)
            if self.cfg.model_kind == "diffusion":
                ys = []
                for r in range(self.n_avg):          # average of n_avg posterior samples (approximates the posterior mean)
                    gen.manual_seed(seed + b0 + 100003 * r)
                    ys.append(ddim_sample(self.model, self.diff, xc, self.steps, self.guidance, gen, variant=self.ddim))
                y = torch.stack(ys).mean(0) if len(ys) > 1 else ys[0]
            else:
                t0 = torch.zeros(len(nz), dtype=torch.long, device=self.device)
                y = (nn_ + self.model(xc, t0)).clamp(-1, 1)
            out[sl] = y[:, 0].cpu().numpy() * v[:, None, None]
        return out


# ----------------------------------------------------------------------------- tiling of a complete gather
def _pad_to_cover(n: int, size: int, stride: int) -> int:
    if n <= size:
        return size
    k = math.ceil((n - size) / stride)
    return size + k * stride


def tile_denoise(fn: Callable[[np.ndarray], np.ndarray], g: np.ndarray, patch_hw: Tuple[int, int],
                 stride_hw: Tuple[int, int], batch: int = 16, blend: bool = True) -> np.ndarray:
    """Denoise a whole (ns, ntr) gather with overlapping tiles.  fn maps (B,H,W) -> (B,H,W).
    blend=True : Hann-weighted overlap-add (default).   blend=False : hard stitching (use stride == patch to see seams)."""
    H, W = patch_hw
    sH, sW = stride_hw
    ns, ntr = g.shape
    nsp, ntp = _pad_to_cover(ns, H, sH), _pad_to_cover(ntr, W, sW)
    gp = np.pad(g, ((0, nsp - ns), (0, ntp - ntr)), mode="reflect")
    wy = np.hanning(H + 2)[1:-1] if blend else np.ones(H)
    wx = np.hanning(W + 2)[1:-1] if blend else np.ones(W)
    win = np.outer(wy, wx).astype(np.float32)
    coords = [(t0, x0) for t0 in range(0, nsp - H + 1, sH) for x0 in range(0, ntp - W + 1, sW)]
    acc = np.zeros_like(gp, dtype=np.float32)
    wsum = np.zeros_like(gp, dtype=np.float32)
    for b0 in range(0, len(coords), batch):
        cs = coords[b0:b0 + batch]
        tiles = np.stack([gp[t0:t0 + H, x0:x0 + W] for t0, x0 in cs])
        den = fn(tiles)
        for (t0, x0), d in zip(cs, den):
            acc[t0:t0 + H, x0:x0 + W] += d * win
            wsum[t0:t0 + H, x0:x0 + W] += win
    return (acc / np.maximum(wsum, 1e-6))[:ns, :ntr]
