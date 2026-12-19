from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .utils import mse_np, psnr_np


def _gauss_kernel(win: int = 11, sigma: float = 1.5) -> torch.Tensor:
    ax = torch.arange(win).float() - win // 2
    g = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] @ g[None, :]).view(1, 1, win, win)


@torch.no_grad()
def ssim_np(a: np.ndarray, b: np.ndarray, data_range: float = 2.0, win: int = 11, sigma: float = 1.5,
            K1: float = 0.01, K2: float = 0.03) -> float:
    """Gaussian-window SSIM (11x11, sigma 1.5, 'same' zero padding), mean over the patch.  data_range = 2 (signals in [-1, 1])."""
    x = torch.from_numpy(a[None, None].astype(np.float32))
    y = torch.from_numpy(b[None, None].astype(np.float32))
    k = _gauss_kernel(win, sigma)
    p = win // 2
    mu1, mu2 = F.conv2d(x, k, padding=p), F.conv2d(y, k, padding=p)
    s1 = F.conv2d(x * x, k, padding=p) - mu1 ** 2
    s2 = F.conv2d(y * y, k, padding=p) - mu2 ** 2
    s12 = F.conv2d(x * y, k, padding=p) - mu1 * mu2
    C1, C2 = (K1 * data_range) ** 2, (K2 * data_range) ** 2
    m = ((2 * mu1 * mu2 + C1) * (2 * s12 + C2)) / ((mu1 ** 2 + mu2 ** 2 + C1) * (s1 + s2 + C2) + 1e-12)
    return float(m.mean())


def all_metrics(clean: np.ndarray, est: np.ndarray) -> dict:
    return {"PSNR": psnr_np(clean, est, peak=1.0), "SSIM": ssim_np(clean, est), "MSE": mse_np(clean, est)}
