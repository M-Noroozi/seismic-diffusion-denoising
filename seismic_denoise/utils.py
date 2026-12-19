from __future__ import annotations

import math
import os
import random
from contextlib import nullcontext
from pathlib import Path
from typing import Optional

import numpy as np
import torch


def ensure_dir(p) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def seed_everything(seed: int = 123) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False


def robust_v(img: np.ndarray, q: float = 99.0) -> float:
    return float(np.percentile(np.abs(img), q) + 1e-8)


def mse_np(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))


def psnr_np(ref: np.ndarray, est: np.ndarray, peak: float = 1.0) -> float:
    """PSNR = 10 log10(peak^2 / MSE).  peak = 1 is the maximum |amplitude| of the normalised section
    (the section is standardised and clipped to [-1, 1]); this is the convention used everywhere in the paper."""
    m = mse_np(ref, est)
    if m == 0.0:
        return float("inf")
    return 10.0 * math.log10((peak ** 2) / m)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_amp_ctx(device: torch.device):
    if device.type != "cuda":
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True)


def get_grad_scaler(device: torch.device):
    if device.type != "cuda":
        return None
    try:
        return torch.amp.GradScaler("cuda")
    except Exception:
        return torch.cuda.amp.GradScaler()
