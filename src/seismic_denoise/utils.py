import math
from pathlib import Path
from typing import Optional

import numpy as np
import torch


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def seed_everything(seed: int = 123) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Faster training; not strictly deterministic
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False


def robust_v(img: np.ndarray, q: float = 99.0) -> float:
    return float(np.percentile(np.abs(img), q) + 1e-8)


def mse_np(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a - b) ** 2))


def psnr_np(a: np.ndarray, b: np.ndarray, data_range: float = 2.0) -> float:
    m = mse_np(a, b)
    if m == 0.0:
        return float("inf")
    peak = data_range / 2.0
    return 10.0 * math.log10((peak**2) / m)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_amp_ctx(device: torch.device):
    """
    Returns a context manager for AMP autocast (enabled only on CUDA).
    """
    from contextlib import nullcontext

    if device.type != "cuda":
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True)


def get_grad_scaler(device: torch.device) -> Optional[torch.cuda.amp.GradScaler]:
    if device.type != "cuda":
        return None
    try:
        return torch.amp.GradScaler("cuda")
    except Exception:
        return torch.cuda.amp.GradScaler()
