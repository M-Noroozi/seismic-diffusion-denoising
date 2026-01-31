import math
from typing import Tuple

import numpy as np

from .config import RunConfig
from .utils import robust_v


def add_gaussian_noise(img: np.ndarray, snr_db: float, rng: np.random.RandomState) -> np.ndarray:
    sig_pow = np.mean(img**2) + 1e-8
    snr_lin = 10.0 ** (snr_db / 10.0)
    noise_pow = sig_pow / snr_lin
    sigma = math.sqrt(noise_pow)
    n = rng.randn(*img.shape).astype(np.float32) * sigma
    return img + n


def add_impulsive_noise(img: np.ndarray, p: float, rng: np.random.RandomState) -> np.ndarray:
    noisy = img.copy()
    mask = rng.rand(*img.shape) < p
    max_amp = 1.5 * robust_v(img, 99.0)
    impulses = (rng.rand(*img.shape).astype(np.float32) * 2.0 - 1.0) * max_amp
    noisy[mask] = impulses[mask]
    return noisy


def add_coherent_noise(
    img: np.ndarray,
    amp: float,
    rng: np.random.RandomState,
    f_range: Tuple[float, float] = (3.0, 15.0),
) -> np.ndarray:
    H, W = img.shape
    t = np.linspace(0.0, 1.0, H, dtype=np.float32)
    f = rng.uniform(*f_range)
    phase = rng.uniform(0.0, 2.0 * math.pi)
    wave = np.sin(2.0 * math.pi * f * t + phase)
    noise = amp * wave[:, None]
    return img + noise


def _sample_noise_kind(rng: np.random.RandomState, cfg: RunConfig) -> str:
    ks = list(cfg.noise_mix_probs.keys())
    ps = np.array([cfg.noise_mix_probs[k] for k in ks], dtype=np.float64)
    ps = ps / ps.sum()
    return str(rng.choice(ks, p=ps))


def _make_cond_maps(H: int, W: int, kind: str, level_scalar: float, cfg: RunConfig) -> np.ndarray:
    """
    Cond channels:
      - one-hot noise type (len(noise_types) channels)
      - level (1 channel)
    Returns: (cond_ch, H, W)
    """
    cond = np.zeros((cfg.cond_ch, H, W), dtype=np.float32)

    # One-hot type
    if kind not in cfg.noise_types:
        raise ValueError(f"Unknown noise kind: {kind}")

    kidx = cfg.noise_types.index(kind)
    cond[kidx, :, :] = 1.0

    # Level channel at index cond_type_ch
    cond[cfg.cond_type_ch, :, :] = float(level_scalar)

    return cond


def add_mixed_noise_with_cond(img: np.ndarray, rng: np.random.RandomState, cfg: RunConfig):
    """
    Input:
      img: patch (H,W) from normalized section

    Returns:
      clean_n: (H,W) in [-1,1]
      noisy_n: (H,W) in [-1,1]
      info: string description
      cond: (cond_ch,H,W)
    """
    kind = _sample_noise_kind(rng, cfg)

    if kind == "gaussian":
        snr = float(rng.uniform(*cfg.gauss_snr_range))
        noisy = add_gaussian_noise(img, snr, rng)
        # Lower SNR => higher level
        lvl = (cfg.gauss_snr_range[1] - snr) / (cfg.gauss_snr_range[1] - cfg.gauss_snr_range[0] + 1e-8)
        info = f"Gaussian SNR={snr:.1f} dB"

    elif kind == "impulsive":
        p = float(rng.uniform(*cfg.imp_p_range))
        noisy = add_impulsive_noise(img, p, rng)
        lvl = (p - cfg.imp_p_range[0]) / (cfg.imp_p_range[1] - cfg.imp_p_range[0] + 1e-8)
        info = f"Impulsive p={p:.4f}"

    else:
        amp = float(rng.uniform(*cfg.coh_amp_range))
        noisy = add_coherent_noise(img, amp, rng)
        lvl = (amp - cfg.coh_amp_range[0]) / (cfg.coh_amp_range[1] - cfg.coh_amp_range[0] + 1e-8)
        info = f"Coherent amp={amp:.2f}"

    # Robust per-patch scaling
    v_clean = robust_v(img, 99.5)
    clean_n = np.clip(img / (v_clean + 1e-8), -1.0, 1.0).astype(np.float32)
    noisy_n = np.clip(noisy / (v_clean + 1e-8), -1.0, 1.0).astype(np.float32)

    H, W = img.shape
    cond = _make_cond_maps(H, W, kind, float(np.clip(lvl, 0.0, 1.0)), cfg)
    return clean_n, noisy_n, info, cond
