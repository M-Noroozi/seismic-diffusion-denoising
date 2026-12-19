"""Noise simulation.

Every noise type is controlled by a *level* u in [0, 1] (0 = mildest, 1 = harshest) that is mapped to the physical
parameter linearly:
    gaussian  : SNR_dB = snr_hi - u (snr_hi - snr_lo)         sigma = sqrt( mean(x^2) / 10^(SNR/10) )
    impulsive : p      = p_lo   + u (p_hi - p_lo)              fraction of samples REPLACED by spikes
                spike amplitude ~ U(-A, A),  A = 1.5 * P99(|x|)  (sign symmetric, amplitude uniform)
    coherent  : peak amplitude = a_lo + u (a_hi - a_lo)        (same units as the normalised section)
A sample can contain one, two or all three types (superimposed).  Order of application:
    1) Gaussian (additive)  2) coherent (additive)  3) impulsive (replaces samples of the sum)
The conditioning tensor is [presence(3), level(3)] broadcast over the patch (levels are 0 for absent types).
"""
from __future__ import annotations

import itertools
import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from .config import RunConfig
from .utils import robust_v

Spec = Dict[str, float]  # noise type -> level in [0, 1]


# ----------------------------------------------------------------------------- individual noise types
def gaussian_noise(img: np.ndarray, level: float, rng: np.random.Generator, cfg: RunConfig) -> np.ndarray:
    lo, hi = cfg.gauss_snr_range
    snr_db = hi - level * (hi - lo)
    sig_pow = float(np.mean(img.astype(np.float64) ** 2)) + 1e-8
    sigma = math.sqrt(sig_pow / (10.0 ** (snr_db / 10.0)))
    return (rng.standard_normal(img.shape) * sigma).astype(np.float32)


def sinusoid_noise(shape: Tuple[int, int], amp: float, rng: np.random.Generator, cfg: RunConfig) -> np.ndarray:
    """Original model of the paper: one sinusoid in time replicated over all traces (k = 0)."""
    H, W = shape
    t = np.linspace(0.0, 1.0, H, dtype=np.float32)
    f = rng.uniform(*cfg.sin_f_range)
    phase = rng.uniform(0.0, 2.0 * math.pi)
    wave = np.sin(2.0 * math.pi * f * t + phase)
    return (amp * wave[:, None] * np.ones((1, W), np.float32)).astype(np.float32)


def groundroll_noise(shape: Tuple[int, int], amp: float, rng: np.random.Generator, cfg: RunConfig) -> np.ndarray:
    """Dispersive, dipping, low-velocity surface-wave-like noise (ground roll).

    Sum of monochromatic plane waves with frequency-dependent phase velocity v(f) (decreasing with frequency, i.e. normal
    dispersion), a Gaussian amplitude spectrum, exponential amplitude decay with distance from the apex and a random
    direction of propagation.  Components are phase-aligned at (x = 0, t = t_mid) so a localised wave-train is produced.
    """
    H, W = shape
    dt, dx = cfg.dt_s, cfg.dx_m
    t = (np.arange(H, dtype=np.float64) * dt)[:, None]
    x = (np.arange(W, dtype=np.float64) - rng.uniform(0.2, 0.8) * W) * dx
    x = x[None, :]
    f = np.linspace(cfg.gr_f_range[0], cfg.gr_f_range[1], 28)
    fc = rng.uniform(*cfg.gr_fc_range)
    a = np.exp(-0.5 * ((f - fc) / (0.35 * fc)) ** 2)
    v_hi = rng.uniform(*cfg.gr_vhi_range)
    v_lo = rng.uniform(*cfg.gr_vlo_range)
    v = v_lo + (v_hi - v_lo) * np.exp(-(f - f.min()) / cfg.gr_disp_hz)
    sign = rng.choice([-1.0, 1.0])
    t_mid = rng.uniform(0.25, 0.75) * H * dt
    decay = np.exp(-np.abs(x) / rng.uniform(*cfg.gr_decay_len_range))
    out = np.zeros((H, W), dtype=np.float64)
    for fk, ak, vk in zip(f, a, v):
        out += ak * np.cos(2.0 * np.pi * fk * (t - t_mid - sign * x / vk))
    out *= decay
    peak = np.max(np.abs(out)) + 1e-12
    return (amp * out / peak).astype(np.float32)


def coherent_noise(shape, level, rng, cfg, kind: Optional[str] = None) -> np.ndarray:
    lo, hi = cfg.coh_amp_range
    amp = lo + level * (hi - lo)
    if kind is None:
        if cfg.coherent_model == "both":
            kind = "groundroll" if rng.random() < cfg.p_groundroll else "sinusoid"
        else:
            kind = cfg.coherent_model
    if kind == "sinusoid":
        return sinusoid_noise(shape, amp, rng, cfg)
    if kind == "groundroll":
        return groundroll_noise(shape, amp, rng, cfg)
    raise ValueError(kind)


def impulsive_replace(noisy: np.ndarray, ref: np.ndarray, level: float, rng: np.random.Generator, cfg: RunConfig) -> np.ndarray:
    lo, hi = cfg.imp_p_range
    p = lo + level * (hi - lo)
    out = noisy.copy()
    mask = rng.random(ref.shape) < p
    A = 1.5 * robust_v(ref, 99.0)
    spikes = ((rng.random(ref.shape) * 2.0 - 1.0) * A).astype(np.float32)
    out[mask] = spikes[mask]
    return out


# ----------------------------------------------------------------------------- composition
def apply_spec(img: np.ndarray, spec: Spec, rng: np.random.Generator, cfg: RunConfig, coh_kind: Optional[str] = None) -> np.ndarray:
    noisy = img.astype(np.float32).copy()
    if "gaussian" in spec:
        noisy = noisy + gaussian_noise(img, spec["gaussian"], rng, cfg)
    if "coherent" in spec:
        noisy = noisy + coherent_noise(img.shape, spec["coherent"], rng, cfg, coh_kind)
    if "impulsive" in spec:
        noisy = impulsive_replace(noisy, img, spec["impulsive"], rng, cfg)
    return noisy.astype(np.float32)


def make_cond(spec: Spec, H: int, W: int, cfg: RunConfig) -> np.ndarray:
    """(2*n_types, H, W): [presence_0..n-1, level_0..n-1]"""
    n = len(cfg.noise_types)
    cond = np.zeros((2 * n, H, W), np.float32)
    for i, k in enumerate(cfg.noise_types):
        if k in spec:
            cond[i] = 1.0
            cond[n + i] = float(np.clip(spec[k], 0.0, 1.0))
    return cond


def cond_vector(spec: Spec, cfg: RunConfig) -> np.ndarray:
    return make_cond(spec, 1, 1, cfg)[:, 0, 0]


def cond_from_vector(vec: np.ndarray, H: int, W: int) -> np.ndarray:
    return np.broadcast_to(vec[:, None, None], (len(vec), H, W)).astype(np.float32).copy()


def sample_spec(rng: np.random.Generator, cfg: RunConfig, types: Optional[Sequence[str]] = None,
                level_range: Tuple[float, float] = (0.0, 1.0)) -> Spec:
    """types=None -> training distribution (single type with prob 1-p_mixed, otherwise 2-3 superimposed types)."""
    lo, hi = level_range
    if types is None:
        if cfg.p_mixed > 0 and rng.random() < cfg.p_mixed:
            combos = [c for r in (2, 3) for c in itertools.combinations(cfg.noise_types, r)]
            types = combos[int(rng.integers(len(combos)))]
        else:
            ks = list(cfg.noise_mix_probs.keys())
            ps = np.array([cfg.noise_mix_probs[k] for k in ks], dtype=np.float64)
            types = (str(rng.choice(ks, p=ps / ps.sum())),)
    return {k: float(rng.uniform(lo, hi)) for k in types}


def make_sample(clean: np.ndarray, rng: np.random.Generator, cfg: RunConfig, spec: Optional[Spec] = None,
                coh_kind: Optional[str] = None) -> dict:
    """clean: (H, W) patch of the normalised section (values ~[-1, 1]).

    Returns raw-domain arrays AND the network-domain arrays.  The per-patch scale v is computed from the NOISY patch only
    (no clean information is used), so exactly the same operation is available on field data.
    """
    if spec is None:
        spec = sample_spec(rng, cfg)
    noisy = apply_spec(clean, spec, rng, cfg, coh_kind)
    v = robust_v(noisy, cfg.norm_percentile)
    H, W = clean.shape
    return {
        "clean": clean.astype(np.float32),
        "noisy": noisy,
        "spec": spec,
        "cond": make_cond(spec, H, W, cfg),
        "v": v,
        "clean_n": np.clip(clean / v, -1.0, 1.0).astype(np.float32),
        "noisy_n": np.clip(noisy / v, -1.0, 1.0).astype(np.float32),
    }


def spec_to_str(spec: Spec) -> str:
    return "+".join(f"{k[:3]}:{v:.2f}" for k, v in spec.items())
