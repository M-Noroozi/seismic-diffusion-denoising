"""Classical baselines (all vectorised; numerically identical to the loop implementations of the original code)."""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import ndimage


def fx_median(img: np.ndarray, kx: int = 5) -> np.ndarray:
    """f-x median: FFT along time, running median (length kx, edge padded) over traces of real/imag parts, inverse FFT."""
    X = np.fft.rfft(img, axis=0)
    pad = kx // 2

    def med(a):
        ap = np.pad(a, ((0, 0), (pad, pad)), mode="edge")
        return np.median(sliding_window_view(ap, kx, axis=1), axis=-1)

    Y = med(X.real) + 1j * med(X.imag)
    return np.fft.irfft(Y, n=img.shape[0], axis=0).astype(np.float32)


def fx_decon(img: np.ndarray, filt_len: int = 8, eps: float = 1e-3) -> np.ndarray:
    """f-x prediction filtering: per frequency a ridge-regularised complex AR(L) model across traces is fitted by
    least squares and the predicted (coherent) part is kept (the first L traces are copied)."""
    X = np.fft.rfft(img, axis=0).astype(np.complex64)      # (F, W)
    Fb, W = X.shape
    L = int(filt_len)
    if W <= L + 2:
        return img.copy().astype(np.float32)
    rows = W - L
    win = sliding_window_view(X, L, axis=1)[:, :rows, :]   # (F, rows, L): xf[i : i+L]
    A = win[:, :, ::-1]                                    # reversed past samples
    b = X[:, L:L + rows]
    AhA = np.einsum("frl,frm->flm", A.conj(), A) + eps * np.eye(L, dtype=np.complex64)[None]
    Ahb = np.einsum("frl,fr->fl", A.conj(), b)
    h = np.linalg.solve(AhA, Ahb[..., None])[..., 0]       # (F, L)
    pred = np.einsum("frl,fl->fr", A, h)
    Y = np.zeros_like(X)
    Y[:, :L] = X[:, :L]
    Y[:, L:L + rows] = pred
    return np.fft.irfft(Y, n=img.shape[0], axis=0).astype(np.float32)


def median_2d(img: np.ndarray, size: int = 3) -> np.ndarray:
    """2-D running median (time x trace): classical de-spiking baseline for impulsive noise."""
    return ndimage.median_filter(img, size=size, mode="reflect").astype(np.float32)


def fk_reject(img: np.ndarray, dt: float, dx: float, f_band=(2.0, 25.0), v_band=(250.0, 1600.0),
              notch_k0: bool = True, smooth_bins: float = 1.5) -> np.ndarray:
    """f-k reject filter for coherent noise.
    Rejects (smoothly) the fan of apparent velocities v_band inside the frequency band f_band (dipping ground roll) and,
    if notch_k0, the k = 0 column inside f_band (laterally constant noise such as the sinusoid model).
    NOTE: the notch also removes genuine flat events in that band - an inherent limitation of f-k filtering.
    The parameters should be matched to the noise model of the experiment (a favourable setting for the baseline)."""
    H, W = img.shape
    Fk = np.fft.fft2(img)
    f = np.abs(np.fft.fftfreq(H, dt))[:, None]
    k = np.abs(np.fft.fftfreq(W, dx))[None, :]
    vel = f / np.maximum(k, 1e-12)
    inband = (f >= f_band[0]) & (f <= f_band[1])
    mask = inband & (vel >= v_band[0]) & (vel <= v_band[1]) & (k > 0)
    if notch_k0:
        mask = mask | (inband & (k == 0))
    m = ndimage.gaussian_filter(mask.astype(np.float32), sigma=smooth_bins, mode="wrap")
    m = np.clip(m * 1.0, 0.0, 1.0)
    return np.real(np.fft.ifft2(Fk * (1.0 - m))).astype(np.float32)
