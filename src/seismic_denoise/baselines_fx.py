import numpy as np


def _median_filter_1d(x: np.ndarray, k: int = 5) -> np.ndarray:
    """
    1D median filter with edge padding.
    """
    W = x.shape[0]
    pad = k // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    out = np.empty_like(x)
    for i in range(W):
        out[i] = np.median(xp[i : i + k])
    return out


def fx_median_denoise(img: np.ndarray, kx: int = 5) -> np.ndarray:
    """
    Simple f-x median:
      FFT along time -> median filter along x on real/imag -> iFFT
    img: (H,W)
    """
    X = np.fft.rfft(img, axis=0)  # (F, W) complex
    Fbins, _W = X.shape
    Y = np.empty_like(X)

    for f in range(Fbins):
        r = _median_filter_1d(X[f].real, k=kx)
        im = _median_filter_1d(X[f].imag, k=kx)
        Y[f] = r + 1j * im

    y = np.fft.irfft(Y, n=img.shape[0], axis=0).astype(np.float32)
    return y


def fx_decon_denoise(img: np.ndarray, filt_len: int = 8, eps: float = 1e-3) -> np.ndarray:
    """
    Lightweight f-x prediction / decon baseline:
      For each frequency bin, fit a 1D AR model across x (least squares),
      then predict coherent part.

    img: (H,W)
    """
    X = np.fft.rfft(img, axis=0)  # (F, W)
    Fbins, W = X.shape
    Y = np.zeros_like(X)

    L = int(filt_len)
    if W <= (L + 2):
        return img.copy().astype(np.float32)

    for f in range(Fbins):
        xf = X[f]  # (W,) complex

        rows = W - L
        A = np.zeros((rows, L), dtype=np.complex64)
        b = np.zeros((rows,), dtype=np.complex64)

        for i in range(rows):
            A[i, :] = xf[i : i + L][::-1]
            b[i] = xf[i + L]

        AhA = (A.conj().T @ A) + (eps * np.eye(L, dtype=np.complex64))
        Ahb = (A.conj().T @ b)
        h = np.linalg.solve(AhA, Ahb)

        ypred = np.zeros((W,), dtype=np.complex64)
        ypred[:L] = xf[:L]

        for i in range(rows):
            past = xf[i : i + L][::-1]
            ypred[i + L] = (past @ h)

        Y[f] = ypred

    y = np.fft.irfft(Y, n=img.shape[0], axis=0).astype(np.float32)
    return y
