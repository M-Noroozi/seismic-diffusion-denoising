from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .utils import robust_v


def avg_amplitude_spectrum_time(img: np.ndarray):
    """
    Time FFT along axis=0, then average amplitude over traces.
    """
    X = np.fft.rfft(img, axis=0)        # (F, W)
    mag = np.mean(np.abs(X), axis=1)    # (F,)
    return np.arange(len(mag)), mag


def fk_amplitude(img: np.ndarray) -> np.ndarray:
    """
    2D FFT magnitude (log1p) with shift.
    """
    F2 = np.fft.fft2(img)
    F2s = np.fft.fftshift(F2)
    amp = np.log1p(np.abs(F2s))
    return amp


def save_report5(
    clean: np.ndarray,
    noisy: np.ndarray,
    diff: np.ndarray,
    fxm: np.ndarray,
    fxd: np.ndarray,
    out_png: Path,
    noise_info: str,
    m_noisy: dict,
    m_diff: dict,
    m_fxm: dict,
    m_fxd: dict,
) -> None:
    """
    Create a paper-friendly figure:
      Row 1: Clean / Noisy / Diffusion / FX-median / FX-decon
      Row 2: f-k maps
      Row 3: spectrum + residuals + noise map
    """
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)

    v = robust_v(clean, 99.0)

    fk_c = fk_amplitude(clean)
    fk_n = fk_amplitude(noisy)
    fk_d = fk_amplitude(diff)
    fk_m = fk_amplitude(fxm)
    fk_x = fk_amplitude(fxd)

    fidx_c, spec_c = avg_amplitude_spectrum_time(clean)
    fidx_n, spec_n = avg_amplitude_spectrum_time(noisy)
    fidx_d, spec_d = avg_amplitude_spectrum_time(diff)
    fidx_m, spec_m = avg_amplitude_spectrum_time(fxm)
    fidx_x, spec_x = avg_amplitude_spectrum_time(fxd)

    plt.figure(figsize=(22, 12))

    def im(ax, img, title):
        ax.imshow(img, cmap="seismic", aspect="auto", vmin=-v, vmax=+v)
        ax.set_title(title)
        ax.set_xlabel("Trace")
        ax.set_ylabel("Time")

    # Row 1: images
    ax = plt.subplot(3, 5, 1); im(ax, clean, "Clean")
    ax = plt.subplot(3, 5, 2); im(ax, noisy, f"Noisy\n{noise_info}\nPSNR={m_noisy['PSNR']:.2f} | SSIM={m_noisy['SSIM']:.3f}")
    ax = plt.subplot(3, 5, 3); im(ax, diff,  f"Diffusion\nPSNR={m_diff['PSNR']:.2f} | SSIM={m_diff['SSIM']:.3f}")
    ax = plt.subplot(3, 5, 4); im(ax, fxm,   f"f-x median\nPSNR={m_fxm['PSNR']:.2f} | SSIM={m_fxm['SSIM']:.3f}")
    ax = plt.subplot(3, 5, 5); im(ax, fxd,   f"f-x decon\nPSNR={m_fxd['PSNR']:.2f} | SSIM={m_fxd['SSIM']:.3f}")

    # Row 2: f-k
    ax = plt.subplot(3, 5, 6);  ax.imshow(fk_c, aspect="auto"); ax.set_title("f-k (Clean)"); ax.set_xlabel("k"); ax.set_ylabel("f")
    ax = plt.subplot(3, 5, 7);  ax.imshow(fk_n, aspect="auto"); ax.set_title("f-k (Noisy)"); ax.set_xlabel("k"); ax.set_ylabel("f")
    ax = plt.subplot(3, 5, 8);  ax.imshow(fk_d, aspect="auto"); ax.set_title("f-k (Diffusion)"); ax.set_xlabel("k"); ax.set_ylabel("f")
    ax = plt.subplot(3, 5, 9);  ax.imshow(fk_m, aspect="auto"); ax.set_title("f-k (f-x median)"); ax.set_xlabel("k"); ax.set_ylabel("f")
    ax = plt.subplot(3, 5, 10); ax.imshow(fk_x, aspect="auto"); ax.set_title("f-k (f-x decon)"); ax.set_xlabel("k"); ax.set_ylabel("f")

    # Row 3: spectrum + residuals + noise
    ax = plt.subplot(3, 5, 11)
    ax.plot(fidx_c, spec_c, label="Clean")
    ax.plot(fidx_n, spec_n, label="Noisy")
    ax.plot(fidx_d, spec_d, label="Diff")
    ax.plot(fidx_m, spec_m, label="FX-med")
    ax.plot(fidx_x, spec_x, label="FX-decon")
    ax.set_title("Avg amplitude spectrum (time FFT, avg over traces)")
    ax.set_xlabel("freq index")
    ax.set_ylabel("amplitude")
    ax.legend()

    ax = plt.subplot(3, 5, 12); im(ax, clean - diff, "Residual (Clean - Diff)")
    ax = plt.subplot(3, 5, 13); im(ax, clean - fxm,  "Residual (Clean - FX-med)")
    ax = plt.subplot(3, 5, 14); im(ax, clean - fxd,  "Residual (Clean - FX-decon)")
    ax = plt.subplot(3, 5, 15); im(ax, clean - noisy, "Noise (Clean - Noisy)")

    plt.tight_layout()
    plt.savefig(str(out_png), dpi=160)
    plt.close()
