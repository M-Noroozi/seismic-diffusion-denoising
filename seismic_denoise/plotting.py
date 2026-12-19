from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Dict, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .utils import psnr_np, robust_v


def _strongest_window(img: np.ndarray, wh: int = 64, ww: int = 32):
    """Top-left corner of the (wh x ww) window with the largest clean energy (reflection-rich region)."""
    e = img.astype(np.float64) ** 2
    c = np.cumsum(np.cumsum(np.pad(e, ((1, 0), (1, 0))), 0), 1)
    H, W = img.shape
    best, pos = -1, (0, 0)
    for t in range(0, H - wh + 1, 8):
        for x in range(0, W - ww + 1, 8):
            s = c[t + wh, x + ww] - c[t, x + ww] - c[t + wh, x] + c[t, x]
            if s > best:
                best, pos = s, (t, x)
    return pos


def fig_example(clean, noisy, outs: Dict[str, np.ndarray], path, title: str, dt: float, main: str, show: Optional[Sequence[str]] = None):
    """Rows: (1) sections, (2) removed noise, (3) trace / zoomed trace / amplitude spectra / residual, (4) zoom."""
    names = [m for m in (show or outs.keys()) if m in outs and m != "noisy"]
    H, W = clean.shape
    v = robust_v(clean, 99.0)
    ncol = max(2 + len(names), 4)
    fig = plt.figure(figsize=(3.1 * ncol, 13))
    gs = fig.add_gridspec(4, ncol, hspace=0.45, wspace=0.3)
    ext = [0, W, H * dt, 0]

    def im(ax, a, ttl, vv=v):
        ax.imshow(a, cmap="seismic", aspect="auto", vmin=-vv, vmax=vv, extent=ext)
        ax.set_title(ttl, fontsize=8)
        ax.set_xlabel("trace"); ax.set_ylabel("time (s)")

    im(fig.add_subplot(gs[0, 0]), clean, "clean")
    im(fig.add_subplot(gs[0, 1]), noisy, f"noisy  PSNR {psnr_np(clean, noisy):.2f}")
    for j, n in enumerate(names):
        im(fig.add_subplot(gs[0, 2 + j]), outs[n], f"{n}  PSNR {psnr_np(clean, outs[n]):.2f}")
    im(fig.add_subplot(gs[1, 0]), noisy - clean, "true noise (noisy - clean)")
    for j, n in enumerate(names):
        im(fig.add_subplot(gs[1, 2 + j]), noisy - outs[n], f"removed by {n}")

    mo = outs[main]
    tr = W // 2
    tt = np.arange(H) * dt
    ax = fig.add_subplot(gs[2, 0])
    ax.plot(tt, noisy[:, tr], color="0.75", lw=0.8, label="noisy")
    ax.plot(tt, clean[:, tr], "k", lw=1.0, label="clean")
    ax.plot(tt, mo[:, tr], "r", lw=0.9, label=main)
    ax.set_title(f"trace {tr}", fontsize=8); ax.set_xlabel("time (s)"); ax.legend(fontsize=6)
    t0, x0 = _strongest_window(clean)
    ax = fig.add_subplot(gs[2, 1])
    sl = slice(t0, t0 + 64)
    xt = min(max(x0 + 16, 0), W - 1)
    ax.plot(tt[sl], clean[sl, xt], "k", lw=1.2, label="clean")
    ax.plot(tt[sl], noisy[sl, xt], color="0.7", lw=0.8, label="noisy")
    for n, c in zip(names[-2:], ("tab:blue", "r")):
        ax.plot(tt[sl], outs[n][sl, xt], color=c, lw=0.9, label=n)
    ax.set_title(f"zoom of trace {xt} (strongest event)", fontsize=8); ax.set_xlabel("time (s)"); ax.legend(fontsize=6)
    ax = fig.add_subplot(gs[2, 2])
    fr = np.fft.rfftfreq(H, dt)
    for lab, a, c in (("clean", clean, "k"), ("noisy", noisy, "0.7"), (main, mo, "r")):
        ax.semilogy(fr, np.abs(np.fft.rfft(a, axis=0)).mean(1) + 1e-6, color=c, label=lab, lw=1)
    ax.set_title("mean amplitude spectrum", fontsize=8); ax.set_xlabel("Hz"); ax.legend(fontsize=6)
    im(fig.add_subplot(gs[2, 3]), clean - mo, f"error (clean - {main})")

    win = (slice(t0, t0 + 64), slice(x0, x0 + 32))
    zext = [x0, x0 + 32, (t0 + 64) * dt, t0 * dt]
    zv = robust_v(clean[win], 99.0)
    for j, (a, lab) in enumerate(((clean, "clean"), (noisy, "noisy"), (mo, main), (noisy - mo, f"removed ({main})"))):
        ax = fig.add_subplot(gs[3, j])
        ax.imshow(a[win], cmap="seismic", aspect="auto", vmin=-zv, vmax=zv, extent=zext)
        ax.set_title(f"zoom: {lab}", fontsize=8); ax.set_xlabel("trace"); ax.set_ylabel("time (s)")
    fig.suptitle(title, fontsize=10)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
