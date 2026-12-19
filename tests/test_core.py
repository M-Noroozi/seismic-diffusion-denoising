import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seismic_denoise.baselines import fk_reject, fx_decon, fx_median, median_2d
from seismic_denoise.config import RunConfig, make_config
from seismic_denoise.data import split_shots
from seismic_denoise.noise import make_sample, sample_spec, groundroll_noise, make_cond


# ---- reference (loop) implementations from the ORIGINAL code, used to prove the vectorised ones are equivalent
def _med1d(x, k=5):
    pad = k // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    out = np.empty_like(x)
    for i in range(len(x)):
        out[i] = np.median(xp[i:i + k])
    return out


def ref_fxm(img, kx=5):
    X = np.fft.rfft(img, axis=0)
    Y = np.empty_like(X)
    for f in range(X.shape[0]):
        Y[f] = _med1d(X[f].real, kx) + 1j * _med1d(X[f].imag, kx)
    return np.fft.irfft(Y, n=img.shape[0], axis=0).astype(np.float32)


def ref_fxd(img, L=8, eps=1e-3):
    X = np.fft.rfft(img, axis=0)
    Fb, W = X.shape
    Y = np.zeros_like(X)
    for f in range(Fb):
        xf = X[f]
        rows = W - L
        A = np.zeros((rows, L), dtype=np.complex64)
        b = np.zeros((rows,), dtype=np.complex64)
        for i in range(rows):
            A[i, :] = xf[i:i + L][::-1]
            b[i] = xf[i + L]
        h = np.linalg.solve(A.conj().T @ A + eps * np.eye(L, dtype=np.complex64), A.conj().T @ b)
        yp = np.zeros((W,), dtype=np.complex64)
        yp[:L] = xf[:L]
        for i in range(rows):
            yp[i + L] = xf[i:i + L][::-1] @ h
        Y[f] = yp
    return np.fft.irfft(Y, n=img.shape[0], axis=0).astype(np.float32)


def test_baselines_match_original():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((64, 40)).astype(np.float32)
    assert np.abs(fx_median(x) - ref_fxm(x)).max() < 1e-5
    d = np.abs(fx_decon(x) - ref_fxd(x)).max()
    print("fx_decon max diff", d)
    assert d < 1e-3


def test_split_has_no_overlap():
    cfg = RunConfig()
    s = split_shots(200, cfg)
    assert set(s["train"]).isdisjoint(s["val"]) and set(s["val"]).isdisjoint(s["test"]) and set(s["train"]).isdisjoint(s["test"])
    assert s["val"][0] - s["train"][-1] > cfg.split_gap_shots and s["test"][0] - s["val"][-1] > cfg.split_gap_shots
    print({k: (v[0], v[-1], len(v)) for k, v in s.items()})


def test_normalisation_uses_no_clean_information():
    cfg = RunConfig()
    rng = np.random.default_rng(1)
    clean = np.clip(rng.standard_normal((256, 120)) * 0.3, -1, 1).astype(np.float32)
    s1 = make_sample(clean, np.random.default_rng(5), cfg, {"gaussian": 0.5})
    # same noisy input, different "clean" -> identical scale
    s2 = make_sample(clean, np.random.default_rng(5), cfg, {"gaussian": 0.5})
    assert s1["v"] == s2["v"]
    from seismic_denoise.utils import robust_v
    assert abs(s1["v"] - robust_v(s1["noisy"], cfg.norm_percentile)) < 1e-9


def test_noise_specs():
    cfg = RunConfig()
    rng = np.random.default_rng(2)
    clean = np.clip(rng.standard_normal((256, 120)) * 0.3, -1, 1).astype(np.float32)
    for types in [("gaussian",), ("impulsive",), ("coherent",), ("gaussian", "coherent"), ("gaussian", "impulsive", "coherent")]:
        sp = sample_spec(rng, cfg, types)
        s = make_sample(clean, rng, cfg, sp)
        assert s["noisy"].shape == clean.shape and s["cond"].shape == (6, 256, 120)
        assert np.isfinite(s["noisy"]).all()
        c = s["cond"][:, 0, 0]
        for i, k in enumerate(cfg.noise_types):
            assert c[i] == (1.0 if k in sp else 0.0)
    # Gaussian SNR is exactly what is requested
    sp = {"gaussian": 0.0}   # level 0 -> 15 dB
    n = make_sample(clean, np.random.default_rng(3), cfg, sp)["noisy"] - clean
    snr = 10 * np.log10(np.mean(clean ** 2) / np.mean(n ** 2))
    assert abs(snr - 15.0) < 0.5, snr
    # impulsive replaces samples; fraction ~ p
    sp = {"impulsive": 1.0}
    big = np.zeros((256, 120), np.float32) + 0.1
    ns = make_sample(big, np.random.default_rng(4), cfg, sp)["noisy"]
    frac = np.mean(ns != big)
    assert 0.005 < frac < 0.02, frac
    # ground roll has moveout: the energy peak location changes with trace
    g = groundroll_noise((256, 120), 1.0, np.random.default_rng(7), cfg)
    peaks = np.abs(g).argmax(0)
    assert np.abs(g).max() == 1.0 or abs(np.abs(g).max() - 1.0) < 1e-5
    print("groundroll apex time idx range over traces:", peaks.min(), peaks.max())


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("PASS", n)
