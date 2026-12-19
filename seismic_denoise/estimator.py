"""Small CNN that estimates the noise condition (presence + level of every noise type) from a NOISY patch only.
This is what makes the conditioning usable on data whose noise is not known."""
from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler
from tqdm import tqdm

from .config import RunConfig
from .noise import cond_from_vector
from .utils import get_device


class NoiseEstimator(nn.Module):
    def __init__(self, n_types: int = 3, ch: int = 32):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU(), nn.MaxPool2d(2))
        self.f = nn.Sequential(blk(1, ch), blk(ch, 2 * ch), blk(2 * ch, 4 * ch), blk(4 * ch, 4 * ch))
        self.head = nn.Sequential(nn.Linear(8 * ch, 128), nn.SiLU(), nn.Linear(128, 2 * n_types))
        self.n = n_types

    def forward(self, x):
        h = self.f(x)
        h = torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1)      # global mean + max pooling
        o = self.head(h)
        return o[:, :self.n], torch.sigmoid(o[:, self.n:])       # presence logits, levels in [0,1]


def estimator_loss(model, noisy, cond):
    n = model.n
    tgt = cond[:, :, 0, 0]
    pres_t, lvl_t = tgt[:, :n], tgt[:, n:]
    logit, lvl = model(noisy)
    l_pres = F.binary_cross_entropy_with_logits(logit, pres_t)
    l_lvl = ((lvl - lvl_t).abs() * pres_t).sum() / pres_t.sum().clamp(min=1.0)
    return l_pres + l_lvl, logit, lvl


def train_estimator(cfg: RunConfig, tr_ds, va_ds, out_path: Path, epochs: int = 6, patches_per_epoch: int = 6000,
                    batch_size: int = 32, lr: float = 1e-3, device=None) -> Path:
    device = device or get_device()
    m = NoiseEstimator(len(cfg.noise_types)).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    sampler = RandomSampler(tr_ds, replacement=False, num_samples=min(patches_per_epoch, len(tr_ds)))
    tl = DataLoader(tr_ds, batch_size=batch_size, sampler=sampler, num_workers=cfg.num_workers, drop_last=True)
    vl = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=cfg.num_workers)
    best = float("inf")
    for ep in range(1, epochs + 1):
        m.train()
        for noisy, cond, _ in tqdm(tl, desc=f"estimator {ep}/{epochs}", leave=False):
            noisy, cond = noisy.to(device), cond.to(device)
            loss, _, _ = estimator_loss(m, noisy, cond)
            opt.zero_grad()
            loss.backward()
            opt.step()
        m.eval()
        v, nb = 0.0, 0
        with torch.no_grad():
            for noisy, cond, _ in vl:
                v += float(estimator_loss(m, noisy.to(device), cond.to(device))[0]); nb += 1
        v /= max(nb, 1)
        print(f"[estimator] epoch {ep} val loss {v:.4f}")
        if v < best:
            best = v
            torch.save({"cfg": asdict(cfg), "state": m.state_dict()}, out_path)
    return Path(out_path)


class EstimatorWrapper:
    def __init__(self, path, device=None):
        self.device = device or get_device()
        sd = torch.load(str(path), map_location="cpu", weights_only=False)
        self.cfg = RunConfig.from_dict(sd["cfg"])
        self.model = NoiseEstimator(len(self.cfg.noise_types)).to(self.device)
        self.model.load_state_dict(sd["state"])
        self.model.eval()

    @torch.no_grad()
    def estimate(self, noisy: np.ndarray, batch: int = 64, scale_by_patch: bool = True) -> np.ndarray:
        """noisy: (B,H,W) raw domain -> (B, 2n) vector [presence(0/1), level].  Uses the same per-patch scaling as the denoiser."""
        from .utils import robust_v
        n = len(self.cfg.noise_types)
        out = np.zeros((len(noisy), 2 * n), np.float32)
        for b0 in range(0, len(noisy), batch):
            nz = noisy[b0:b0 + batch]
            v = np.array([robust_v(p, self.cfg.norm_percentile) for p in nz], np.float32)
            x = torch.from_numpy(np.clip(nz / v[:, None, None], -1, 1)[:, None]).float().to(self.device)
            logit, lvl = self.model(x)
            pres = (torch.sigmoid(logit) > 0.5).float()
            out[b0:b0 + batch, :n] = pres.cpu().numpy()
            out[b0:b0 + batch, n:] = (lvl * pres).cpu().numpy()
        return out
