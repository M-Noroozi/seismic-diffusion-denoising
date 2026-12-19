from __future__ import annotations

import math
from typing import List, Optional

import torch
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(0, half, device=t.device) / half)
    args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


def make_beta_schedule_cosine(T: int, s: float = 0.008) -> torch.Tensor:
    t = torch.linspace(0, T, T + 1, dtype=torch.float32)
    f = torch.cos(((t / T + s) / (1 + s)) * math.pi * 0.5) ** 2
    abar = (f / f[0]).clamp(min=1e-8)
    return (1 - abar[1:] / abar[:-1]).clamp(min=1e-8, max=0.999)


def acp_zero_terminal_snr(T: int, s: float = 0.008) -> torch.Tensor:
    """Cosine schedule rescaled so that alpha_bar_T = 0 exactly (zero terminal SNR, Lin et al. 2024)."""
    t = torch.linspace(0, T, T + 1, dtype=torch.float64)
    f = torch.cos(((t / T + s) / (1 + s)) * math.pi * 0.5) ** 2
    abar = (f / f[0])[1:]
    sq = abar.sqrt()
    sq0, sqT = sq[0].clone(), sq[-1].clone()
    sq = (sq - sqT) * sq0 / (sq0 - sqT)
    return (sq ** 2).float()


class Diffusion:
    """Cosine schedule, v-prediction (Salimans & Ho, 2022)."""

    def __init__(self, T: int, device: torch.device, zero_terminal_snr: bool = False):
        self.T = int(T)
        self.device = device
        if zero_terminal_snr:
            self.acp = acp_zero_terminal_snr(self.T).to(device)
            self.sqrt_acp = torch.sqrt(torch.clamp(self.acp, 0.0))
            self.sqrt_om = torch.sqrt(torch.clamp(1.0 - self.acp, 1e-12))
        else:
            self.betas = make_beta_schedule_cosine(self.T).to(device)
            self.acp = torch.cumprod(1.0 - self.betas, dim=0)
            self.sqrt_acp = torch.sqrt(torch.clamp(self.acp, 1e-12))
            self.sqrt_om = torch.sqrt(torch.clamp(1.0 - self.acp, 1e-12))

    def _so(self, t):
        return self.sqrt_acp[t].view(-1, 1, 1, 1), self.sqrt_om[t].view(-1, 1, 1, 1)

    def q_sample(self, x0, t, noise):
        s, o = self._so(t)
        return s * x0 + o * noise

    def v_from_eps_x0(self, t, eps, x0):
        s, o = self._so(t)
        return s * eps - o * x0

    def eps_from_v_xt(self, t, v, x):
        s, o = self._so(t)
        return o * x + s * v

    def x0_from_v_xt(self, t, v, x):
        s, o = self._so(t)
        return s * x - o * v

    def schedule(self, steps: int) -> List[int]:
        return torch.linspace(0, self.T - 1, steps, dtype=torch.long).tolist()


@torch.no_grad()
def guided_v_pred(model, x, xc, t, guidance_scale: float):
    """Classifier-free guidance. xc = [noisy, cond?]; the unconditional branch receives zeros for ALL of xc."""
    vc = model(torch.cat([x, xc], 1), t)
    if guidance_scale == 1.0:
        return vc
    vu = model(torch.cat([x, torch.zeros_like(xc)], 1), t)
    return vu + guidance_scale * (vc - vu)


@torch.no_grad()
def ddim_sample(model, diffusion: Diffusion, xc: torch.Tensor, steps: int, guidance: float,
                generator: Optional[torch.Generator] = None, variant: str = "legacy") -> torch.Tensor:
    """DDIM sampler.  variant="standard": x_prev = sqrt(a_p) x0 + sqrt(1-a_p) eps (DDIM, eta = 0).
    variant="legacy": the original code, which additionally scales the noise term by sqrt(1 - a_t / a_p)
    (kept so previously reported numbers can be reproduced).  xc: (B, C, H, W).  Returns (B,1,H,W) in [-1, 1]."""
    B, _, H, W = xc.shape
    dev = xc.device
    seq = diffusion.schedule(steps)[::-1]
    x = torch.randn((B, 1, H, W), device=dev, generator=generator)
    for j, t in enumerate(seq):
        tt = torch.full((B,), int(t), dtype=torch.long, device=dev)
        v = guided_v_pred(model, x, xc, tt, guidance)
        eps = diffusion.eps_from_v_xt(tt, v, x)
        x0 = diffusion.x0_from_v_xt(tt, v, x).clamp(-1, 1)
        if j < steps - 1:
            a_t = diffusion.acp[int(t)]
            a_p = diffusion.acp[int(seq[j + 1])]
            if variant == "standard":
                c = 1.0
            else:
                c = torch.sqrt(torch.clamp(1 - a_t / a_p, 1e-12))
            x = torch.sqrt(a_p) * x0 + c * torch.sqrt(torch.clamp(1 - a_p, 1e-12)) * eps
        else:
            x = x0
    return x
