import math
from typing import List

import torch
import torch.nn.functional as F

from .config import RunConfig


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(0, half, device=t.device) / half)
    args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


def make_beta_schedule_cosine(T: int, s: float = 0.008) -> torch.Tensor:
    steps = T + 1
    t = torch.linspace(0, T, steps, dtype=torch.float32)
    f = torch.cos(((t / T + s) / (1 + s)) * math.pi * 0.5) ** 2
    abar = (f / f[0]).clamp(min=1e-8)
    betas = (1 - abar[1:] / abar[:-1]).clamp(min=1e-8, max=0.999)
    return betas


class Diffusion:
    def __init__(self, T: int, device: torch.device):
        self.T = int(T)
        self.device = device

        self.betas = make_beta_schedule_cosine(self.T).to(device)
        self.alphas = 1.0 - self.betas
        self.acp = torch.cumprod(self.alphas, dim=0)

        self.sqrt_acp = torch.sqrt(torch.clamp(self.acp, 1e-12))
        self.sqrt_om = torch.sqrt(torch.clamp(1.0 - self.acp, 1e-12))

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor | None = None) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x0)
        s = self.sqrt_acp[t].view(-1, 1, 1, 1)
        o = self.sqrt_om[t].view(-1, 1, 1, 1)
        return s * x0 + o * noise

    def v_from_eps_x0(self, t: torch.Tensor, eps: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
        s = self.sqrt_acp[t].view(-1, 1, 1, 1)
        o = self.sqrt_om[t].view(-1, 1, 1, 1)
        return s * eps - o * x0

    def eps_from_v_xt(self, t: torch.Tensor, v: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        s = self.sqrt_acp[t].view(-1, 1, 1, 1)
        o = self.sqrt_om[t].view(-1, 1, 1, 1)
        return o * x + s * v

    def x0_from_v_xt(self, t: torch.Tensor, v: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        s = self.sqrt_acp[t].view(-1, 1, 1, 1)
        o = self.sqrt_om[t].view(-1, 1, 1, 1)
        return s * x - o * v

    def schedule(self, steps: int) -> List[int]:
        return torch.linspace(0, self.T - 1, steps, dtype=torch.long, device=self.device).tolist()


@torch.no_grad()
def guided_v_pred(
    model: torch.nn.Module,
    x: torch.Tensor,
    cond_full: torch.Tensor,
    t: torch.Tensor,
    guidance_scale: float,
) -> torch.Tensor:
    """
    Classifier-free guidance:
      conditional uses cond_full
      unconditional uses zeros(cond_full)
    """
    vc = model(torch.cat([x, cond_full], 1), t)
    vu = model(torch.cat([x, torch.zeros_like(cond_full)], 1), t)
    return vu + guidance_scale * (vc - vu)


@torch.no_grad()
def ddim_sample(
    model: torch.nn.Module,
    diffusion: Diffusion,
    cond_full: torch.Tensor,
    shape: torch.Size,
    cfg: RunConfig,
) -> torch.Tensor:
    """
    DDIM sampling with CFG.
    cond_full: (B, 2+cond_ch, H, W) = [noisy, mask, cond...]
    shape: (B,1,H,W) for reconstruction output
    """
    seq = diffusion.schedule(cfg.steps_sampling)
    B = int(shape[0])
    dev = diffusion.device

    x = torch.randn(shape, device=dev)

    for j, t in enumerate(reversed(seq)):
        tt = torch.full((B,), int(t), dtype=torch.long, device=dev)

        v = guided_v_pred(model, x, cond_full, tt, cfg.guide_eval)
        eps = diffusion.eps_from_v_xt(tt, v, x)
        x0 = diffusion.x0_from_v_xt(tt, v, x).clamp(-1, 1)

        if j < (cfg.steps_sampling - 1):
            t_prev = int(seq[::-1][j + 1])
            alpha_t = diffusion.acp[int(t)]
            alpha_p = diffusion.acp[t_prev]

            c = torch.sqrt(torch.clamp(1 - alpha_t / alpha_p, 1e-12))
            x = torch.sqrt(alpha_p) * x0 + c * torch.sqrt(torch.clamp(1 - alpha_p, 1e-12)) * eps
        else:
            x = x0

    return x
